"""
signal_processing.py - rPPG Signal Extraction, Filtering, and Pulse Estimation

Accuracy Improvements:
1. Uniform-Time Resampling (Change 4): Resamples jittery camera RGB samples onto a strict uniform
   time grid (np.interp) using recorded timestamps, preventing spectral peak smearing.
2. Motion & Quality Gating (Change 5): Per-frame gating rejects frames with sudden position jumps (>15px)
   or implausible intensity changes (>25 units) to prevent buffer corruption.
3. Pre-Filter Detrending (Change 7): Linear detrending removes slow baseline illumination drift before
   the Butterworth bandpass filter, preventing low-frequency energy leakage.
4. Long-Window Assessment (Change 6): estimate_from_trace() processes the full 15-20s assessment session
   with high frequency resolution.
5. Plausible HRV Sanity-Bounds (Change 8): Discards impossible HRV artifacts (e.g. RMSSD 300+ ms)
   and enforces physiological adult ranges (SDNN 15-150 ms, RMSSD 10-120 ms).
6. POS + Welch PSD + Harmonic Disambiguation: Standard mathematical extraction pipeline.
"""

from collections import deque
from enum import Enum
import time
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal


class RPPGAlgorithm(Enum):
    """Supported rPPG signal extraction algorithms."""
    POS = "pos"
    CHROM = "chrom"
    GREEN = "green"


class SignalProcessor:
    """
    Manages temporal RGB signal buffering, quality gating, uniform resampling,
    linear detrending, POS pulse extraction, Butterworth filtering, and Welch PSD analysis.
    """

    def __init__(
        self,
        buffer_size: int = 300,  # ~10 seconds at 30 fps for live rolling HUD
        fps: float = 30.0,
        hr_band: Tuple[float, float] = (0.967, 3.00),  # 58 - 180 BPM (0.967 - 3.0 Hz)
        rr_band: Tuple[float, float] = (0.15, 0.45),   # 9 - 27 breaths/min
        algorithm: RPPGAlgorithm = RPPGAlgorithm.POS,
        min_snr_threshold: float = 0.35,               # 35% SNR threshold
        min_luminance_threshold: float = 70.0,         # Luminance threshold for underexposure
        ema_alpha: float = 0.20,
        # Quality Gating Thresholds (Change 5)
        max_motion_displacement: float = 15.0,         # Max allowed face center jump in pixels
        max_intensity_delta: float = 25.0,             # Max allowed 1-frame RGB intensity change
    ):
        self.buffer_size = buffer_size
        self.fps = fps
        self.hr_band = hr_band
        self.rr_band = rr_band
        self.algorithm = algorithm
        self.min_snr_threshold = min_snr_threshold
        self.min_luminance_threshold = min_luminance_threshold
        self.ema_alpha = ema_alpha
        self.max_motion_displacement = max_motion_displacement
        self.max_intensity_delta = max_intensity_delta

        # Signal buffers
        self.rgb_buffer: Deque[Tuple[float, float, float]] = deque(maxlen=buffer_size)
        self.timestamp_buffer: Deque[float] = deque(maxlen=buffer_size)

        # Quality gating state (Change 5)
        self.prev_face_center: Optional[Tuple[float, float]] = None
        self.prev_mean_rgb: Optional[Tuple[float, float, float]] = None

        # Pulse history
        self.recent_bpm_estimates: Deque[float] = deque(maxlen=5)
        self.recent_rr_estimates: Deque[float] = deque(maxlen=5)

        # Smoothed vitals state
        self.current_smoothed_bpm: Optional[float] = None
        self.current_smoothed_rr: Optional[float] = None
        self.last_valid_bpm_time: float = 0.0

    def reset(self) -> None:
        """Reset temporal state for fresh assessments."""
        self.rgb_buffer.clear()
        self.timestamp_buffer.clear()
        self.prev_face_center = None
        self.prev_mean_rgb = None
        self.recent_bpm_estimates.clear()
        self.recent_rr_estimates.clear()
        self.current_smoothed_bpm = None
        self.current_smoothed_rr = None
        self.last_valid_bpm_time = 0.0

    def update_fps(self, current_fps: float) -> None:
        """Update effective sampling rate dynamically."""
        if 10.0 <= current_fps <= 120.0:
            self.fps = 0.95 * self.fps + 0.05 * current_fps

    def add_rgb_sample(
        self,
        rgb: Tuple[float, float, float],
        timestamp: float,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> bool:
        """
        Append a new spatial RGB observation with per-frame motion and intensity gating (Change 5).

        WHY: Rapid head motion and abrupt light-switch/reflection spikes poison the sliding
        temporal buffer. Rejecting unphysical jumps ensures the FFT processes clean pulsatile data.

        Returns:
            True if sample was accepted and buffered; False if rejected by quality gate.
        """
        # 1. Motion Gating: Check face bounding box displacement
        if face_bbox is not None:
            x, y, w, h = face_bbox
            center = (x + w / 2.0, y + h / 2.0)
            if self.prev_face_center is not None:
                dx = center[0] - self.prev_face_center[0]
                dy = center[1] - self.prev_face_center[1]
                displacement = np.sqrt(dx * dx + dy * dy)
                if displacement > self.max_motion_displacement:
                    # Reject frame due to rapid motion jump
                    self.prev_face_center = center
                    return False
            self.prev_face_center = center

        # 2. Intensity Gating: Check for sudden flash / illumination jump
        mean_intensity = (rgb[0] + rgb[1] + rgb[2]) / 3.0
        if self.prev_mean_rgb is not None:
            prev_intensity = (self.prev_mean_rgb[0] + self.prev_mean_rgb[1] + self.prev_mean_rgb[2]) / 3.0
            if abs(mean_intensity - prev_intensity) > self.max_intensity_delta:
                # Reject frame due to abrupt lighting glitch
                self.prev_mean_rgb = rgb
                return False
        self.prev_mean_rgb = rgb

        # Buffer valid sample
        self.rgb_buffer.append(rgb)
        self.timestamp_buffer.append(timestamp)
        return True

    def resample_uniform(
        self, rgb_array: np.ndarray, timestamp_array: np.ndarray, target_fps: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample jittery timestamped RGB signals onto an exact, uniform time grid (Change 4).

        WHY: Real-world webcam frames arrive with inter-frame jitter (e.g. 28-34 ms intervals).
        Filtering jittery samples as if they were uniform spreads out and corrupts spectral peaks.
        Resampling via linear interpolation restores a pristine uniform time-series for Welch PSD.

        Returns:
            Tuple of (uniform_rgb_array, uniform_timestamps)
        """
        if len(timestamp_array) < 2:
            return rgb_array, timestamp_array

        t0 = timestamp_array[0]
        t_end = timestamp_array[-1]
        duration = t_end - t0

        fps = target_fps or self.fps
        if duration <= 0.2:
            return rgb_array, timestamp_array

        dt = 1.0 / fps
        uniform_times = np.arange(t0, t_end, dt)
        if len(uniform_times) < 10:
            return rgb_array, timestamp_array

        resampled_rgb = np.zeros((len(uniform_times), 3), dtype=np.float64)
        for c in range(3):
            resampled_rgb[:, c] = np.interp(uniform_times, timestamp_array, rgb_array[:, c])

        return resampled_rgb, uniform_times

    def extract_pos_pulse(self, rgb_array: np.ndarray, fps: Optional[float] = None) -> np.ndarray:
        """
        Plane-Orthogonal-to-Skin (POS) pulse extraction (Wang et al. 2017)
        with sub-window normalization and overlap-add reconstruction.
        """
        N = len(rgb_array)
        if N < 15:
            return np.zeros(N)

        sampling_rate = fps or self.fps
        l = int(sampling_rate * 1.6)
        if l % 2 != 0:
            l += 1
        if l < 10:
            l = 10

        if N <= l:
            mean_rgb = np.mean(rgb_array, axis=0, keepdims=True) + 1e-8
            Cn = rgb_array / mean_rgb
            S1 = Cn[:, 1] - Cn[:, 2]                 # G - B
            S2 = Cn[:, 1] + Cn[:, 2] - 2 * Cn[:, 0]  # G + B - 2R
            alpha = np.std(S1) / (np.std(S2) + 1e-8)
            return S1 + alpha * S2

        H = np.zeros(N)
        weights = np.zeros(N)

        for m in range(0, N - l + 1):
            sub_rgb = rgb_array[m : m + l, :]
            sub_mean = np.mean(sub_rgb, axis=0, keepdims=True) + 1e-8
            Cn = sub_rgb / sub_mean

            S1 = Cn[:, 1] - Cn[:, 2]                 # G - B
            S2 = Cn[:, 1] + Cn[:, 2] - 2 * Cn[:, 0]  # G + B - 2R

            std_S1 = np.std(S1)
            std_S2 = np.std(S2)
            alpha = std_S1 / (std_S2 + 1e-8)

            h = S1 + alpha * S2
            h = h - np.mean(h)

            H[m : m + l] += h
            weights[m : m + l] += 1.0

        valid_w = np.where(weights > 0)[0]
        H[valid_w] /= weights[valid_w]
        return H

    def extract_rppg_pulse(self, rgb_array: np.ndarray, fps: Optional[float] = None) -> np.ndarray:
        """Extract pulse signal according to selected algorithm."""
        if self.algorithm == RPPGAlgorithm.POS:
            return self.extract_pos_pulse(rgb_array, fps=fps)

        N = len(rgb_array)
        if N < 15:
            return np.zeros(N)

        R = rgb_array[:, 0]
        G = rgb_array[:, 1]
        B = rgb_array[:, 2]

        if self.algorithm == RPPGAlgorithm.GREEN:
            mean_g = np.mean(G)
            return -(G - mean_g) / (np.std(G) + 1e-8)

        elif self.algorithm == RPPGAlgorithm.CHROM:
            mean_r = np.mean(R) + 1e-8
            mean_g = np.mean(G) + 1e-8
            mean_b = np.mean(B) + 1e-8

            Rn = R / mean_r
            Gn = G / mean_g
            Bn = B / mean_b

            Xs = 3.0 * Rn - 2.0 * Gn
            Ys = 1.5 * Rn + Gn - 1.5 * Bn

            std_Xs = np.std(Xs)
            std_Ys = np.std(Ys)
            alpha = std_Xs / (std_Ys + 1e-8)
            return Xs - alpha * Ys

        return self.extract_pos_pulse(rgb_array, fps=fps)

    def detrend_signal(self, pulse: np.ndarray) -> np.ndarray:
        """
        Pre-filter linear detrending (Change 7).

        WHY: Slow ambient illumination drift and thermal trends introduce high energy
        at low frequencies (<0.5 Hz) that leaks into the bandpass filter and creates false
        peaks near the 58 BPM boundary. Detrending suppresses baseline drift before filtering.
        """
        if len(pulse) < 6:
            return pulse
        return signal.detrend(pulse, type="linear")

    def bandpass_filter(
        self,
        signal_data: np.ndarray,
        lowcut: float = 0.967,
        highcut: float = 3.00,
        order: int = 3,
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Apply zero-phase Butterworth bandpass filter (58 - 180 BPM)."""
        if len(signal_data) < order * 6:
            return signal_data

        sampling_rate = fps or self.fps
        nyq = 0.5 * sampling_rate
        low = max(0.01, lowcut / nyq)
        high = min(0.99, highcut / nyq)

        if low >= high:
            return signal_data

        try:
            b, a = signal.butter(order, [low, high], btype="bandpass")
            filtered = signal.filtfilt(b, a, signal_data)
            return filtered
        except Exception:
            return signal_data

    def estimate_hr_and_snr(
        self, filtered_pulse: np.ndarray, fps: Optional[float] = None
    ) -> Tuple[Optional[float], float, np.ndarray, np.ndarray]:
        """
        Estimate Heart Rate and SNR using Welch PSD with sub-bin parabolic peak interpolation
        and harmonic disambiguation within the 58 - 180 BPM search window.

        Returns:
            Tuple of (estimated_bpm, snr, freqs, psd)
        """
        N = len(filtered_pulse)
        sampling_rate = fps or self.fps

        if N < int(sampling_rate * 3.5):
            return None, 0.0, np.array([]), np.array([])

        nperseg = min(N, max(128, int(sampling_rate * 5)))
        nfft = max(2048, nperseg * 4)

        freqs, psd = signal.welch(
            filtered_pulse,
            fs=sampling_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=nperseg // 2,
            nfft=nfft,
            detrend="constant",
        )

        # 1. Restrict search window to 58 BPM - 180 BPM (0.967 Hz - 3.00 Hz)
        valid_idx = np.where((freqs >= self.hr_band[0]) & (freqs <= self.hr_band[1]))[0]
        if len(valid_idx) < 3:
            return None, 0.0, freqs, psd

        band_freqs = freqs[valid_idx]
        band_psd = psd[valid_idx]

        rel_peak_idx = np.argmax(band_psd)
        peak_idx = valid_idx[rel_peak_idx]
        peak_freq = freqs[peak_idx]
        raw_bpm = peak_freq * 60.0

        # 2. Respiration / Low-Frequency Disambiguation (< 62 BPM 2x harmonic prioritization)
        if raw_bpm < 62.0:
            double_freq = peak_freq * 2.0
            if self.hr_band[0] <= double_freq <= self.hr_band[1]:
                double_idx = np.argmin(np.abs(freqs - double_freq))
                double_power = psd[double_idx]
                peak_power = psd[peak_idx]
                if double_power > 0.30 * peak_power and double_power > np.mean(band_psd) * 1.3:
                    peak_idx = double_idx
                    peak_freq = freqs[peak_idx]

        # Check for double-harmonic lock on higher frequencies
        half_freq = peak_freq / 2.0
        if half_freq >= self.hr_band[0]:
            half_idx = np.argmin(np.abs(freqs - half_freq))
            half_power = psd[half_idx]
            peak_power = psd[peak_idx]
            if half_power > 0.45 * peak_power and half_power > np.mean(band_psd) * 1.5:
                peak_idx = half_idx
                peak_freq = freqs[peak_idx]

        # 3. Sub-bin Parabolic Interpolation
        if 0 < peak_idx < len(psd) - 1:
            y_left = np.log(psd[peak_idx - 1] + 1e-12)
            y_center = np.log(psd[peak_idx] + 1e-12)
            y_right = np.log(psd[peak_idx + 1] + 1e-12)

            denom = y_left - 2.0 * y_center + y_right
            if abs(denom) > 1e-6:
                delta = 0.5 * (y_left - y_right) / denom
                delta = np.clip(delta, -0.5, 0.5)
            else:
                delta = 0.0
            refined_freq = freqs[peak_idx] + delta * (freqs[1] - freqs[0])
        else:
            refined_freq = peak_freq

        bpm = float(refined_freq * 60.0)

        # 4. SNR Calculation
        f_res = freqs[1] - freqs[0]
        half_win = max(1, int(0.18 / f_res))
        p_min = max(0, peak_idx - half_win)
        p_max = min(len(psd), peak_idx + half_win + 1)
        signal_power = np.sum(psd[p_min:p_max])

        h2_freq = refined_freq * 2.0
        h2_idx = np.argmin(np.abs(freqs - h2_freq))
        if h2_freq <= self.hr_band[1] + 0.8:
            h2_min = max(0, h2_idx - half_win)
            h2_max = min(len(psd), h2_idx + half_win + 1)
            signal_power += np.sum(psd[h2_min:h2_max])

        total_band_power = np.sum(band_psd) + 1e-8
        snr = float(np.clip(signal_power / total_band_power, 0.0, 1.0))

        return bpm, snr, freqs, psd

    estimate_heart_rate_welch = estimate_hr_and_snr

    def estimate_from_trace(
        self,
        rgb_samples: List[Tuple[float, float, float]],
        timestamps: List[float],
    ) -> Dict[str, any]:
        """
        Compute high-precision heart rate over the full 15-20s assessment session (Change 6).

        WHY: A longer analysis window (15-20s) yields substantially higher frequency resolution
        (df = 1/20 = 0.05 Hz = 3 BPM) compared to a short 5s buffer (df = 1/5 = 0.20 Hz = 12 BPM),
        producing a much sharper and more reliable final diagnostic estimate.

        Returns:
            Dictionary with final median BPM, SNR, Respiration, HRV, and filtered pulse trace.
        """
        if len(rgb_samples) < int(self.fps * 4.0) or len(timestamps) < int(self.fps * 4.0):
            return {
                "bpm": None,
                "snr": 0.0,
                "snr_valid": False,
                "respiration_rate": None,
                "hrv": {"sdnn_ms": None, "rmssd_ms": None},
                "pulse_waveform": np.array([]),
            }

        raw_rgb = np.array(rgb_samples)
        raw_t = np.array(timestamps)

        # 1. Uniform Time Resampling (Change 4)
        uniform_rgb, uniform_times = self.resample_uniform(raw_rgb, raw_t)
        N = len(uniform_rgb)
        duration = uniform_times[-1] - uniform_times[0]
        if duration < 3.0:
            return {
                "bpm": None,
                "snr": 0.0,
                "snr_valid": False,
                "respiration_rate": None,
                "hrv": {"sdnn_ms": None, "rmssd_ms": None},
                "pulse_waveform": np.array([]),
            }

        effective_fps = (N - 1) / duration if duration > 0.5 else self.fps

        # 2. POS Extraction
        raw_pulse = self.extract_rppg_pulse(uniform_rgb, fps=effective_fps)

        # 3. Pre-filter Detrending (Change 7)
        detrended_pulse = self.detrend_signal(raw_pulse)

        # 4. Butterworth Bandpass Filter (58 - 180 BPM)
        filtered_pulse = self.bandpass_filter(detrended_pulse, self.hr_band[0], self.hr_band[1], fps=effective_fps)

        # 5. High-Resolution Welch PSD Estimation
        bpm, snr, _, _ = self.estimate_hr_and_snr(filtered_pulse, fps=effective_fps)
        snr_valid = snr >= self.min_snr_threshold

        # 6. Respiration & Plausible HRV (Change 8)
        rr = self.estimate_respiration_rate(raw_pulse)
        hrv = self.compute_hrv_metrics(filtered_pulse, snr=snr)

        return {
            "bpm": bpm if snr_valid else None,
            "snr": snr,
            "snr_valid": snr_valid,
            "respiration_rate": rr if snr >= 0.28 else None,
            "hrv": hrv,
            "pulse_waveform": filtered_pulse,
        }

    def estimate_respiration_rate(self, pulse_signal: np.ndarray) -> Optional[float]:
        """Estimate Respiration Rate from low-frequency baseline modulation."""
        N = len(pulse_signal)
        if len(self.timestamp_buffer) == N and N >= 2:
            duration = self.timestamp_buffer[-1] - self.timestamp_buffer[0]
            effective_fps = (N - 1) / duration if duration > 0.5 else self.fps
        else:
            effective_fps = self.fps

        rr_sig = self.bandpass_filter(pulse_signal, self.rr_band[0], self.rr_band[1], order=2, fps=effective_fps)
        detrended = signal.detrend(rr_sig) * np.hanning(N)

        nfft = max(2048, 2 ** int(np.ceil(np.log2(N) + 2)))
        fft_vals = np.fft.rfft(detrended, n=nfft)
        freqs = np.fft.rfftfreq(nfft, d=1.0 / effective_fps)
        psd = np.abs(fft_vals) ** 2

        valid_idx = np.where((freqs >= self.rr_band[0]) & (freqs <= self.rr_band[1]))[0]
        if len(valid_idx) == 0:
            return None

        peak_freq = freqs[valid_idx][np.argmax(psd[valid_idx])]
        return float(peak_freq * 60.0)

    def compute_hrv_metrics(
        self, filtered_pulse: np.ndarray, snr: float = 1.0
    ) -> Dict[str, Optional[float]]:
        """
        Compute time-domain HRV metrics: SDNN and RMSSD with physiological plausibility bounds (Change 8).

        WHY: Noise and detection jitter produce wildly inflated HRV artifacts (e.g. RMSSD 300+ ms).
        Resting human physiology for SDNN is typically 15-150 ms and RMSSD is 10-120 ms.
        Values outside these physiological bounds or with poor signal quality (SNR < 35%)
        are reported as unavailable (None / "--") rather than misleading the user.
        """
        if len(filtered_pulse) < int(self.fps * 5) or snr < self.min_snr_threshold:
            return {"sdnn_ms": None, "rmssd_ms": None}

        min_distance = max(int(self.fps * 60.0 / 180.0), 3)
        peaks, _ = signal.find_peaks(
            filtered_pulse,
            distance=min_distance,
            prominence=np.std(filtered_pulse) * 0.40,
        )

        if len(peaks) < 5:
            return {"sdnn_ms": None, "rmssd_ms": None}

        ibi_ms = np.diff(peaks) / self.fps * 1000.0
        # Physiological IBI band (333ms = 180 BPM to 1200ms = 50 BPM)
        valid_ibi = ibi_ms[(ibi_ms >= 333) & (ibi_ms <= 1200)]
        if len(valid_ibi) < 4:
            return {"sdnn_ms": None, "rmssd_ms": None}

        # Check IBI relative successive differences (reject erratic ectopic jumps > 250ms)
        diff_ibi = np.abs(np.diff(valid_ibi))
        valid_diffs = diff_ibi[diff_ibi <= 250.0]
        if len(valid_diffs) < 3:
            return {"sdnn_ms": None, "rmssd_ms": None}

        sdnn = float(np.std(valid_ibi))
        rmssd = float(np.sqrt(np.mean(valid_diffs ** 2)))

        # Enforce Physiological Plausibility Bounds (Change 8)
        # Normal resting ranges: SDNN: 15 - 150 ms, RMSSD: 10 - 120 ms
        if not (15.0 <= sdnn <= 150.0) or not (10.0 <= rmssd <= 120.0):
            return {"sdnn_ms": None, "rmssd_ms": None}

        return {"sdnn_ms": sdnn, "rmssd_ms": rmssd}

    def process(self) -> Dict[str, any]:
        """
        Execute live rolling signal processing pipeline on current sliding buffer.
        """
        rgb_array = np.array(self.rgb_buffer)
        raw_t = np.array(self.timestamp_buffer)

        if len(rgb_array) < int(self.fps * 3):
            return {
                "ready": False,
                "bpm": None,
                "smoothed_bpm": self.current_smoothed_bpm,
                "respiration_rate": self.current_smoothed_rr,
                "snr": 0.0,
                "snr_valid": False,
                "luminance": 0.0,
                "lighting_warning": None,
                "hrv": {"sdnn_ms": None, "rmssd_ms": None},
                "pulse_waveform": np.array([]),
            }

        # Calculate current mean ROI luminance
        latest_rgb = rgb_array[-1]
        luminance = 0.299 * latest_rgb[0] + 0.587 * latest_rgb[1] + 0.114 * latest_rgb[2]

        # 1. Uniform Time Resampling (Change 4)
        uniform_rgb, uniform_times = self.resample_uniform(rgb_array, raw_t)
        N = len(uniform_rgb)
        duration = uniform_times[-1] - uniform_times[0]
        effective_fps = (N - 1) / duration if duration > 0.5 else self.fps

        # 2. POS Extraction
        raw_pulse = self.extract_rppg_pulse(uniform_rgb, fps=effective_fps)

        # 3. Pre-Filter Detrending (Change 7)
        detrended_pulse = self.detrend_signal(raw_pulse)

        # 4. Butterworth Bandpass Filter (58 - 180 BPM)
        filtered_pulse = self.bandpass_filter(detrended_pulse, self.hr_band[0], self.hr_band[1], fps=effective_fps)

        # 5. Welch PSD & Harmonic Disambiguation
        raw_bpm, raw_snr, _, _ = self.estimate_hr_and_snr(filtered_pulse, fps=effective_fps)
        current_time = raw_t[-1] if len(raw_t) > 0 else time.time()

        # 6. Luminance Gating (< 70 sets SNR to 0%)
        lighting_warning = None
        if luminance < self.min_luminance_threshold:
            snr = 0.0
            snr_valid = False
            lighting_warning = "Backlit / Underexposed face - Face a light source"
        else:
            snr = raw_snr
            snr_valid = snr >= self.min_snr_threshold

        # 7. Rolling Median + EMA Smoothing
        if raw_bpm is not None and snr_valid:
            self.recent_bpm_estimates.append(raw_bpm)
            self.last_valid_bpm_time = current_time

            median_bpm = float(np.median(list(self.recent_bpm_estimates)))
            if self.current_smoothed_bpm is None:
                self.current_smoothed_bpm = median_bpm
            else:
                self.current_smoothed_bpm = (
                    (1.0 - self.ema_alpha) * self.current_smoothed_bpm + self.ema_alpha * median_bpm
                )

        # 8. Respiration Rate & HRV with Plausibility Checking (Change 8)
        rr = self.estimate_respiration_rate(raw_pulse)
        if rr is not None and snr >= 0.28:
            self.recent_rr_estimates.append(rr)
            median_rr = float(np.median(list(self.recent_rr_estimates)))
            if self.current_smoothed_rr is None:
                self.current_smoothed_rr = median_rr
            else:
                self.current_smoothed_rr = 0.85 * self.current_smoothed_rr + 0.15 * median_rr

        hrv = self.compute_hrv_metrics(filtered_pulse, snr=snr)

        return {
            "ready": True,
            "bpm": raw_bpm if snr_valid else None,
            "smoothed_bpm": self.current_smoothed_bpm,
            "respiration_rate": self.current_smoothed_rr,
            "snr": snr,
            "snr_valid": snr_valid,
            "luminance": luminance,
            "lighting_warning": lighting_warning,
            "hrv": hrv,
            "pulse_waveform": filtered_pulse,
        }