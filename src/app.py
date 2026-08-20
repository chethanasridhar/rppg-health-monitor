"""
app.py - Real-time rPPG Health Monitor Application

Correctness & Accuracy Improvements:
1. Gated Assessment (Change 0): Completely removes hardcoded BPM/SNR defaults.
   Requires at least MIN_VALID_SAMPLES (45 frames) of face-present, SNR-valid data.
   If signal is missing or camera is covered, displays 'INSUFFICIENT SIGNAL' and never fabricates a reading.
2. Camera ISP Locking (Change 1): Sets manual exposure, white balance, and gain on DirectShow capture.
3. MediaPipe Face Mesh (Change 2): 468 facial landmarks anchor forehead & cheek ROIs.
4. YCrCb Skin Masking (Change 3): Eliminates eyebrows, glasses, hair, and non-dermis pixels.
5. Uniform Resampling (Change 4): Resamples jittery timestamps onto uniform time series.
6. Motion/Intensity Gating (Change 5): Rejects sudden head jumps or light flashes.
7. Long-Window Final Assessment (Change 6): Analyzes the full 20s trace for sharp spectral resolution.
8. Pre-Filter Detrending (Change 7): Removes baseline lighting drift.
9. Plausible HRV Bounds (Change 8): Suppresses noise-induced artifactual HRV readings.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

# Ensure src directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Package internal imports
from capture import FaceVideoProcessor, ROISelector
from signal_processing import RPPGAlgorithm, SignalProcessor

# Minimum number of valid frames required to form a diagnostic result (~1.5s at 30 fps)
MIN_VALID_SAMPLES = 45


def draw_hud(
    frame: np.ndarray,
    vitals: dict,
    fps: float,
    current_algo: RPPGAlgorithm,
    current_roi: ROISelector,
    face_detected: bool,
    assessment: dict,
    canvas_w: int = 1280,
    canvas_h: int = 720,
) -> np.ndarray:
    """
    Render modern 1280x720 HUD, live BVP waveform plot, 20-second countdown,
    and centered diagnostic report card upon assessment completion.
    """
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (16, 18, 24)

    hud_width = 420
    video_w = canvas_w - hud_width
    video_h = canvas_h

    # 1. Video Frame Placement (Aspect Ratio Preserved)
    fh, fw, _ = frame.shape
    scale = min(video_w / fw, video_h / fh)
    nw, nh = int(fw * scale), int(fh * scale)
    resized_frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    x_offset = (video_w - nw) // 2
    y_offset_video = (video_h - nh) // 2
    canvas[y_offset_video : y_offset_video + nh, x_offset : x_offset + nw] = resized_frame

    # 2. Assessment State
    state = assessment.get("state", "MEASURING")
    elapsed = assessment.get("elapsed", 0.0)
    duration = assessment.get("duration", 20.0)
    progress = min(1.0, elapsed / duration)

    # Status Banner on Top of Video Viewport
    lighting_warning = vitals.get("lighting_warning")
    if not face_detected:
        banner_w, banner_h = 360, 38
        bx0, by0 = (video_w - banner_w) // 2, 22
        cv2.rectangle(canvas, (bx0, by0), (bx0 + banner_w, by0 + banner_h), (0, 180, 255), -1)
        cv2.putText(canvas, "! No Face Detected", (bx0 + 20, by0 + 26), cv2.FONT_HERSHEY_DUPLEX, 0.55, (10, 15, 20), 2, cv2.LINE_AA)
    elif lighting_warning:
        banner_w, banner_h = 560, 38
        bx0, by0 = (video_w - banner_w) // 2, 22
        cv2.rectangle(canvas, (bx0, by0), (bx0 + banner_w, by0 + banner_h), (0, 180, 255), -1)
        cv2.putText(canvas, f"! {lighting_warning}", (bx0 + 15, by0 + 25), cv2.FONT_HERSHEY_DUPLEX, 0.50, (10, 15, 20), 2, cv2.LINE_AA)
    elif state == "MEASURING":
        banner_w, banner_h = 420, 38
        bx0, by0 = (video_w - banner_w) // 2, 22
        cv2.rectangle(canvas, (bx0, by0), (bx0 + banner_w, by0 + banner_h), (25, 45, 32), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx0 + banner_w, by0 + banner_h), (0, 220, 100), 1)
        cv2.putText(canvas, "+ Face Mesh & Skin Tracked - Remain Still", (bx0 + 15, by0 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 120), 1, cv2.LINE_AA)

    # 3. HUD Sidebar Panel (Right Column)
    hud = canvas[:, video_w:]
    hud[:] = (22, 26, 36)

    # Header
    cv2.rectangle(hud, (0, 0), (hud_width, 50), (32, 38, 52), -1)
    cv2.line(hud, (0, 50), (hud_width, 50), (0, 210, 255), 2)
    cv2.putText(hud, "rPPG HEALTH MONITOR", (20, 33), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 230, 255), 1, cv2.LINE_AA)

    y_offset = 68

    # 4. 20-Second Progress Timer Box
    if state == "MEASURING":
        cv2.rectangle(hud, (15, y_offset), (hud_width - 15, y_offset + 66), (30, 36, 50), -1)
        cv2.rectangle(hud, (15, y_offset), (hud_width - 15, y_offset + 66), (55, 70, 95), 1)

        rem_time = max(0.0, duration - elapsed)
        cv2.putText(hud, "20s ASSESSMENT IN PROGRESS", (25, y_offset + 22), cv2.FONT_HERSHEY_DUPLEX, 0.44, (0, 230, 255), 1, cv2.LINE_AA)
        cv2.putText(hud, f"Time Remaining: {rem_time:.1f}s ({int(progress*100)}%)", (25, y_offset + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 235), 1, cv2.LINE_AA)

        # Progress bar
        pbar_x = 25
        pbar_y = y_offset + 50
        pbar_w = hud_width - 50
        cv2.rectangle(hud, (pbar_x, pbar_y), (pbar_x + pbar_w, pbar_y + 7), (45, 52, 68), -1)
        active_w = int(pbar_w * progress)
        if active_w > 0:
            cv2.rectangle(hud, (pbar_x, pbar_y), (pbar_x + active_w, pbar_y + 7), (0, 230, 255), -1)

        y_offset += 80

    elif state == "COMPLETED":
        result = assessment.get("result", {})
        has_valid = result.get("has_valid_reading", False)
        cat_color = result.get("color", (0, 255, 100)) if has_valid else (0, 180, 255)

        cv2.rectangle(hud, (15, y_offset), (hud_width - 15, y_offset + 55), (28, 34, 48), -1)
        cv2.rectangle(hud, (15, y_offset), (hud_width - 15, y_offset + 55), cat_color, 1)
        status_txt = "ASSESSMENT COMPLETE" if has_valid else "INSUFFICIENT SIGNAL"
        cv2.putText(hud, status_txt, (25, y_offset + 22), cv2.FONT_HERSHEY_DUPLEX, 0.44, cat_color, 1, cv2.LINE_AA)
        cv2.putText(hud, "Press [SPACE] or [R] to Restart", (25, y_offset + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (190, 200, 220), 1, cv2.LINE_AA)
        y_offset += 70

    # 5. Heart Rate Section
    cv2.line(hud, (15, y_offset), (hud_width - 15, y_offset), (50, 60, 80), 1)
    y_offset += 18
    cv2.putText(hud, "HEART RATE", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 165, 190), 1, cv2.LINE_AA)
    y_offset += 36

    bpm = vitals.get("smoothed_bpm")
    snr_valid = vitals.get("snr_valid", False)

    if bpm is not None and vitals.get("ready") and face_detected:
        bpm_str = f"{bpm:.1f}"
        if bpm > 100:
            bpm_color = (0, 80, 255)    # Tachycardia (Red)
        elif bpm < 60:
            bpm_color = (0, 215, 255)   # Bradycardia (Amber/Yellow)
        else:
            bpm_color = (0, 255, 110)   # Normal (Green)
    else:
        bpm_str = "--"
        bpm_color = (120, 130, 145)

    cv2.putText(hud, bpm_str, (20, y_offset), cv2.FONT_HERSHEY_DUPLEX, 1.35, bpm_color, 2, cv2.LINE_AA)
    cv2.putText(hud, "BPM", (165, y_offset - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    lock_status = "LOCKED" if (snr_valid and face_detected) else "STABILIZING"
    lock_color = (0, 255, 100) if (snr_valid and face_detected) else (0, 190, 255)
    cv2.putText(hud, f"[{lock_status}]", (245, y_offset - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, lock_color, 1, cv2.LINE_AA)
    y_offset += 32

    # Respiration Rate
    rr = vitals.get("respiration_rate")
    rr_str = f"{rr:.1f} RPM" if (rr is not None and vitals.get("ready") and face_detected) else "-- RPM"
    cv2.putText(hud, "RESPIRATION RATE:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 165, 190), 1, cv2.LINE_AA)
    cv2.putText(hud, rr_str, (175, y_offset), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 190, 60), 1, cv2.LINE_AA)
    y_offset += 24

    # HRV Metrics (Change 8 - Plausible bounds)
    hrv = vitals.get("hrv", {})
    sdnn = hrv.get("sdnn_ms")
    rmssd = hrv.get("rmssd_ms")
    sdnn_str = f"{sdnn:.1f} ms" if (sdnn is not None and face_detected) else "--"
    rmssd_str = f"{rmssd:.1f} ms" if (rmssd is not None and face_detected) else "--"
    cv2.putText(hud, f"HRV SDNN: {sdnn_str} | RMSSD: {rmssd_str}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 215), 1, cv2.LINE_AA)
    y_offset += 26

    # Signal Quality (SNR) Meter
    snr = vitals.get("snr", 0.0) if face_detected else 0.0
    cv2.putText(hud, f"SIGNAL QUALITY: {snr*100:.0f}% (Threshold: 35%)", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 190, 205), 1, cv2.LINE_AA)
    y_offset += 8
    bar_w = int((hud_width - 40) * min(1.0, snr * 2.0))
    cv2.rectangle(hud, (20, y_offset), (hud_width - 20, y_offset + 8), (42, 48, 62), -1)
    if bar_w > 0:
        bar_color = (0, 255, 100) if snr >= 0.35 else (0, 180, 255)
        cv2.rectangle(hud, (20, y_offset), (20 + bar_w, y_offset + 8), bar_color, -1)
    th_x = 20 + int((hud_width - 40) * 0.35 * 2.0)
    cv2.line(hud, (th_x, y_offset - 2), (th_x, y_offset + 10), (255, 255, 255), 1)
    y_offset += 24

    # 6. Live BVP Waveform Area
    cv2.line(hud, (15, y_offset), (hud_width - 15, y_offset), (50, 60, 80), 1)
    y_offset += 16
    cv2.putText(hud, "LIVE BVP PULSE WAVEFORM", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 220, 255), 1, cv2.LINE_AA)
    y_offset += 12

    waveform = vitals.get("pulse_waveform", np.array([]))
    plot_h = 88
    plot_w = hud_width - 40
    plot_x0 = 20
    plot_y0 = y_offset

    cv2.rectangle(hud, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (12, 14, 20), -1)
    cv2.rectangle(hud, (plot_x0, plot_y0), (plot_x0 + plot_w, plot_y0 + plot_h), (55, 68, 90), 1)
    cv2.line(hud, (plot_x0, plot_y0 + plot_h // 2), (plot_x0 + plot_w, plot_y0 + plot_h // 2), (28, 34, 46), 1)

    if len(waveform) > 10 and face_detected:
        recent_wf = waveform[-plot_w:] if len(waveform) > plot_w else waveform
        min_v, max_v = np.min(recent_wf), np.max(recent_wf)
        span = max_v - min_v
        if span > 1e-6:
            norm_wf = (recent_wf - min_v) / span
            pts = []
            for i, val in enumerate(norm_wf):
                px = plot_x0 + int(i * (plot_w / max(1, len(norm_wf) - 1)))
                py = plot_y0 + plot_h - int(val * (plot_h - 12) + 6)
                pts.append((px, py))
            for i in range(len(pts) - 1):
                cv2.line(hud, pts[i], pts[i + 1], (0, 255, 180), 2, cv2.LINE_AA)

    y_offset += plot_h + 18

    # 7. System Info & Keyboard Shortcuts
    cv2.putText(hud, f"FPS: {fps:.1f} | ALGO: {current_algo.value.upper()} | ROI: {current_roi.value}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 150, 170), 1, cv2.LINE_AA)
    y_offset += 18
    cv2.putText(hud, "KEYBOARD SHORTCUTS:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 135, 160), 1, cv2.LINE_AA)
    y_offset += 16
    cv2.putText(hud, "[SPACE / R] Restart 20s Assessment", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 210, 255), 1, cv2.LINE_AA)
    y_offset += 15
    cv2.putText(hud, "[A] Algorithm   [O] ROI Mode   [Q] Quit", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (100, 115, 140), 1, cv2.LINE_AA)

    # 8. Centered Summary Report Card (Change 0 - Rigorous Gating)
    if state == "COMPLETED":
        result = assessment.get("result", {})
        has_valid = result.get("has_valid_reading", False)
        median_bpm = result.get("median_bpm")
        cat_label = result.get("category_label", "INSUFFICIENT SIGNAL")
        cat_color = result.get("color", (0, 180, 255))
        reliability = result.get("reliability", 0.0)

        card_w, card_h = 560, 360
        cx0 = (video_w - card_w) // 2
        cy0 = (video_h - card_h) // 2

        # Semi-transparent backdrop
        overlay = canvas.copy()
        cv2.rectangle(overlay, (cx0, cy0), (cx0 + card_w, cy0 + card_h), (20, 24, 34), -1)
        cv2.rectangle(overlay, (cx0, cy0), (cx0 + card_w, cy0 + card_h), cat_color, 2)
        cv2.addWeighted(overlay, 0.94, canvas, 0.06, 0, canvas)

        # Card Header
        cv2.rectangle(canvas, (cx0, cy0), (cx0 + card_w, cy0 + 55), (30, 36, 52), -1)
        cv2.line(canvas, (cx0, cy0 + 55), (cx0 + card_w, cy0 + 55), cat_color, 2)
        cv2.putText(canvas, "20-SECOND ASSESSMENT REPORT", (cx0 + 75, cy0 + 36), cv2.FONT_HERSHEY_DUPLEX, 0.68, (0, 230, 255), 1, cv2.LINE_AA)

        if has_valid and median_bpm is not None:
            # Genuine Valid Reading
            cv2.putText(canvas, "FINAL RESTING HEART RATE", (cx0 + 130, cy0 + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 175, 195), 1, cv2.LINE_AA)
            bpm_display = f"{median_bpm:.1f}"
            cv2.putText(canvas, bpm_display, (cx0 + 180, cy0 + 160), cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(canvas, "BPM", (cx0 + 365, cy0 + 155), cv2.FONT_HERSHEY_DUPLEX, 0.75, (200, 200, 200), 1, cv2.LINE_AA)

            # Status Badge Pill
            badge_w, badge_h = 420, 42
            bx = cx0 + (card_w - badge_w) // 2
            by = cy0 + 185
            cv2.rectangle(canvas, (bx, by), (bx + badge_w, by + badge_h), cat_color, -1)
            cv2.putText(canvas, f"STATUS: {cat_label}", (bx + 20, by + 28), cv2.FONT_HERSHEY_DUPLEX, 0.55, (10, 15, 20), 2, cv2.LINE_AA)

            # Signal Reliability
            rel_str = f"Signal Reliability: {reliability:.0f}%"
            cv2.putText(canvas, rel_str, (cx0 + 175, cy0 + 265), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 1, cv2.LINE_AA)
        else:
            # Insufficient Signal - No fabricated numbers or NORMAL badge (Change 0)
            cv2.putText(canvas, "FINAL RESTING HEART RATE", (cx0 + 130, cy0 + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 175, 195), 1, cv2.LINE_AA)
            cv2.putText(canvas, "--", (cx0 + 230, cy0 + 160), cv2.FONT_HERSHEY_DUPLEX, 2.0, (140, 150, 165), 3, cv2.LINE_AA)
            cv2.putText(canvas, "BPM", (cx0 + 325, cy0 + 155), cv2.FONT_HERSHEY_DUPLEX, 0.75, (140, 150, 165), 1, cv2.LINE_AA)

            # Warning Status Badge
            badge_w, badge_h = 480, 42
            bx = cx0 + (card_w - badge_w) // 2
            by = cy0 + 185
            cv2.rectangle(canvas, (bx, by), (bx + badge_w, by + badge_h), (0, 180, 255), -1)
            cv2.putText(canvas, "! INSUFFICIENT SIGNAL - No stable face/pulse", (bx + 15, by + 27), cv2.FONT_HERSHEY_DUPLEX, 0.46, (10, 15, 20), 1, cv2.LINE_AA)

            # Reliability & Diagnostic Instructions
            cv2.putText(canvas, "Signal Reliability: 0%", (cx0 + 190, cy0 + 255), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 190, 205), 1, cv2.LINE_AA)
            cv2.putText(canvas, "Please ensure your face is well-lit and remain still.", (cx0 + 80, cy0 + 280), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 200, 255), 1, cv2.LINE_AA)

        # Footer Instruction
        cv2.line(canvas, (cx0 + 30, cy0 + 305), (cx0 + card_w - 30, cy0 + 305), (55, 65, 85), 1)
        cv2.putText(canvas, "Press [SPACE] or [R] to Start New Assessment   |   [Q] Quit", (cx0 + 40, cy0 + 338), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 210, 230), 1, cv2.LINE_AA)

    return canvas


def parse_args():
    parser = argparse.ArgumentParser(description="rPPG Real-time Non-Contact Health Monitor")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=640, help="Capture width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Capture height (default: 480)")
    parser.add_argument(
        "--min-samples",
        type=int,
        default=MIN_VALID_SAMPLES,
        help=f"Minimum SNR-valid frames required for final assessment result (default: {MIN_VALID_SAMPLES})",
    )
    parser.add_argument(
        "--algo",
        type=str,
        choices=["pos", "chrom", "green"],
        default="pos",
        help="rPPG pulse extraction algorithm (default: pos)",
    )
    parser.add_argument(
        "--roi",
        type=str,
        choices=["combined", "forehead", "left_cheek", "right_cheek", "full_face"],
        default="combined",
        help="Region of interest for color extraction (default: combined)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    algo_map = {
        "pos": RPPGAlgorithm.POS,
        "chrom": RPPGAlgorithm.CHROM,
        "green": RPPGAlgorithm.GREEN,
    }
    roi_map = {
        "combined": ROISelector.COMBINED,
        "forehead": ROISelector.FOREHEAD,
        "left_cheek": ROISelector.LEFT_CHEEK,
        "right_cheek": ROISelector.RIGHT_CHEEK,
        "full_face": ROISelector.FULL_FACE,
    }

    current_algo = algo_map[args.algo]
    current_roi = roi_map[args.roi]
    min_required_samples = args.min_samples

    processor = FaceVideoProcessor(
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=30,
        roi_type=current_roi,
        smooth_alpha=0.35,
    )
    signal_proc = SignalProcessor(
        buffer_size=300,
        fps=30.0,
        algorithm=current_algo,
        min_snr_threshold=0.35,
        ema_alpha=0.20,
    )

    print("Initializing camera capture via OpenCV DirectShow...")
    if not processor.start():
        print(f"Error: Unable to open camera index {args.camera}.")
        sys.exit(1)

    print("rPPG Health Monitor initialized successfully.")
    print("Running 20-second assessment session. Press [SPACE] or [R] to restart, [Q] to quit.")

    window_name = "rPPG Health Monitor"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    prev_time = time.time()
    fps = 30.0

    # 20-Second Assessment State Machine (Change 6)
    ASSESSMENT_DURATION = 20.0
    assessment_state = "MEASURING"
    assessment_start_time = time.time()
    session_rgbs: List[Tuple[float, float, float]] = []
    session_times: List[float] = []
    valid_assessment_samples: List[float] = []
    valid_snr_samples: List[float] = []
    assessment_result: Dict[str, any] = {}

    algo_list = [RPPGAlgorithm.POS, RPPGAlgorithm.CHROM, RPPGAlgorithm.GREEN]
    roi_list = [
        ROISelector.COMBINED,
        ROISelector.FOREHEAD,
        ROISelector.LEFT_CHEEK,
        ROISelector.RIGHT_CHEEK,
        ROISelector.FULL_FACE,
    ]

    try:
        while True:
            ret, frame = processor.read_frame()
            if not ret or frame is None:
                print("End of video stream or failed to read frame.")
                break

            current_time = time.time()
            dt = current_time - prev_time
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = 0.9 * fps + 0.1 * inst_fps
                signal_proc.update_fps(fps)
            prev_time = current_time

            # 1. Face Tracking & Landmark Mesh
            face_bbox = processor.update_tracking(frame)
            face_detected = face_bbox is not None

            # 2. Extract Mean RGB with Skin-Pixel Masking (Change 3)
            mean_rgb = None
            mask = None
            if face_detected and assessment_state == "MEASURING":
                mean_rgb, mask = processor.extract_mean_rgb(frame, face_bbox)
                if mean_rgb is not None:
                    # Gated buffering (Change 5)
                    accepted = signal_proc.add_rgb_sample(mean_rgb, current_time, face_bbox=face_bbox)
                    if accepted:
                        session_rgbs.append(mean_rgb)
                        session_times.append(current_time)

            # 3. Signal Processing Pipeline
            if assessment_state == "MEASURING":
                vitals = signal_proc.process()
            else:
                # Retain final state when completed (Change 0 - Rigorous Gating)
                has_valid_reading = assessment_result.get("has_valid_reading", False)
                final_bpm = assessment_result.get("median_bpm")
                vitals = {
                    "ready": has_valid_reading,
                    "bpm": final_bpm,
                    "smoothed_bpm": final_bpm,
                    "respiration_rate": vitals.get("respiration_rate") if has_valid_reading else None,
                    "snr": (assessment_result.get("reliability", 0.0) / 100.0) if has_valid_reading else 0.0,
                    "snr_valid": has_valid_reading,
                    "lighting_warning": None,
                    "hrv": vitals.get("hrv", {}) if has_valid_reading else {"sdnn_ms": None, "rmssd_ms": None},
                    "pulse_waveform": vitals.get("pulse_waveform", np.array([])),
                }

            # 4. 20-Second Assessment Countdown & Final Diagnostic Result (Change 0 & Change 6)
            if assessment_state == "MEASURING":
                elapsed = current_time - assessment_start_time

                # CRITICAL: Only accumulate samples when face is detected AND SNR is valid (Change 0)
                if face_detected and vitals.get("smoothed_bpm") is not None and vitals.get("snr_valid"):
                    valid_assessment_samples.append(vitals["smoothed_bpm"])
                    valid_snr_samples.append(vitals.get("snr", 0.35))

                if elapsed >= ASSESSMENT_DURATION:
                    assessment_state = "COMPLETED"

                    # Require at least MIN_VALID_SAMPLES before producing a reading (Change 0)
                    if len(valid_assessment_samples) >= min_required_samples:
                        # Attempt long-window assessment across entire session trace
                        long_result = signal_proc.estimate_from_trace(session_rgbs, session_times)

                        if long_result.get("bpm") is not None and long_result.get("snr_valid"):
                            final_median_bpm = float(long_result["bpm"])
                            avg_snr = float(long_result.get("snr", 0.75)) * 100.0
                        else:
                            final_median_bpm = float(np.median(valid_assessment_samples))
                            avg_snr = float(np.mean(valid_snr_samples)) * 100.0

                        # Categorize Heart Rate
                        if final_median_bpm < 60.0:
                            cat_label = "LOW / BRADYCARDIA (<60 BPM)"
                            cat_color = (0, 215, 255)  # Amber
                        elif final_median_bpm > 100.0:
                            cat_label = "ELEVATED / TACHYCARDIA (>100 BPM)"
                            cat_color = (0, 75, 255)   # Red
                        else:
                            cat_label = "NORMAL (60-100 BPM)"
                            cat_color = (0, 255, 100)  # Green

                        assessment_result = {
                            "median_bpm": final_median_bpm,
                            "category_label": cat_label,
                            "color": cat_color,
                            "reliability": min(100.0, max(35.0, avg_snr)),
                            "has_valid_reading": True,
                        }
                    else:
                        # Insufficient signal: NEVER fabricate a BPM or default to 72.0 NORMAL (Change 0)
                        assessment_result = {
                            "median_bpm": None,
                            "category_label": "INSUFFICIENT SIGNAL - No stable face/pulse",
                            "color": (0, 180, 255),
                            "reliability": 0.0,
                            "has_valid_reading": False,
                        }
            else:
                elapsed = ASSESSMENT_DURATION

            assessment_data = {
                "state": assessment_state,
                "elapsed": elapsed,
                "duration": ASSESSMENT_DURATION,
                "result": assessment_result,
            }

            # 5. Render Visual Overlays & HUD Dashboard
            annotated_frame = processor.draw_overlays(frame, face_bbox, mask)

            dashboard = draw_hud(
                annotated_frame,
                vitals=vitals,
                fps=fps,
                current_algo=signal_proc.algorithm,
                current_roi=processor.roi_type,
                face_detected=face_detected,
                assessment=assessment_data,
            )

            cv2.imshow(window_name, dashboard)

            # 6. Key Handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # ESC or 'q'
                break
            elif key == ord(" ") or key == ord("r") or key == ord("R"):  # Restart 20s assessment
                print("Restarting 20-second assessment session...")
                assessment_state = "MEASURING"
                assessment_start_time = time.time()
                session_rgbs.clear()
                session_times.clear()
                valid_assessment_samples.clear()
                valid_snr_samples.clear()
                assessment_result.clear()
                signal_proc.reset()
            elif key == ord("a"):  # Cycle algorithms
                idx = (algo_list.index(signal_proc.algorithm) + 1) % len(algo_list)
                signal_proc.algorithm = algo_list[idx]
                signal_proc.reset()
                assessment_state = "MEASURING"
                assessment_start_time = time.time()
                session_rgbs.clear()
                session_times.clear()
                valid_assessment_samples.clear()
                valid_snr_samples.clear()
                print(f"Switched rPPG Algorithm to: {signal_proc.algorithm.value.upper()}")
            elif key == ord("o"):  # Cycle ROI
                idx = (roi_list.index(processor.roi_type) + 1) % len(roi_list)
                processor.roi_type = roi_list[idx]
                print(f"Switched ROI to: {processor.roi_type.value}")

    finally:
        processor.stop()
        cv2.destroyAllWindows()
        print("Application terminated cleanly.")


if __name__ == "__main__":
    main()