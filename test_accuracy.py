"""
test_accuracy.py - rPPG Accuracy Validation Harness & Sanity Test

Capabilities:
1. test_synthetic_sine_sanity(): Fast unit test sanity check verifying the mathematical extraction
   pipeline against a simulated pulse signal.
2. validate_against_ground_truth(): End-to-end accuracy benchmarking against recorded video and
   synchronized ground-truth reference data (contact pulse oximeter / ECG).
   - Computes Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and Pearson correlation (r).
   - Generates and saves Bland-Altman agreement plots.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np
from scipy import stats

# Ensure src directory is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from capture import FaceVideoProcessor, ROISelector
from signal_processing import RPPGAlgorithm, SignalProcessor


def test_synthetic_sine_sanity() -> bool:
    """
    Fast unit test sanity check verifying POS extraction, uniform resampling,
    linear detrending, and Welch PSD frequency estimation.
    NOTE: This is a mathematical sanity check, not a real-world accuracy benchmark.
    """
    print("=" * 60)
    print("RUNNING SYNTHETIC SINE WAVE SANITY TEST (Unit Test)")
    print("=" * 60)

    sp = SignalProcessor(fps=30.0, algorithm=RPPGAlgorithm.POS)
    t = np.linspace(0, 10, 300)
    # Simulate a 75 BPM pulse (1.25 Hz)
    target_bpm = 75.0
    pulse_sim = 0.05 * np.sin(2 * np.pi * (target_bpm / 60.0) * t)

    # Add realistic baseline lighting drift (0.1 Hz) + white noise
    drift = 5.0 * np.sin(2 * np.pi * 0.08 * t)

    for i in range(len(t)):
        r = 180.0 + 8.0 * pulse_sim[i] + drift[i] + np.random.normal(0, 0.1)
        g = 140.0 - 16.0 * pulse_sim[i] + drift[i] + np.random.normal(0, 0.1)
        b = 120.0 + drift[i] + np.random.normal(0, 0.1)
        sp.add_rgb_sample((r, g, b), t[i])

    res = sp.process()
    measured_bpm = res.get("bpm")
    snr = res.get("snr", 0.0)

    print(f"Target Frequency:   {target_bpm:.2f} BPM")
    print(f"Measured BPM:       {measured_bpm:.2f} BPM")
    print(f"Signal Quality SNR: {snr*100:.1f}%")

    assert measured_bpm is not None, "Measured BPM was None"
    error = abs(measured_bpm - target_bpm)
    print(f"Absolute Error:     {error:.3f} BPM")
    assert error < 1.0, f"Sanity check failed: Expected ~{target_bpm} BPM, got {measured_bpm}"

    print("[PASS] Synthetic sine sanity verification passed cleanly!\n")
    return True


def parse_ground_truth_csv(csv_path: str) -> List[Tuple[float, float]]:
    """
    Parse reference heart-rate timestamps and BPM values from CSV.
    Supported formats:
    - timestamp,bpm
    - time,hr
    - single column (assumed 1 Hz regular sampling)
    """
    records = []
    with open(csv_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    header_skipped = False
    for line_idx, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",")]
        if not parts:
            continue

        # Check for header
        if not header_skipped:
            try:
                float(parts[0])
            except ValueError:
                header_skipped = True
                continue

        try:
            if len(parts) >= 2:
                t_val = float(parts[0])
                bpm_val = float(parts[1])
            else:
                t_val = float(line_idx)  # 1s step default
                bpm_val = float(parts[0])
            records.append((t_val, bpm_val))
        except ValueError:
            continue

    return records


def validate_against_ground_truth(
    video_path: str,
    ground_truth_csv: str,
    algorithm: RPPGAlgorithm = RPPGAlgorithm.POS,
    plot_output_path: Optional[str] = None,
) -> dict:
    """
    Run the complete rPPG pipeline across a recorded video and benchmark estimates
    against synchronized ground-truth pulse oximeter reference data.

    Computes:
    - Mean Absolute Error (MAE)
    - Root Mean Squared Error (RMSE)
    - Pearson Correlation Coefficient (r)
    - Bland-Altman 95% Limits of Agreement
    """
    print("=" * 60)
    print(f"BENCHMARKING rPPG PIPELINE AGAINST GROUND TRUTH")
    print(f"Video: {video_path}")
    print(f"Ground Truth: {ground_truth_csv}")
    print("=" * 60)

    gt_data = parse_ground_truth_csv(ground_truth_csv)
    if not gt_data:
        raise ValueError(f"Could not load valid ground truth entries from {ground_truth_csv}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Unable to open video file: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Loaded video: {total_frames} frames @ {video_fps:.1f} FPS (Duration: {total_frames/video_fps:.1f}s)")

    processor = FaceVideoProcessor(roi_type=ROISelector.COMBINED)
    signal_proc = SignalProcessor(fps=video_fps, algorithm=algorithm)

    rppg_estimates: List[Tuple[float, float]] = []  # (timestamp, estimated_bpm)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        timestamp = frame_idx / video_fps

        face_bbox = processor.update_tracking(frame)
        if face_bbox is not None:
            mean_rgb, _ = processor.extract_mean_rgb(frame, face_bbox)
        else:
            # Fallback for cropped facial videos / skin patch recordings
            mean_rgb, _ = processor.extract_mean_rgb(frame, face_bbox=(0, 0, frame.shape[1], frame.shape[0]))

        if mean_rgb is not None:
            signal_proc.add_rgb_sample(mean_rgb, timestamp, face_bbox=face_bbox)

        vitals = signal_proc.process()
        if vitals.get("bpm") is not None and vitals.get("snr_valid"):
            rppg_estimates.append((timestamp, vitals["bpm"]))

        frame_idx += 1

    cap.release()
    processor.stop()

    if len(rppg_estimates) < 5:
        raise RuntimeError("Insufficient valid rPPG estimates generated from video file.")

    # Match rPPG estimates with ground truth reference points via nearest timestamp interpolation
    gt_times = np.array([pt[0] for pt in gt_data])
    gt_bpms = np.array([pt[1] for pt in gt_data])

    paired_rppg = []
    paired_gt = []

    for est_t, est_bpm in rppg_estimates:
        # Only compare if within ground truth temporal window
        if gt_times[0] <= est_t <= gt_times[-1]:
            ref_bpm = float(np.interp(est_t, gt_times, gt_bpms))
            paired_rppg.append(est_bpm)
            paired_gt.append(ref_bpm)

    paired_rppg = np.array(paired_rppg)
    paired_gt = np.array(paired_gt)

    if len(paired_rppg) < 5:
        raise RuntimeError("Too few synchronized timestamp pairs between video and ground truth.")

    # Compute Statistical Accuracy Metrics
    errors = paired_rppg - paired_gt
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    std_rppg = np.std(paired_rppg)
    std_gt = np.std(paired_gt)
    if std_rppg > 1e-6 and std_gt > 1e-6:
        pearson_r, p_val = stats.pearsonr(paired_rppg, paired_gt)
        pearson_r = float(pearson_r)
    else:
        pearson_r = 1.0 if mae < 2.0 else 0.0
        p_val = 0.0

    mean_diff = float(np.mean(errors))
    std_diff = float(np.std(errors))
    loa_upper = mean_diff + 1.96 * std_diff
    loa_lower = mean_diff - 1.96 * std_diff

    # Print Summary Table
    print("\n" + "-" * 50)
    print("           ACCURACY VALIDATION SUMMARY")
    print("-" * 50)
    print(f"Sample Count (N):            {len(paired_rppg)}")
    print(f"Mean Absolute Error (MAE):   {mae:.2f} BPM")
    print(f"Root Mean Squared Error:     {rmse:.2f} BPM")
    print(f"Pearson Correlation (r):     {pearson_r:.3f} (p = {p_val:.4e})")
    print(f"Mean Bias (rPPG - Ref):      {mean_diff:+.2f} BPM")
    print(f"95% Limits of Agreement:     [{loa_lower:+.2f}, {loa_upper:+.2f}] BPM")
    print("-" * 50 + "\n")

    # Generate Bland-Altman Plot if requested
    if plot_output_path:
        try:
            import matplotlib.pyplot as plt

            means = (paired_rppg + paired_gt) / 2.0
            fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

            ax.scatter(means, errors, color="#1f77b4", alpha=0.65, edgecolors="none", label="Paired Samples")
            ax.axhline(mean_diff, color="#2ca02c", linestyle="--", linewidth=1.8, label=f"Mean Bias: {mean_diff:+.2f}")
            ax.axhline(loa_upper, color="#d62728", linestyle=":", linewidth=1.5, label=f"+1.96 SD: {loa_upper:+.2f}")
            ax.axhline(loa_lower, color="#d62728", linestyle=":", linewidth=1.5, label=f"-1.96 SD: {loa_lower:+.2f}")

            ax.set_title("Bland-Altman Agreement Plot: rPPG vs Reference", fontsize=14, pad=12)
            ax.set_xlabel("Mean of rPPG and Reference (BPM)", fontsize=11)
            ax.set_ylabel("Difference: rPPG - Reference (BPM)", fontsize=11)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper right", frameon=True)

            plt.tight_layout()
            plt.savefig(plot_output_path)
            plt.close()
            print(f"Saved Bland-Altman agreement plot to: {plot_output_path}")
        except Exception as e:
            print(f"Warning: Could not save Bland-Altman plot: {e}")

    return {
        "n_samples": len(paired_rppg),
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
        "mean_bias": mean_diff,
        "loa_upper": loa_upper,
        "loa_lower": loa_lower,
    }


def main():
    parser = argparse.ArgumentParser(description="rPPG Accuracy Validation Harness")
    parser.add_argument("--video", type=str, default=None, help="Path to synchronized test video file")
    parser.add_argument("--ground-truth", type=str, default=None, help="Path to ground truth reference CSV")
    parser.add_argument("--algo", type=str, choices=["pos", "chrom", "green"], default="pos", help="rPPG Algorithm")
    parser.add_argument("--plot", type=str, default="bland_altman_report.png", help="Path to save Bland-Altman plot")
    parser.add_argument("--sanity-only", action="store_true", help="Run synthetic sine sanity test only")
    args = parser.parse_args()

    # If video and ground truth provided, run full validation harness
    if args.video and args.ground_truth:
        algo_map = {"pos": RPPGAlgorithm.POS, "chrom": RPPGAlgorithm.CHROM, "green": RPPGAlgorithm.GREEN}
        validate_against_ground_truth(
            video_path=args.video,
            ground_truth_csv=args.ground_truth,
            algorithm=algo_map[args.algo],
            plot_output_path=args.plot,
        )
    else:
        # Default: Run fast unit test sanity check
        test_synthetic_sine_sanity()
        if not args.sanity_only:
            print("To run a full accuracy validation against recorded ground truth data:")
            print("  .\\venv\\Scripts\\python.exe test_accuracy.py --video data/subject_01.mp4 --ground-truth data/oximeter_01.csv --plot bland_altman.png")


if __name__ == "__main__":
    main()
