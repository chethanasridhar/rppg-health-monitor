   # rPPG Non-Contact Health Monitor
   
Real-time non-contact rPPG vitals monitor using MediaPipe Face Mesh, POS pulse extraction, and Welch PSD spectral analysis.

Abstract: This project presents a modular, real-time Remote Photoplethysmography (rPPG) framework for non-invasive physiological monitoring. The pipeline integrates MediaPipe Face Mesh tracking with YCrCb skin-pixel segmentation, POS algorithm pulse extraction, and Welch Power Spectral Density filtering. Reliability is enforced through uniform-time resampling, physiological HRV bounds, and a 20-second steady-state diagnostic gating mechanism to reject motion artifacts and signal fabrication.

--- 

## Project Structure 

``` 
rppg-health-monitor/
├── requirements.txt            # Project dependencies (opencv, mediapipe, scipy, matplotlib)
├── venv/                       # Python virtual environment
├── models/
│   ├── face_landmarker.task                  # MediaPipe FaceLandmarker model bundle
│   └── haarcascade_frontalface_default.xml   # Haar cascade fallback
├── src/
│   ├── __init__.py             # Package exports
│   ├── capture.py              # Camera ISP lock, MediaPipe Face Mesh & YCrCb skin masking
│   ├── signal_processing.py    # Resampling, gating, detrending, POS rPPG, Welch PSD, HRV bounds & EMA
│   └── app.py                  # Anti-fabrication 20s assessment session, HUD dashboard & report card
├── test_accuracy.py            # Accuracy validation harness (MAE, RMSE, Pearson r, Bland-Altman)
└── README.md                   # Documentation and usage guide
```

---

## Core Correctness & Accuracy Features

1. **Anti-Fabrication & Strict Gating (Change 0)**:
   - Completely removes hardcoded default fallbacks (no assumed `72.0 BPM` or `75%` reliability).
   - Requires at least `MIN_VALID_SAMPLES = 45` frames (~1.5s) of genuinely face-present, SNR-valid data before issuing a final diagnosis.
   - If the camera is covered or no stable face is detected, the report card displays **`INSUFFICIENT SIGNAL - No stable face/pulse`** with `-- BPM` and `0%` reliability.

2. **Camera ISP Locking (`FaceVideoProcessor.start`)**:
   - Disables auto-exposure, auto-white-balance, and auto-gain on the camera sensor (`cv2.CAP_PROP_AUTO_EXPOSURE`, `cv2.CAP_PROP_AUTO_WB`, `cv2.CAP_PROP_GAIN`).
   - *Why*: Periodic firmware brightness and tint adjustments create 5–10% intensity shifts that overpower the subtle ~1% photoplethysmographic signal.

3. **MediaPipe Face Mesh Tracking (`src/capture.py`)**:
   - 468 precise 3D facial landmarks track anatomical forehead and left/right malar cheek regions as the head moves, with kinematic exponential smoothing ($\alpha = 0.35$). Haar cascade is retained as an automatic fallback.

4. **Skin-Pixel Masking (`YCrCb`)**:
   - Intersects anatomical ROIs with color segmentation ($Cr \in [133, 173]$, $Cb \in [77, 127]$) to filter out eyebrows, dark hair, glasses glint, and background edges.

5. **Uniform-Time Resampling (`resample_uniform`)**:
   - Interpolates jittery camera samples onto a strict uniform time grid using recorded timestamps before filtering, eliminating spectral peak smearing.

6. **Motion & Intensity Quality Gating (`add_rgb_sample`)**:
   - Rejects frames with abrupt face displacement ($>15\text{ px}$) or sudden illumination flash ($>25\text{ units}$) before they poison the sliding buffer.

7. **Long-Window Assessment (`estimate_from_trace`)**:
   - At $t = 20\text{s}$, computes the final resting heart rate over the full 15–20s steady session for high frequency resolution ($\Delta f = 1/20 = 0.05\text{ Hz} = 3\text{ BPM}$).

8. **Pre-Filter Linear Detrending (`detrend_signal`)**:
   - Removes slow ambient lighting drift prior to the Butterworth bandpass filter ($58 - 180\text{ BPM}$), preventing low-frequency baseline leakage.

9. **Physiological HRV Sanity Bounds (`compute_hrv_metrics`)**:
   - Enforces human resting bounds (SDNN: 15–150 ms, RMSSD: 10–120 ms). Rejects noise-induced inflated artifacts (e.g. 300+ ms RMSSD) and displays `--` when signal quality is insufficient.

---

## Quick Start

### 1. Run Live Application

```powershell
.\venv\Scripts\python.exe src/app.py
```

### 2. Accuracy Benchmarking & Testing

- **Run Synthetic Sanity Unit Test**:
  ```powershell
  .\venv\Scripts\python.exe test_accuracy.py --sanity-only
  ```

- **Run Ground-Truth Accuracy Validation** (against recorded video and oximeter CSV):
  ```powershell
  .\venv\Scripts\python.exe test_accuracy.py --video data/subject_01.mp4 --ground-truth data/oximeter_01.csv --plot bland_altman.png
  ```

---

## Real-Time Keyboard Controls

| Key | Action |
|---|---|
| **`[SPACE]` / `[R]`** | Start / Restart 20-Second Assessment |
| **`[A]`** | Cycle rPPG algorithm (`POS` $\rightarrow$ `CHROM` $\rightarrow$ `GREEN`) |
| **`[O]`** | Cycle Region of Interest (`Combined` $\rightarrow$ `Forehead` $\rightarrow$ `Left Cheek` $\rightarrow$ `Right Cheek` $\rightarrow$ `Full Face`) |
| **`[Q]` / `[ESC]`** | Quit application |
