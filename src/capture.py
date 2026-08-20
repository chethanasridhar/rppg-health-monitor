"""
capture.py - Real-time Video Capture, Face Tracking, and Skin-Pixel ROI Extraction

Accuracy Improvements:
1. Camera ISP Locking: Disables auto-exposure, auto-white-balance, and auto-gain
   to prevent camera firmware adjustments from overpowering the ~1% pulsatile rPPG signal.
2. MediaPipe Face Mesh Tracking: Uses 468 precise facial landmarks to anchor
   forehead and cheek ROIs to anatomical skin points during movement, with Haar cascade fallback.
3. Kinematic Exponential Smoothing (alpha=0.35): Eliminates frame-to-frame boundary jitter.
4. Skin-Pixel Masking (YCrCb): Intersects anatomical ROIs with color segmentation to exclude
   eyebrows, dark hair, glasses reflections, and background edges.
"""

import os
import urllib.request
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2
import numpy as np

# Try importing MediaPipe for high-precision 468-point facial landmark tracking
MEDIAPIPE_AVAILABLE = False
try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False


class ROISelector(Enum):
    """Supported Regions of Interest for facial color extraction."""
    COMBINED = "combined"
    FOREHEAD = "forehead"
    LEFT_CHEEK = "left_cheek"
    RIGHT_CHEEK = "right_cheek"
    FULL_FACE = "full_face"


# YCrCb Skin Color Threshold Constants
# Standard ranges for human skin across diverse complexions:
# Cr (Red difference chrominance): ~[133, 173]
# Cb (Blue difference chrominance): ~[77, 127]
SKIN_CR_MIN = 133
SKIN_CR_MAX = 173
SKIN_CB_MIN = 77
SKIN_CB_MAX = 127

# MediaPipe model paths
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "face_landmarker.task"

# Haar cascade paths for fallback
HAAR_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
DEFAULT_HAAR_PATH = DEFAULT_MODEL_DIR / "haarcascade_frontalface_default.xml"


def ensure_models_exist():
    """Ensure required ML task assets and Haar cascade are available locally."""
    DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not DEFAULT_MODEL_PATH.exists():
        print(f"Downloading face landmarker model to {DEFAULT_MODEL_PATH}...")
        try:
            urllib.request.urlretrieve(MODEL_URL, str(DEFAULT_MODEL_PATH))
            print("Downloaded FaceLandmarker model successfully.")
        except Exception as e:
            print(f"Warning: Failed to download FaceLandmarker model: {e}")

    if not DEFAULT_HAAR_PATH.exists():
        try:
            urllib.request.urlretrieve(HAAR_URL, str(DEFAULT_HAAR_PATH))
        except Exception:
            pass


class FaceVideoProcessor:
    """
    Video capture and kinematic face tracking processor.
    Locks camera sensor ISP parameters, tracks face using MediaPipe (or Haar fallback),
    applies kinematic smoothing, and performs skin-pixel segmentation.
    """

    # Precise 468-point landmark indices for non-occluded facial skin patches
    FOREHEAD_POLYGON = [68, 104, 69, 108, 151, 337, 299, 298, 301, 284, 338, 10, 109, 54, 67]
    RIGHT_CHEEK_POLYGON = [117, 118, 119, 100, 126, 209, 198, 131, 142, 203, 116]
    LEFT_CHEEK_POLYGON = [346, 347, 348, 329, 355, 429, 420, 360, 371, 423, 345]

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        roi_type: ROISelector = ROISelector.COMBINED,
        smooth_alpha: float = 0.35,
        # Camera ISP Lock parameters (Change 1)
        auto_exposure: float = 0.25,      # 0.25 = manual mode on most Windows DShow/UVC drivers
        exposure: Optional[float] = -6.0,  # Manual exposure step (~1/64s)
        auto_wb: float = 0.0,             # 0 = manual white balance
        wb_temperature: float = 4600.0,   # Fixed daylight/indoor color temp (~4600K)
        gain: float = 0.0,                # 0 = minimal sensor gain to reduce thermal noise
    ):
        """
        Initialize video capture and face tracking detectors with configurable ISP lock.
        """
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.roi_type = roi_type
        self.smooth_alpha = smooth_alpha

        # ISP lock settings
        self.auto_exposure = auto_exposure
        self.exposure = exposure
        self.auto_wb = auto_wb
        self.wb_temperature = wb_temperature
        self.gain = gain

        ensure_models_exist()

        # Initialize MediaPipe Face Landmarker if available
        self.landmarker = None
        if MEDIAPIPE_AVAILABLE and DEFAULT_MODEL_PATH.exists():
            try:
                base_options = python.BaseOptions(model_asset_path=str(DEFAULT_MODEL_PATH))
                options = vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                    output_face_blendshapes=False,
                    output_facial_transformation_matrixes=False,
                )
                self.landmarker = vision.FaceLandmarker.create_from_options(options)
            except Exception as e:
                print(f"[FaceVideoProcessor] MediaPipe init failed ({e}), using Haar cascade.")

        # Haar Cascade Fallback
        cascade_file = str(DEFAULT_HAAR_PATH) if DEFAULT_HAAR_PATH.exists() else os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.face_cascade = cv2.CascadeClassifier(cascade_file)

        self.cap: Optional[cv2.VideoCapture] = None

        # Kinematic smoothing states
        self.smoothed_bbox: Optional[np.ndarray] = None
        self.current_landmarks: Optional[List[Tuple[int, int]]] = None
        self.missed_detection_count: int = 0
        self.max_missed_frames: int = 15

    def start(self) -> bool:
        """
        Start the video capture device using DirectShow backend and lock camera ISP settings.
        WHY: Disabling auto-exposure and auto-white-balance prevents periodic firmware brightness
        and tint adjustments that easily drown out the subtle 1% photoplethysmographic signal.
        """
        if os.name == "nt":
            self.cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.camera_index)

        if not self.cap or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap or not self.cap.isOpened():
                return False

        # Set capture resolution & framerate
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        # Apply Camera ISP Locks (Change 1)
        isp_settings = [
            ("AUTO_EXPOSURE", cv2.CAP_PROP_AUTO_EXPOSURE, self.auto_exposure),
            ("AUTO_WB", cv2.CAP_PROP_AUTO_WB, self.auto_wb),
            ("WB_TEMPERATURE", cv2.CAP_PROP_WB_TEMPERATURE, self.wb_temperature),
            ("GAIN", cv2.CAP_PROP_GAIN, self.gain),
        ]
        if self.exposure is not None:
            isp_settings.append(("EXPOSURE", cv2.CAP_PROP_EXPOSURE, self.exposure))

        for name, prop_id, target_val in isp_settings:
            self.cap.set(prop_id, target_val)
            actual_val = self.cap.get(prop_id)
            # Log driver status if setting was rejected or differs significantly
            if actual_val != target_val and abs(actual_val - target_val) > 1.0:
                print(f"[Camera ISP Warning] {name} requested {target_val}, driver reports {actual_val}")

        return True

    def stop(self) -> None:
        """Release camera and ML resources."""
        if self.cap and self.cap.isOpened():
            self.cap.release()
        if self.landmarker:
            self.landmarker.close()

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single frame from the camera stream."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    def get_landmarks(self, frame_rgb: np.ndarray) -> Optional[List[Tuple[int, int]]]:
        """
        Detect MediaPipe Face Mesh landmarks.
        WHY: Mesh landmarks provide anatomical point anchoring rather than a box approximation.
        """
        if self.landmarker is None:
            return None

        h, w, _ = frame_rgb.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        try:
            result = self.landmarker.detect(mp_image)
            if not result.face_landmarks or len(result.face_landmarks) == 0:
                return None

            landmarks = []
            for lm in result.face_landmarks[0]:
                landmarks.append((int(lm.x * w), int(lm.y * h)))
            return landmarks
        except Exception:
            return None

    def update_tracking(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Update face tracking using MediaPipe Face Mesh with Haar Cascade fallback,
        applying kinematic exponential smoothing (alpha=0.35) to eliminate jitter.

        Returns:
            Smoothed (x, y, w, h) bounding box.
        """
        fh, fw = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. Primary: MediaPipe Face Mesh (Change 2)
        landmarks = self.get_landmarks(frame_rgb)
        raw_face = None

        if landmarks is not None and len(landmarks) > 0:
            self.current_landmarks = landmarks
            xs = [pt[0] for pt in landmarks]
            ys = [pt[1] for pt in landmarks]
            min_x, max_x = max(0, min(xs)), min(fw, max(xs))
            min_y, max_y = max(0, min(ys)), min(fh, max(ys))
            raw_face = (min_x, min_y, max_x - min_x, max_y - min_y)
        else:
            # 2. Fallback: Haar Cascade
            self.current_landmarks = None
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if not self.face_cascade.empty():
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80)
                )
                if len(faces) > 0:
                    raw_face = tuple(max(faces, key=lambda b: b[2] * b[3]))

        # Kinematic Exponential Smoothing
        if raw_face is not None:
            self.missed_detection_count = 0
            raw_arr = np.array(raw_face, dtype=np.float32)

            if self.smoothed_bbox is None:
                self.smoothed_bbox = raw_arr
            else:
                self.smoothed_bbox = (1.0 - self.smooth_alpha) * self.smoothed_bbox + self.smooth_alpha * raw_arr
        else:
            self.missed_detection_count += 1
            if self.missed_detection_count > self.max_missed_frames:
                self.smoothed_bbox = None
                self.current_landmarks = None

        if self.smoothed_bbox is None:
            return None

        x, y, w, h = [int(v) for v in self.smoothed_bbox]
        x = max(0, min(x, fw - 10))
        y = max(0, min(y, fh - 10))
        w = max(10, min(w, fw - x))
        h = max(10, min(h, fh - y))
        return (x, y, w, h)

    def extract_roi_mask(
        self,
        shape: Tuple[int, int],
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        landmarks: Optional[List[Tuple[int, int]]] = None,
    ) -> np.ndarray:
        """
        Construct binary anatomical ROI mask using MediaPipe landmark polygons
        or smoothed geometric regions as fallback.
        """
        h, w = shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        active_landmarks = landmarks if landmarks is not None else self.current_landmarks

        # 1. Use MediaPipe landmark polygons when available
        if active_landmarks is not None and len(active_landmarks) >= 400:
            def fill_polygon_points(indices: List[int]):
                pts = np.array([active_landmarks[idx] for idx in indices if idx < len(active_landmarks)], dtype=np.int32)
                if len(pts) >= 3:
                    hull = cv2.convexHull(pts)
                    cv2.fillConvexPoly(mask, hull, 255)

            if self.roi_type == ROISelector.FOREHEAD:
                fill_polygon_points(self.FOREHEAD_POLYGON)
            elif self.roi_type == ROISelector.LEFT_CHEEK:
                fill_polygon_points(self.LEFT_CHEEK_POLYGON)
            elif self.roi_type == ROISelector.RIGHT_CHEEK:
                fill_polygon_points(self.RIGHT_CHEEK_POLYGON)
            elif self.roi_type == ROISelector.COMBINED:
                fill_polygon_points(self.FOREHEAD_POLYGON)
                fill_polygon_points(self.LEFT_CHEEK_POLYGON)
                fill_polygon_points(self.RIGHT_CHEEK_POLYGON)
            elif self.roi_type == ROISelector.FULL_FACE:
                pts = np.array(active_landmarks, dtype=np.int32)
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(mask, hull, 255)
            return mask

        # 2. Geometric fallback from smoothed face bounding box
        if face_bbox is not None:
            bx, by, bw, bh = face_bbox
            def add_rect(rx, ry, rw, rh):
                x1 = max(0, min(rx, w - 1))
                y1 = max(0, min(ry, h - 1))
                x2 = max(x1 + 1, min(rx + rw, w))
                y2 = max(y1 + 1, min(ry + rh, h))
                mask[y1:y2, x1:x2] = 255

            if self.roi_type == ROISelector.FOREHEAD:
                add_rect(int(bx + 0.23 * bw), int(by + 0.08 * bh), int(0.54 * bw), int(0.18 * bh))
            elif self.roi_type == ROISelector.LEFT_CHEEK:
                add_rect(int(bx + 0.16 * bw), int(by + 0.50 * bh), int(0.24 * bw), int(0.20 * bh))
            elif self.roi_type == ROISelector.RIGHT_CHEEK:
                add_rect(int(bx + 0.60 * bw), int(by + 0.50 * bh), int(0.24 * bw), int(0.20 * bh))
            elif self.roi_type == ROISelector.COMBINED:
                add_rect(int(bx + 0.23 * bw), int(by + 0.08 * bh), int(0.54 * bw), int(0.18 * bh))
                add_rect(int(bx + 0.16 * bw), int(by + 0.50 * bh), int(0.24 * bw), int(0.20 * bh))
                add_rect(int(bx + 0.60 * bw), int(by + 0.50 * bh), int(0.24 * bw), int(0.20 * bh))
            elif self.roi_type == ROISelector.FULL_FACE:
                add_rect(bx, by, bw, bh)

        return mask

    def extract_mean_rgb(
        self,
        frame_bgr: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]] = None,
        landmarks: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[Optional[Tuple[float, float, float]], Optional[np.ndarray]]:
        """
        Extract spatial average RGB values within anatomical ROIs intersected with
        a YCrCb skin-color mask (Change 3).

        WHY: Skin-pixel masking strips out dark eyebrows, hair strands, glasses glares,
        and nostrils, isolating pure dermis tissue where capillary pulsatile perfusion occurs.

        Returns:
            Tuple of ((R_mean, G_mean, B_mean), final_skin_roi_mask) or (None, None).
        """
        if face_bbox is None and landmarks is None and self.smoothed_bbox is None and self.current_landmarks is None:
            return None, None

        # 1. Generate anatomical ROI mask
        roi_mask = self.extract_roi_mask(frame_bgr.shape, face_bbox=face_bbox, landmarks=landmarks)
        if cv2.countNonZero(roi_mask) < 30:
            return None, roi_mask

        # 2. Skin Color Segmentation via YCrCb (Change 3)
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(
            ycrcb,
            (0, SKIN_CR_MIN, SKIN_CB_MIN),
            (255, SKIN_CR_MAX, SKIN_CB_MAX),
        )

        # 3. Intersect anatomical ROI with skin-pixel mask
        final_mask = cv2.bitwise_and(roi_mask, skin_mask)
        surviving_pixels = cv2.countNonZero(final_mask)

        # If too few skin pixels survive (e.g. extreme lighting or occlusion), reject frame
        if surviving_pixels < 30:
            return None, final_mask

        # 4. Average only surviving skin pixels
        mean_bgr = cv2.mean(frame_bgr, mask=final_mask)[:3]
        mean_rgb = (float(mean_bgr[2]), float(mean_bgr[1]), float(mean_bgr[0]))

        return mean_rgb, final_mask

    def draw_overlays(
        self,
        frame: np.ndarray,
        face_bbox: Optional[Tuple[int, int, int, int]],
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Draw smoothed face boundary and highlighted anatomical skin ROIs onto the frame.
        """
        output = frame.copy()

        # Draw ROI contours if mask is available
        if mask is not None and cv2.countNonZero(mask) > 0:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(output, contours, -1, (0, 255, 120), 2, cv2.LINE_AA)
        elif face_bbox is not None:
            x, y, w, h = face_bbox
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 200, 255), 1, cv2.LINE_AA)

        return output