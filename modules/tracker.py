import cv2
import numpy as np
from collections import deque

# ── MediaPipe import: support both legacy and new Tasks API ──────────────────
import mediapipe as mp

_USE_TASKS = False
try:
    _test = mp.solutions.hands
    print("[tracker] Using MediaPipe legacy solutions API")
except AttributeError:
    _USE_TASKS = True
    print("[tracker] Using MediaPipe Tasks API (0.10.15+)")

if _USE_TASKS:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
    import urllib.request, os, tempfile

    _MODEL_PATH = os.path.join(tempfile.gettempdir(), "hand_landmarker.task")

    def _ensure_model():
        if not os.path.exists(_MODEL_PATH):
            print("[tracker] Downloading hand_landmarker.task model (~9 MB)...")
            url = ("https://storage.googleapis.com/mediapipe-models/"
                   "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
            urllib.request.urlretrieve(url, _MODEL_PATH)
            print("[tracker] Model downloaded.")
        return _MODEL_PATH


class _LandmarkSmoother:
    """Exponential-moving-average smoother per landmark."""
    def __init__(self, alpha: float = 0.45):
        self.alpha = alpha
        self._ema = {}

    def smooth(self, hand_idx, raw):
        if hand_idx not in self._ema:
            self._ema[hand_idx] = raw.copy()
        else:
            self._ema[hand_idx] = (
                self.alpha * raw + (1 - self.alpha) * self._ema[hand_idx]
            )
        return self._ema[hand_idx].copy()

    def remove(self, hand_idx):
        self._ema.pop(hand_idx, None)


class HandTracker:
    """
    Processes a BGR frame and returns structured hand data.
    Supports both legacy MediaPipe (solutions.hands) and
    the new Tasks API (mediapipe >= 0.10.15).

    Returns dict {hand_index: HandInfo} where HandInfo has keys:
      lm          - (21,3) float array, pixel-space x,y + z
      lm_norm     - (21,3) float array, 0-1 normalised
      handedness  - 'Left' | 'Right'
      wrist       - (x,y) pixel tuple
      bbox        - (x1,y1,x2,y2) pixel bbox
      index       - hand index int
    """

    WRIST = 0

    def __init__(self, max_hands=2, detection_conf=0.7, tracking_conf=0.6):
        self._smoother  = _LandmarkSmoother(alpha=0.45)
        self._active_ids = set()
        self._max_hands = max_hands

        if not _USE_TASKS:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
            self._process = self._process_legacy
        else:
            model_path = _ensure_model()
            options = HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=detection_conf,
                min_hand_presence_confidence=detection_conf,
                min_tracking_confidence=tracking_conf,
            )
            self._landmarker = HandLandmarker.create_from_options(options)
            self._frame_ts   = 0
            self._process    = self._process_tasks

    def process(self, frame_bgr):
        return self._process(frame_bgr)

    def _process_legacy(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        output = {}
        if not results.multi_hand_landmarks:
            self._cleanup(set())
            return output

        current_ids = set()
        for i, (hand_lm, handedness) in enumerate(
            zip(results.multi_hand_landmarks, results.multi_handedness)
        ):
            current_ids.add(i)
            raw_norm = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32
            )
            output[i] = self._build_info(i, raw_norm, w, h,
                                          handedness.classification[0].label)
        self._cleanup(current_ids)
        return output

    def _process_tasks(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        self._frame_ts += 33

        rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_img, self._frame_ts)

        output = {}
        if not result.hand_landmarks:
            self._cleanup(set())
            return output

        current_ids = set()
        for i, (landmarks, handedness_list) in enumerate(
            zip(result.hand_landmarks, result.handedness)
        ):
            current_ids.add(i)
            raw_norm = np.array(
                [[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32
            )
            label = handedness_list[0].display_name
            output[i] = self._build_info(i, raw_norm, w, h, label)

        self._cleanup(current_ids)
        return output

    def _build_info(self, i, raw_norm, w, h, label):
        smooth_norm = self._smoother.smooth(i, raw_norm)
        lm_px       = smooth_norm.copy()
        lm_px[:, 0] *= w
        lm_px[:, 1] *= h
        xs, ys = lm_px[:, 0], lm_px[:, 1]
        pad    = 20
        bbox   = (
            int(max(0,  xs.min() - pad)),
            int(max(0,  ys.min() - pad)),
            int(min(w,  xs.max() + pad)),
            int(min(h,  ys.max() + pad)),
        )
        return {
            "lm":         lm_px,
            "lm_norm":    smooth_norm,
            "handedness": label,
            "wrist":      (int(lm_px[self.WRIST, 0]), int(lm_px[self.WRIST, 1])),
            "bbox":       bbox,
            "index":      i,
        }

    def _cleanup(self, current_ids):
        for lost in self._active_ids - current_ids:
            self._smoother.remove(lost)
        self._active_ids = current_ids