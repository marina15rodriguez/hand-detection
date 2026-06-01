"""Hand landmark detector using MediaPipe Tasks API.

Detects up to 2 hands per frame and computes:
  - 21 landmarks per hand (x, y, z)
  - Which fingers are extended
  - How many fingers are up
  - Pointing direction of the index finger (angle + compass label)
"""

import math
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ── Model download ─────────────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).resolve().parent.parent / "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

def _ensure_model():
    if not MODEL_PATH.exists():
        print(f"Downloading hand landmark model to {MODEL_PATH}...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")

# ── Landmark indices ───────────────────────────────────────────────────────────

WRIST       = 0
FINGER_TIPS = [4,  8,  12, 16, 20]
FINGER_PIPS = [3,  6,  10, 14, 18]
FINGER_MCPS = [2,  5,   9, 13, 17]
FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Pinky"]

# Connections to draw the hand skeleton
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (5,9),(9,10),(10,11),(11,12),     # middle
    (9,13),(13,14),(14,15),(15,16),   # ring
    (13,17),(17,18),(18,19),(19,20),  # pinky
    (0,17),                           # palm base
]

# Compass directions for pointing angle
COMPASS = [
    (337.5, 360,   "Right"),
    (0,     22.5,  "Right"),
    (22.5,  67.5,  "Up-Right"),
    (67.5,  112.5, "Up"),
    (112.5, 157.5, "Up-Left"),
    (157.5, 202.5, "Left"),
    (202.5, 247.5, "Down-Left"),
    (247.5, 292.5, "Down"),
    (292.5, 337.5, "Down-Right"),
]


# ── Helper functions ───────────────────────────────────────────────────────────

def _lm(landmarks, idx):
    """Return (x, y, z) for landmark idx."""
    lm = landmarks[idx]
    return lm.x, lm.y, lm.z


def is_finger_extended(landmarks, finger_idx: int) -> bool:
    tip_x, tip_y, _ = _lm(landmarks, FINGER_TIPS[finger_idx])
    pip_x, pip_y, _ = _lm(landmarks, FINGER_PIPS[finger_idx])

    if finger_idx == 0:
        # Thumb extends sideways
        wrist_x, _, _ = _lm(landmarks, WRIST)
        if wrist_x < 0.5:
            return tip_x > pip_x
        else:
            return tip_x < pip_x

    return tip_y < pip_y


def count_fingers(landmarks) -> int:
    return sum(is_finger_extended(landmarks, i) for i in range(5))


def pointing_direction(landmarks) -> tuple[float, str]:
    mcp_x, mcp_y, _ = _lm(landmarks, FINGER_MCPS[1])
    tip_x, tip_y, _ = _lm(landmarks, FINGER_TIPS[1])

    dx =  (tip_x - mcp_x)
    dy = -(tip_y - mcp_y)

    angle_deg = math.degrees(math.atan2(dy, dx)) % 360

    label = "Unknown"
    for lo, hi, name in COMPASS:
        if lo <= angle_deg < hi:
            label = name
            break

    return angle_deg, label


# ── Drawing ────────────────────────────────────────────────────────────────────

def draw_landmarks(frame: np.ndarray, landmarks, h: int, w: int) -> None:
    """Draw the 21 landmarks and skeleton connections on the frame."""
    # Convert normalised coords to pixel coords
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw connections
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 220, 100), 2)

    # Draw landmark dots
    for i, pt in enumerate(pts):
        radius = 5 if i in FINGER_TIPS else 3
        cv2.circle(frame, pt, radius, (255, 255, 255), -1)
        cv2.circle(frame, pt, radius, (0, 150, 60), 1)


# ── Main detector class ────────────────────────────────────────────────────────

class HandDetector:
    def __init__(self, max_hands: int = 2, min_detection_confidence: float = 0.7):
        _ensure_model()

        options = vision.HandLandmarkerOptions(
            base_options           = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode           = vision.RunningMode.VIDEO,
            num_hands              = max_hands,
            min_hand_detection_confidence = min_detection_confidence,
            min_hand_presence_confidence  = 0.6,
            min_tracking_confidence       = 0.6,
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self._ts = 0   # timestamp counter (ms)

    def process(self, frame_bgr: np.ndarray) -> list[dict]:
        """Process a BGR frame and return a list of hand results."""
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        self._ts += 33   # ~30 fps
        result = self.landmarker.detect_for_video(mp_image, self._ts)

        hands_out = []
        if not result.hand_landmarks:
            return hands_out

        for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            extended     = [is_finger_extended(landmarks, i) for i in range(5)]
            finger_count = sum(extended)
            angle, direction = pointing_direction(landmarks)

            hands_out.append({
                "landmarks":    landmarks,
                "extended":     extended,
                "finger_count": finger_count,
                "angle":        angle,
                "direction":    direction,
                "handedness":   handedness[0].display_name,
            })

        return hands_out

    def draw(self, frame: np.ndarray, hand: dict) -> None:
        h, w = frame.shape[:2]
        draw_landmarks(frame, hand["landmarks"], h, w)
