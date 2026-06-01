"""Real-time hand detection demo.

Usage:
    python src/demo.py
    python src/demo.py --camera 1
    python src/demo.py --image path/to/photo.jpg

Controls (webcam mode):
    Q — quit
    S — save snapshot to results/snapshot.png
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import HandDetector, FINGER_NAMES, _lm, FINGER_MCPS, FINGER_TIPS

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# UI colours (BGR)
COLOR_GREEN  = (0,   220, 100)
COLOR_RED    = (0,   60,  220)
COLOR_WHITE  = (255, 255, 255)
COLOR_GRAY   = (120, 120, 120)
COLOR_YELLOW = (0,   220, 220)
COLOR_BG     = (30,  30,  30)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_finger_panel(frame: np.ndarray, hand: dict, panel_x: int, panel_y: int) -> None:
    """Draw a panel showing each finger's state (extended / bent)."""
    for i, (name, ext) in enumerate(zip(FINGER_NAMES, hand["extended"])):
        y    = panel_y + i * 26
        color = COLOR_GREEN if ext else COLOR_RED
        state = "extended" if ext else "bent"

        cv2.circle(frame, (panel_x + 8, y + 8), 7, color, -1)
        cv2.putText(frame, f"{name}: {state}",
                    (panel_x + 22, y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_WHITE, 1)


def draw_finger_count(frame: np.ndarray, count: int, x: int, y: int) -> None:
    """Draw a large finger count number."""
    cv2.putText(frame, str(count), (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 2.8, COLOR_YELLOW, 4)


def draw_pointing_arrow(frame: np.ndarray, hand: dict, h: int, w: int) -> None:
    """Draw an arrow from the index knuckle toward the fingertip direction."""
    lm = hand["landmarks"]

    mcp_x, mcp_y, _ = _lm(lm, FINGER_MCPS[1])
    tip_x, tip_y, _ = _lm(lm, FINGER_TIPS[1])

    # Convert normalised coords to pixel coords
    px1 = int(mcp_x * w), int(mcp_y * h)
    px2 = int(tip_x * w), int(tip_y * h)

    # Extend the arrow beyond the fingertip
    dx   = px2[0] - px1[0]
    dy   = px2[1] - px1[1]
    length = math.hypot(dx, dy)
    if length > 0:
        scale = (length + 40) / length
        end   = (int(px1[0] + dx * scale), int(px1[1] + dy * scale))
        cv2.arrowedLine(frame, px1, end, COLOR_YELLOW, 2, tipLength=0.25)


def draw_direction_label(frame: np.ndarray, hand: dict,
                         x: int, y: int) -> None:
    """Draw the compass direction and angle of the index finger."""
    angle     = hand["angle"]
    direction = hand["direction"]
    text      = f"Pointing: {direction}  ({angle:.0f}deg)"
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_YELLOW, 2)


def draw_handedness(frame: np.ndarray, hand: dict, x: int, y: int) -> None:
    label = hand["handedness"] + " hand"
    cv2.putText(frame, label, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_WHITE, 2)


# ---------------------------------------------------------------------------
# Main loops
# ---------------------------------------------------------------------------

def process_frame(frame: np.ndarray, detector: HandDetector) -> np.ndarray:
    h, w = frame.shape[:2]
    hands = detector.process(frame)

    for i, hand in enumerate(hands):
        # Draw skeleton
        detector.draw(frame, hand)

        # Panel position: left side for first hand, right for second
        panel_x = 10 if i == 0 else w - 175
        panel_y = 80

        # Handedness label
        draw_handedness(frame, hand, panel_x, panel_y - 20)

        # Finger state panel
        draw_finger_panel(frame, hand, panel_x, panel_y)

        # Finger count
        draw_finger_count(frame, hand["finger_count"], panel_x, panel_y + 160)

        # Pointing arrow + direction (only for index finger)
        if hand["extended"][1]:   # index is extended
            draw_pointing_arrow(frame, hand, h, w)
            draw_direction_label(frame, hand, panel_x, panel_y + 205)

    # Instructions overlay
    cv2.putText(frame, "Q=quit  S=save", (w - 160, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_GRAY, 1)

    return frame


def run_webcam(camera_idx: int = 0) -> None:
    detector = HandDetector()
    cap      = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Could not open camera {camera_idx}")
        return

    print("Running — press Q to quit, S to save snapshot")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = process_frame(frame, detector)
        cv2.imshow("Hand Detection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            path = RESULTS_DIR / "snapshot.png"
            cv2.imwrite(str(path), frame)
            print(f"Snapshot saved: {path}")

    cap.release()
    cv2.destroyAllWindows()


def run_image(image_path: Path) -> None:
    detector = HandDetector(max_hands=4)
    frame    = cv2.imread(str(image_path))
    if frame is None:
        print(f"Could not read: {image_path}")
        return

    frame = process_frame(frame, detector)
    out   = RESULTS_DIR / f"result_{image_path.stem}.png"
    cv2.imwrite(str(out), frame)
    print(f"Saved: {out}")
    cv2.imshow("Hand Detection", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int,  default=0)
    parser.add_argument("--image",  type=Path, default=None)
    args = parser.parse_args()

    if args.image:
        run_image(args.image)
    else:
        run_webcam(args.camera)
