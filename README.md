# Hand Detection

Real-time hand tracking with finger state detection and pointing direction, running live from a webcam.

Detects up to 2 hands simultaneously, labels each of the 21 joints, identifies which fingers are extended or bent, counts how many fingers are up, and draws a directional arrow showing where the index finger is pointing.

---

## Try it with your webcam

```bash
git clone https://github.com/marina15rodriguez/hand-detection
cd hand-detection
pip install -r requirements.txt
python src/demo.py
```

The MediaPipe model is included — no downloads needed. Press **Q** to quit, **S** to save a snapshot.

If your webcam is not index 0:
```bash
python src/demo.py --camera 1
```

Run on a static image:
```bash
python src/demo.py --image path/to/photo.jpg
```

---

## What you see

- **21-point skeleton** drawn on each detected hand
- **Finger panel** — each finger labelled extended or bent in real time
- **Finger counter** — large number showing how many fingers are up
- **Pointing arrow** — yellow arrow extending beyond the index fingertip
- **Compass direction** — Up / Down-Left / Right / etc. + exact angle in degrees
- Works with **2 hands simultaneously**

---

## How it works

Two-stage pipeline:

**Stage 1 — Hand detection**
MediaPipe's hand landmarker model detects the hand bounding box in the frame.

**Stage 2 — Landmark prediction**
A second model predicts the exact 3D position of all 21 joints. Each landmark has `x`, `y` (normalised to image size) and `z` (relative depth).

```
Webcam frame
      ↓
MediaPipe HandLandmarker → 21 landmarks per hand (x, y, z)
      ↓
Finger state: compare tip y vs PIP y — if tip is higher, finger is extended
      ↓
Pointing direction: vector from index MCP (knuckle) to tip → atan2 → compass label
      ↓
Draw skeleton + panel + arrow on frame
```

**Why MediaPipe instead of training from scratch?**
Training a hand landmark detector requires hundreds of thousands of annotated 3D hand images — Google spent years building this. MediaPipe is already production-grade and runs in real time on CPU. The value here is building the finger logic and visualization on top of a robust foundation, and knowing when to use the right tool.

---

## The 21 landmarks

```
       8   12  16  20       ← fingertips
       7   11  15  19
       6   10  14  18
  4    5    9  13  17
  3
  2    0 = wrist
  1
```

Each finger has 4 joints (MCP → PIP → DIP → tip). Finger extension is detected by comparing the y-coordinate of the tip to the PIP joint — if the tip is higher in the image, the finger is extended. The thumb uses x-coordinates instead since it extends sideways.

---

## Project structure

```
hand-detection/
├── src/
│   ├── detector.py     — HandDetector class, landmark math, drawing
│   └── demo.py         — webcam and image demo with full UI overlay
├── hand_landmarker.task  — MediaPipe model (7.5 MB, included)
└── requirements.txt
```

---

## Requirements

- Python 3.9+
- mediapipe
- opencv-python
- numpy < 2
