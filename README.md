# Hand-Boundary Warning POC

Prototype: tracks a user hand via classical CV (no MediaPipe/OpenPose) and warns when approaching a virtual boundary.

Features
- Real-time camera feed (OpenCV)
- Skin-color segmentation + largest contour
- Convex hull fingertip estimate
- Virtual boundary (box) with distance-based states: SAFE / WARNING / DANGER
- Visual overlay with "DANGER DANGER" alert
- CPU-only, targets ≥ 8 FPS

Setup
1. Install Python 3.10+.
2. Create a venv (recommended).
3. Install deps:
```
pip install -r requirements.txt
```

Run
```
python src/hand_tracker.py
```

Controls
- Press `q` to quit.

How it works (brief)
- Convert frame to HSV; threshold for skin-like colors.
- Morphological clean-up; find largest contour as hand.
- Compute convex hull; pick the hull point farthest from the hand centroid as the fingertip proxy.
- Define a virtual boundary box; compute shortest distance from fingertip (or contour) to the box.
- Classify into SAFE/WARNING/DANGER based on distance thresholds; render overlays.

Tuning
- Adjust `SKIN_HSV_RANGE`, `MORPH_KERNEL`, and thresholds near the top of the script for your lighting and skin tone. For gloves or non-skin, change to a colored glove and tune to that color.

Notes
- Works best with a solid background and good lighting.
- If segmentation fails, try wearing a brightly colored glove and retune HSV.

## Author
- Project created by **Vijayshree**.
- Built as a proof-of-concept using classical computer vision (OpenCV + NumPy). Assistance tools were used, but authorship and ownership belong to Vijayshree.
