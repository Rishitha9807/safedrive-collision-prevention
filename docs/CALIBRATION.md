# Calibration (for accurate distance)

- Measure your camera **baseline**: distance between the two camera centers (e.g., 6 cm → 0.06 m).
- Find **focal_px** from camera calibration (OpenCV), or start with 700 and adjust (700 → 900 → 1100) until distances look right.
- Update values via CLI flags or config.

## Capture chessboard pairs
```bash
python scripts/capture_stereo.py --left-id 0 --right-id 1 --outdir data/captures
```
