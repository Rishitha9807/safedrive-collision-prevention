# SafeDrive (Quick Start)

## 1) Install
```bash
python -m venv .venv && source .venv/bin/activate    # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

## 2) Run with USB webcams
```bash
python scripts/jetson_stereo_truck_demo.py --left-id 0 --right-id 1 --width 640 --height 480 --fps 15   --baseline-m 0.06 --focal-px 700 --radius-m 3.0
```

## 3) Run on Jetson Nano + CSI cameras
```bash
python scripts/jetson_stereo_truck_demo.py --csi --left-id 0 --right-id 1   --width 640 --height 480 --fps 15   --baseline-m 0.06 --focal-px 700 --radius-m 3.0
```

> Optional models: put a YOLO file at `models/yolov5n.onnx` (best), or MobileNet‑SSD files:
> `models/MobileNetSSD_deploy.prototxt` and `models/MobileNetSSD_deploy.caffemodel`.
