# VAITE.26.001 — 8-camera industrial intrusion monitor

Qt desktop app for **live Hikvision RTSP** (8 panes) + **YOLO11s TensorRT** person detection, ROI occupancy, and a PLC stub. Built for a **laptop RTX 3050** (4 GB), Python 3.11, Windows, CUDA 13.2.

Interview / reuse: this is a production-shaped vision pipeline (latest-frame grab, static TRT batch-8, seq-lock overlay), not a notebook demo.

## What it does

- 8 camera panes (2×2 color + thermal layout). UI in Vietnamese.
- Each unique RTSP URL shares one `FrameGrabber` (Hikvision 453 if eight SETUP on the same channel).
- Grabber keeps **only the latest frame** (overwrite, OpenCV FFmpeg TCP, `buffer=1`). Live RTSP is **CPU decode** — NVDEC on live RTSP hung/segfaulted on this hardware; NVDEC is used for **MP4 experiment** only.
- Shared detector thread: submit metadata, take `stream.latest()` at batch time, TensorRT **batch 8 / 640 / FP16**.
- Display **seq-lock**: boxes are drawn on the same `sequence` / preview the engine inferred — not pasted onto a newer live frame.
- Occupancy: `person_frames` / `empty_frames` debounce. Empty does not clear “in” until consecutive empty frames.
- START loads TensorRT + cameras; opening the window does not import `torch` / TensorRT.

## Layout

```
run_monitor_qt.py          entry
src/intrusion_detection/
  camera/get_image.py      live RTSP / file latest-frame
  vision/inference.py      SharedDetector batch
  vision/tensorrt_yolo.py  TRT wrapper
  gpu_pipeline/            NVDEC file grabber, NMS, engine, overlay
  ui/monitor_qt.py         Qt monitor
  ui/camera_editor_qt.py   ROI editor
  zones/roi.py             occupancy
  core/runtime_config.py   persisted UI settings
configs/cameras/           RTSP map (local file gitignored)
configs/models/            registry + runtime JSON
scripts/export_yolo11s_engine_b8.py
tests/unit/
```

## Run

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
```

TensorRT 10.16 is not on PyPI — install NVIDIA’s wheel, then export the engine:

```bat
python scripts/export_yolo11s_engine_b8.py
copy configs\cameras\monitor.json.example configs\cameras\monitor.json
copy configs\models\registry.json.example configs\models\registry.json
python run_monitor_qt.py
```

Put the real RTSP password only in `monitor.json` or `CAMERA_PASSWORD` (never commit).

## Hardware notes (RTX 3050)

| Stage        | Typical        | Notes |
|-------------|----------------|--------|
| FFmpeg read | ~40 ms / cam   | Parallel threads, CPU |
| TRT execute | ~20 ms batch-8 | GPU compute |
| NMS         | ~7–11 ms       | |
| Display     | blit rate      | Not equal to detect FPS |

Detect FPS is throttled per camera (`detect_fps`). On-screen FPS is Qt blit count.

## GitHub

`.gitignore` keeps off GitHub: `.venv`, `__pycache__`, logs, videos, `.pt`/`.engine`, live `monitor.json` (passwords), local `registry.json`. Package `__init__.py` files **are** committed.

```bat
git init
git add .
git status
git commit -m "Initial VAITE 8-camera Qt TensorRT monitor"
```
