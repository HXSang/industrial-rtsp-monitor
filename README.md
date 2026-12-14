# VAITE.26.001 — 8-camera industrial intrusion monitor

Windows Qt application for up to **8 camera panes**, YOLO11s TensorRT person detection, ROI occupancy/debounce, and **Mitsubishi SLMP PLC** integration. The UI is in Vietnamese.

The production priority is **detection → ROI/debounce → PLC**, with display handled separately. This is not a safety-certified controller; a successful SLMP acknowledgement does not prove the physical machine has stopped.

## Production pipeline

```text
RTSP TCP / local video
  → OpenCV/FFmpeg FrameGrabber (CPU image path, latest-frame slot)
  → backend scheduler (new sequences, per-camera detect_fps)
  → CPU frame snapshot
  → GPU upload, RGB conversion, resize/letterbox, normalization
  → TensorRT static batch 8
  → confidence filter → GPU NMS → final boxes to CPU
  → NumPy coordinate remap/clipping
  → ROI / ignored zones / occupancy debounce
  → PLC word update and independent SLMP worker

Inferred frame + matching result → CPU preview / overlay → Qt display
```

- Each unique RTSP URL shares one grabber; old published frames are overwritten rather than queued for inference. This does not eliminate buffering inside the camera, network or decoder.
- Scheduling runs independently of the Qt refresh timer. It selects available new sequences without waiting for every camera; `detect_fps` is a per-camera limit, not guaranteed throughput.
- The TensorRT engine has a static batch of 8 at 640×640. A batch with fewer real images still executes the static engine. The engine was exported with FP16 enabled; actual input tensor dtype is determined by the engine and is not necessarily FP16.
- Display uses the exact frame associated with the inference result, not boxes pasted onto a newer frame. On-screen FPS measures UI updates, not inference throughput.
- Occupancy uses `person_frames` / `empty_frames`. Missing, stale or failed inference is not treated as an empty scene; configured zones request STOP unless explicitly bypassed.
- Opening the window does not start camera capture or load TensorRT; START opens the configured sources and loads the model.

### Postprocessing optimizations

- Filter confidence **before** XYWH→XYXY conversion, avoiding coordinate work for discarded predictions.
- For a single image, compute confidence indices once and reuse them for boxes and scores, rather than invoking CUDA boolean-mask selection twice.
- Keep NMS on GPU, transfer the final packed boxes to CPU once, then remap/clip with NumPy. Metadata is no longer uploaded to GPU just for small coordinate operations.
- No pre-NMS top-k or added maximum-detection cap.

Production source has **no explicit PyNvVideoCodec/NVDEC pipeline**, including local-video mode. The previous NVDEC experiment is kept locally under `experiments/`, which is excluded from GitHub. It is not required to run this repository; there is no NVDEC launch button or GStreamer integration in the production UI. Existing OpenCV hardware-acceleration requests are backend-dependent and do not constitute the removed explicit NVDEC path.

## Repository layout

```text
run_monitor_qt.py                     Qt entrypoint
src/intrusion_detection/
  camera/get_image.py                RTSP / local-video latest-frame grabber
  vision/inference.py                Shared detector, scheduling and health checks
  vision/tensorrt_yolo.py             TensorRT input packing and inference
  vision/model_loader.py              Model backend selection
  gpu_pipeline/nms_batch.py           Confidence filtering, NMS and box remapping
  gpu_pipeline/display.py             Display helpers
  alerts/plc.py                      PLC update worker
  ui/monitor_qt.py                    Qt monitor
  ui/camera_editor_qt.py              ROI editor
  zones/roi.py                       ROI / occupancy logic
  core/runtime_config.py             Persisted runtime settings
configs/                             JSON templates and application settings
scripts/export_yolo11s_engine_b8.py   Engine export
scripts/reaction_report.py           Offline reaction-log report
tests/unit/                          Unit tests
```

## Setup and run

The development environment uses Windows, Python 3.11, an RTX 3050 (4 GB), CUDA 13.2 and TensorRT 10.16. Engine compatibility depends on the GPU and TensorRT environment; export locally when necessary.

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
```

Install the TensorRT wheel matching the environment, then prepare the model and local configuration:

```bat
python scripts/export_yolo11s_engine_b8.py
copy configs\cameras\monitor.json.example configs\cameras\monitor.json
copy configs\models\registry.json.example configs\models\registry.json
python run_monitor_qt.py
```

Edit the local camera configuration before pressing START. Keep real RTSP credentials only in the ignored local configuration or supported environment settings, never in tracked files.

PLC defaults to disabled when no local override enables it. Configure `configs/plc.json` from its example only for an authorized installation. **START can send PLC requests when PLC is enabled.** Do not test against operating machinery without an approved test procedure.

## Configuration

See [configs/README.md](configs/README.md) for field definitions and measurement boundaries.

| File | Purpose |
| --- | --- |
| `configs/cameras/monitor.json` | Private source URLs and pane mapping; ignored |
| `configs/models/registry.json` | Local model registry; ignored |
| `configs/models/runtime.json` | ROI, ignored zones, confidence, debounce and per-camera detect FPS |
| `configs/plc.json` | Private SLMP connection override; ignored |
| `configs/plc.json.example` | PLC template, disabled by default |
| `configs/monitoring.json` | Freshness timeout and backend health-check interval |
| `configs/display.json` | Qt refresh interval, preview size and log limits |

Runtime settings may be saved by the UI; do not manually edit them while the app is running. Bypass is an explicit override, not normal monitored operation. The PLC must independently handle PC failure, power loss and communication failure.

## Latency diagnostics

Terminal summaries report **P50 / P95 / max** over up to 256 samples per metric. They include CPU snapshot copy, input packing, TensorRT CUDA events, host GPU wait, detailed postprocessing, ROI decisions, PLC transactions and UI preparation.

- `predict_ms` includes input packing, TensorRT execution/wait and postprocessing. It excludes the earlier frame snapshot and later ROI/PLC/UI work.
- **TRT execution and CPU waiting overlap.** Do not add them as independent sequential costs.
- Postprocessing wall times include kernel launch, implicit GPU waits and CPU scheduling; they are not pure GPU kernel durations.
- Do not sum independent P50/P95 values to infer total latency for one frame.
- Frame timestamps start after decode/publish, not at sensor exposure. They do not measure full camera-to-machine-stop latency.
- UI and PLC metrics have different endpoints; an SLMP ACK is not physical-stop confirmation.

An optional one-batch CUDA profiler can be enabled before launch:

```bat
set VAITE_CUDA_TRACE=1
python run_monitor_qt.py
```

It profiles the 61st predict call and exports a trace to a temporary file when the detector closes. Profiling adds overhead; leave the variable unset for normal latency measurements.

Reaction samples, when available, are written to `logs/reaction.jsonl` and can be inspected with:

```bat
python scripts/reaction_report.py logs/reaction.jsonl
```

The current reaction instrumentation has known sample-retention limitations; recorded successful ACK samples are not a complete failure-rate or worst-case safety measurement.

## Tests

```bat
set PYTHONPATH=src
python -m unittest discover -s tests/unit -v
```

Latest validation of this production snapshot: **51/52 tests passed**. The existing failure is `test_model_registry.test_detect_kind_from_suffix`: `program/best.pth` is expected to resolve to `rfdetr`, but currently resolves to `unknown` without identifying metadata. The 6 postprocessing tests and 3 TensorRT tests pass. These results do not establish live eight-camera throughput; no real camera/PLC run was performed for the NVDEC separation.

## Files excluded from GitHub

`.gitignore` excludes local experiments (`experiments/`), virtual environments, Python caches, logs, videos, private camera/PLC configuration, local model registry and most model artifacts. The existing `models/exports/yolo11s.engine` is an explicit exception and remains tracked. Never commit camera passwords or machine-specific secrets.
