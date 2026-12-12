"""
Kiem tra moi truong Python + GPU cho project YOLO / TensorRT.
Chay:  python check_env.py
"""
import importlib
import platform
import shutil
import subprocess
import sys
import time

OK, FAIL, SKIP = "[ OK ]", "[FAIL]", "[SKIP]"
results = []


def report(status, name, detail=""):
    results.append(status)
    print(f"{status} {name:<28} {detail}")


def section(title):
    print(f"\n=== {title} ===")


def try_import(name):
    try:
        return importlib.import_module(name)
    except Exception as e:  # ImportError hoac loi DLL
        return e


# ---------------------------------------------------------------- He thong
section("He thong")
report(OK, "Python", f"{sys.version.split()[0]} ({platform.architecture()[0]})")
report(OK, "OS", platform.platform())

if shutil.which("nvidia-smi"):
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        ).stdout.strip()
        report(OK, "nvidia-smi", out)
    except Exception as e:
        report(FAIL, "nvidia-smi", str(e))
else:
    report(FAIL, "nvidia-smi", "khong tim thay -> kiem tra driver NVIDIA")

if shutil.which("nvcc"):
    out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
    line = next((l for l in out.splitlines() if "release" in l), out.strip())
    report(OK, "nvcc (CUDA Toolkit)", line.strip())
else:
    report(SKIP, "nvcc (CUDA Toolkit)", "khong co trong PATH (torch khong can)")

# ---------------------------------------------------------------- PyTorch
section("PyTorch")
torch = try_import("torch")
cuda_ok = False
if isinstance(torch, Exception):
    report(FAIL, "import torch", repr(torch))
else:
    report(OK, "torch", torch.__version__)
    report(OK, "CUDA trong torch", str(torch.version.cuda))
    cuda_ok = torch.cuda.is_available()
    report(OK if cuda_ok else FAIL, "torch.cuda.is_available()", str(cuda_ok))

    if cuda_ok:
        idx = torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(idx)
        report(OK, "GPU", f"{torch.cuda.get_device_name(idx)} (sm_{cap[0]}{cap[1]})")
        report(OK if torch.backends.cudnn.is_available() else FAIL,
               "cuDNN (kem torch)", str(torch.backends.cudnn.version()))

        # Phep nhan ma tran + do toc do
        try:
            n = 4096
            a = torch.randn(n, n, device="cuda", dtype=torch.float16)
            b = torch.randn(n, n, device="cuda", dtype=torch.float16)
            torch.matmul(a, b)
            torch.cuda.synchronize()
            t0, reps = time.perf_counter(), 20
            for _ in range(reps):
                torch.matmul(a, b)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / reps
            tflops = 2 * n**3 / dt / 1e12
            report(OK, "matmul FP16 4096x4096", f"{dt*1e3:.2f} ms  (~{tflops:.1f} TFLOPS)")
        except Exception as e:
            report(FAIL, "matmul FP16", repr(e))

        # Conv2d de kiem tra cuDNN thuc su chay
        try:
            conv = torch.nn.Conv2d(3, 16, 3, padding=1).cuda().half()
            x = torch.randn(1, 3, 640, 640, device="cuda", dtype=torch.float16)
            y = conv(x)
            torch.cuda.synchronize()
            report(OK, "Conv2d (cuDNN)", f"output {tuple(y.shape)}")
        except Exception as e:
            report(FAIL, "Conv2d (cuDNN)", repr(e))

# ---------------------------------------------------------------- torchvision
section("torchvision / torchaudio")
tv = try_import("torchvision")
if isinstance(tv, Exception):
    report(FAIL, "import torchvision", repr(tv))
else:
    report(OK, "torchvision", tv.__version__)
    if cuda_ok:
        try:
            from torchvision.ops import nms
            boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]],
                                 dtype=torch.float32, device="cuda")
            scores = torch.tensor([0.9, 0.8, 0.7], device="cuda")
            keep = nms(boxes, scores, 0.5).tolist()
            report(OK if keep == [0, 2] else FAIL, "torchvision NMS tren GPU", f"keep={keep}")
        except Exception as e:
            report(FAIL, "torchvision NMS tren GPU", repr(e) + " -> co the lech ban voi torch")

ta = try_import("torchaudio")
if isinstance(ta, Exception):
    report(FAIL, "import torchaudio", repr(ta))
else:
    report(OK, "torchaudio", ta.__version__)
    if cuda_ok:
        try:
            import torchaudio.functional as F
            wav = torch.randn(1, 16000, device="cuda")
            out = F.resample(wav, 16000, 8000)
            report(OK, "torchaudio resample GPU", f"{tuple(wav.shape)} -> {tuple(out.shape)}")
        except Exception as e:
            report(FAIL, "torchaudio resample GPU", repr(e))

# ---------------------------------------------------------------- Tuy chon
section("Thu vien tuy chon (khong co thi bo qua)")
for mod, label in [("cv2", "OpenCV"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"),
                   ("tensorrt", "TensorRT (pip)"), ("ultralytics", "Ultralytics")]:
    m = try_import(mod)
    if isinstance(m, ModuleNotFoundError):
        report(SKIP, label, "chua cai")
    elif isinstance(m, Exception):
        report(FAIL, label, repr(m))
    else:
        detail = getattr(m, "__version__", "?")
        if mod == "onnxruntime":
            detail += f"  providers={m.get_available_providers()}"
        if mod == "cv2":
            try:
                detail += f"  cuda_devices={m.cuda.getCudaEnabledDeviceCount()}"
            except Exception:
                pass
        report(OK, label, detail)

# ---------------------------------------------------------------- Tong ket
n_fail = results.count(FAIL)
print("\n" + ("TAT CA DEU OK" if n_fail == 0 else f"CO {n_fail} MUC LOI - xem dong [FAIL] o tren"))
sys.exit(1 if n_fail else 0)
