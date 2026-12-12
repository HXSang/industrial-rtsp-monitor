"""Export models/yolo11s.pt -> models/exports/yolo11s.engine (Ultralytics, batch 8 FP16)."""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "yolo11s.pt"
OUT_DIR = ROOT / "models" / "exports"
ENGINE = OUT_DIR / "yolo11s.engine"


def main():
    if not WEIGHTS.is_file():
        raise SystemExit(f"Missing {WEIGHTS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    path = model.export(
        format="engine",
        dynamic=False,
        simplify=True,
        device="cuda",
        half=True,
        imgsz=640,
        workspace=4,
        batch=8
    )
    path = Path(path)
    if path.resolve() != ENGINE.resolve():
        ENGINE.write_bytes(path.read_bytes())
    print(f"ENGINE -> {ENGINE} ({ENGINE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
