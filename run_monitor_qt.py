"""Monitor Qt — cung AI voi monitor_app, khac UI. Khong sua file Tk."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from intrusion_detection.ui.monitor_qt import main

if __name__ == "__main__":
    raise SystemExit(main())
