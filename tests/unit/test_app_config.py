import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from intrusion_detection.core import app_config
from intrusion_detection.alerts.plc import load_plc_config


class AppConfigTest(unittest.TestCase):
    def test_shipped_settings(self):
        self.assertEqual(app_config.load_monitoring()["freshness_timeout_s"], 1.0)
        self.assertEqual(app_config.load_display()["preview_max_width"], 960)

    def test_invalid_display_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "display.json"
            for value in (0, -1, True, "16", 1.5):
                data = dict(refresh_interval_ms=value, preview_max_width=960,
                            preview_max_height=960, log_max_lines=20)
                path.write_text(json.dumps(data), encoding="utf-8")
                with patch.object(app_config, "CONFIG_DIR", Path(folder)):
                    with self.assertRaises(ValueError):
                        app_config.load_display()

    def test_missing_monitoring_field(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "monitoring.json").write_text("{}", encoding="utf-8")
            with patch.object(app_config, "CONFIG_DIR", Path(folder)):
                with self.assertRaises(ValueError):
                    app_config.load_monitoring()

    def test_plc_template_and_legacy_override(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plc.json"
            defaults = load_plc_config(path)
            self.assertFalse(defaults["enabled"])
            self.assertNotIn("freshness_timeout_s", defaults)
            path.write_text(json.dumps({"freshness_timeout_s": 2.5, "port": 5001}),
                            encoding="utf-8")
            config = load_plc_config(path)
            self.assertEqual(config["freshness_timeout_s"], 2.5)
            self.assertEqual(config["port"], 5001)
