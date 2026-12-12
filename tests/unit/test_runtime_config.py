import unittest

from intrusion_detection.core.runtime_config import clamp_confidence, parse_alert


class RuntimeConfigTest(unittest.TestCase):
    def test_parse_alert(self):
        self.assertEqual(parse_alert("2", "2", "0.3"), (2, 2, 0.3))
        with self.assertRaises(ValueError):
            parse_alert("3", "2", "0.3")
        with self.assertRaises(ValueError):
            parse_alert("0", "2", "0.3")
        with self.assertRaises(ValueError):
            parse_alert("1", "1", "-0.1")

    def test_clamp_confidence(self):
        self.assertEqual(clamp_confidence(0.5), 0.5)
        self.assertEqual(clamp_confidence(0.05), 0.05)
        self.assertEqual(clamp_confidence(-0.2), 0.0)
        self.assertEqual(clamp_confidence(1.2), 1.0)


if __name__ == "__main__":
    unittest.main()
