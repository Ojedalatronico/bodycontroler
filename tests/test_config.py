import json
import tempfile
import unittest
from pathlib import Path

from wow_pose_controller.config import load_config


class ConfigTests(unittest.TestCase):
    def load_data(self, data: object):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_config(path)

    def test_loads_default_values_and_overrides(self) -> None:
        config = self.load_data(
            {
                "camera_index": 1,
                "key_mappings": {"left_hand_up": "a"},
            }
        )

        self.assertEqual(config.camera_index, 1)
        self.assertEqual(config.key_mappings, {"left_hand_up": "a"})
        self.assertEqual(config.stable_seconds, 0.35)

    def test_rejects_reserved_control_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.load_data({"key_mappings": {"left_hand_up": "F8"}})

    def test_rejects_unknown_gesture(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown gesture"):
            self.load_data({"key_mappings": {"jump": "1"}})

    def test_rejects_invalid_timing(self) -> None:
        with self.assertRaisesRegex(ValueError, "stable_seconds"):
            self.load_data({"stable_seconds": 0})


if __name__ == "__main__":
    unittest.main()
