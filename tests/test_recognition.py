import json
import math
import tempfile
import unittest
from pathlib import Path

from wow_pose_controller.gestures import TEMPLATE_SAMPLE_COUNT, build_template
from wow_pose_controller.recognition import (
    GestureMatch,
    MotionMatcher,
    MotionTriggerGate,
    RecordedGesture,
    load_gestures,
    save_gestures,
)


def make_motion(sample_count: int) -> list[tuple[float, ...]]:
    frames = []
    for index in range(sample_count):
        progress = index / (sample_count - 1)
        frames.append((progress,))
    return frames


class MotionMatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        template = build_template(make_motion(TEMPLATE_SAMPLE_COUNT))
        self.gesture = RecordedGesture("Left-arm curl", "1", "left", template)

    def test_recognizes_recorded_motion_at_a_different_speed(self) -> None:
        matcher = MotionMatcher([self.gesture])
        matches = [
            matcher.match({"left": frame, "right": None})
            for frame in make_motion(TEMPLATE_SAMPLE_COUNT + 6)
        ]

        self.assertTrue(any(match and match.name == "Left-arm curl" for match in matches))

    def test_does_not_match_an_unrelated_static_pose(self) -> None:
        matcher = MotionMatcher([self.gesture])
        unrelated = (0.5,)
        matches = [matcher.match({"left": unrelated, "right": None}) for _ in range(40)]

        self.assertTrue(all(match is None for match in matches))

    def test_only_matches_motion_from_the_recorded_arm_side(self) -> None:
        matcher = MotionMatcher([self.gesture])
        matches = [
            matcher.match({"left": None, "right": frame})
            for frame in make_motion(TEMPLATE_SAMPLE_COUNT + 6)
        ]

        self.assertTrue(all(match is None for match in matches))

    def test_saves_and_loads_recorded_template(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.json"
            save_gestures(path, [self.gesture])
            loaded = load_gestures(path)

        self.assertEqual(loaded, [self.gesture])

    def test_missing_store_starts_empty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(load_gestures(Path(directory) / "missing.json"), [])

    def test_migrates_old_full_body_templates_to_left_elbow_angles(self) -> None:
        legacy_frames = []
        for progress in (index / (TEMPLATE_SAMPLE_COUNT - 1) for index in range(TEMPLATE_SAMPLE_COUNT)):
            angle = math.pi * (0.95 - 0.5 * progress)
            frame = [0.0] * 16
            frame[0:2] = [0.0, 0.0]
            frame[4:6] = [0.0, 1.0]
            frame[8:10] = [math.sin(angle), 1.0 - math.cos(angle)]
            legacy_frames.append(frame)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "gestures": [
                            {
                                "name": "Left curl",
                                "key": "1",
                                "template": legacy_frames,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_gestures(path)

        self.assertEqual(loaded[0].side, "left")
        self.assertEqual(len(loaded[0].template[0]), 1)


class MotionTriggerGateTests(unittest.TestCase):
    def test_triggers_brief_match_and_waits_for_neutral_before_rearming(self) -> None:
        gate = MotionTriggerGate(release_seconds=0.25, cooldown_seconds=0.0)
        match = GestureMatch("curl", "left", 0.1)

        self.assertIsNone(gate.update(match, 0.0))
        self.assertEqual(gate.update(match, 0.08), "curl")
        self.assertIsNone(gate.update(match, 0.16))
        self.assertIsNone(gate.update(None, 0.24))
        self.assertIsNone(gate.update(None, 0.5))
        self.assertIsNone(gate.update(match, 0.6))
        self.assertEqual(gate.update(match, 0.68), "curl")


if __name__ == "__main__":
    unittest.main()
