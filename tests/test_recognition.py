import tempfile
import unittest
from pathlib import Path

from wow_pose_controller.gestures import FEATURE_SIZE, TEMPLATE_SAMPLE_COUNT, build_template
from wow_pose_controller.recognition import (
    MotionMatcher,
    RecordedGesture,
    load_gestures,
    save_gestures,
)


def make_motion(sample_count: int) -> list[tuple[float, ...]]:
    frames = []
    for index in range(sample_count):
        progress = index / (sample_count - 1)
        frame = [0.0] * FEATURE_SIZE
        frame[0] = progress
        frame[1] = progress * progress
        frame[4] = progress * 0.5
        frames.append(tuple(frame))
    return frames


class MotionMatcherTests(unittest.TestCase):
    def setUp(self) -> None:
        template = build_template(make_motion(TEMPLATE_SAMPLE_COUNT))
        self.gesture = RecordedGesture("Left-arm curl", "1", template)

    def test_recognizes_recorded_motion_at_a_different_speed(self) -> None:
        matcher = MotionMatcher([self.gesture])
        matches = [
            matcher.match(frame, threshold=0.05)
            for frame in make_motion(TEMPLATE_SAMPLE_COUNT + 6)
        ]

        self.assertTrue(any(match and match.name == "Left-arm curl" for match in matches))

    def test_does_not_match_an_unrelated_static_pose(self) -> None:
        matcher = MotionMatcher([self.gesture])
        unrelated = (0.0,) * FEATURE_SIZE
        matches = [matcher.match(unrelated, threshold=0.05) for _ in range(40)]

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


if __name__ == "__main__":
    unittest.main()
