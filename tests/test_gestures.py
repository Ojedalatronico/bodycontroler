import unittest
from dataclasses import dataclass

from wow_pose_controller.gestures import (
    GestureStabilizer,
    build_template,
    classify_pose,
    extract_pose_features,
)


@dataclass
class TestLandmark:
    x: float = 0.5
    y: float = 0.7
    visibility: float = 1.0


class GestureClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.landmarks = [TestLandmark() for _ in range(17)]
        self.landmarks[11].y = 0.4
        self.landmarks[12].y = 0.4

    def test_classifies_left_right_and_both_hands(self) -> None:
        self.landmarks[15].y = 0.2
        self.assertEqual(classify_pose(self.landmarks, 0.65), "left_hand_up")

        self.landmarks[16].y = 0.2
        self.assertEqual(classify_pose(self.landmarks, 0.65), "both_hands_up")

        self.landmarks[15].y = 0.7
        self.assertEqual(classify_pose(self.landmarks, 0.65), "right_hand_up")

    def test_ignores_low_visibility_wrist(self) -> None:
        self.landmarks[15].y = 0.2
        self.landmarks[15].visibility = 0.4
        self.assertIsNone(classify_pose(self.landmarks, 0.65))

    def test_returns_neutral_for_incomplete_landmarks(self) -> None:
        self.assertIsNone(classify_pose(self.landmarks[:10], 0.65))


class PoseFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.landmarks = [TestLandmark() for _ in range(29)]
        for index, x, y in (
            (11, 0.4, 0.25),
            (12, 0.6, 0.25),
            (13, 0.35, 0.4),
            (14, 0.65, 0.4),
            (15, 0.3, 0.62),
            (16, 0.7, 0.62),
            (23, 0.42, 0.7),
            (24, 0.58, 0.7),
        ):
            self.landmarks[index] = TestLandmark(x, y)

    def test_features_are_normalized_to_torso_size_and_position(self) -> None:
        original = extract_pose_features(self.landmarks, 0.65)
        scaled = [
            TestLandmark(
                0.5 + (landmark.x - 0.5) * 0.8,
                0.5 + (landmark.y - 0.5) * 0.8,
                landmark.visibility,
            )
            for landmark in self.landmarks
        ]
        transformed = extract_pose_features(scaled, 0.65)

        assert original is not None
        assert transformed is not None
        for first, second in zip(original, transformed):
            self.assertAlmostEqual(first, second)

    def test_missing_body_landmark_rejects_sample(self) -> None:
        self.landmarks[15].visibility = 0.1
        self.assertIsNone(extract_pose_features(self.landmarks, 0.65))

    def test_template_requires_real_motion_and_resamples_frames(self) -> None:
        movement = [
            (index / 9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            for index in range(10)
        ]
        template = build_template(movement)

        self.assertEqual(len(template), 24)
        with self.assertRaisesRegex(ValueError, "enough movement"):
            build_template([(0.0,) * 16] * 10)


class GestureStabilizerTests(unittest.TestCase):
    def test_triggers_once_until_neutral_is_stable(self) -> None:
        stabilizer = GestureStabilizer(
            stable_seconds=0.2,
            release_seconds=0.2,
            cooldown_seconds=0.0,
        )

        self.assertIsNone(stabilizer.update("left_hand_up", 0.0))
        self.assertEqual(stabilizer.update("left_hand_up", 0.2), "left_hand_up")
        self.assertIsNone(stabilizer.update("left_hand_up", 0.5))
        self.assertIsNone(stabilizer.update(None, 0.6))
        self.assertIsNone(stabilizer.update("left_hand_up", 0.7))
        self.assertIsNone(stabilizer.update(None, 0.8))
        self.assertIsNone(stabilizer.update(None, 1.01))
        self.assertIsNone(stabilizer.update("left_hand_up", 1.1))
        self.assertEqual(stabilizer.update("left_hand_up", 1.31), "left_hand_up")

    def test_enforces_cooldown_after_neutral_release(self) -> None:
        stabilizer = GestureStabilizer(
            stable_seconds=0.2,
            release_seconds=0.0,
            cooldown_seconds=1.0,
        )

        self.assertIsNone(stabilizer.update("right_hand_up", 0.0))
        self.assertEqual(stabilizer.update("right_hand_up", 0.2), "right_hand_up")
        self.assertIsNone(stabilizer.update(None, 0.3))
        self.assertIsNone(stabilizer.update("right_hand_up", 0.4))
        self.assertIsNone(stabilizer.update("right_hand_up", 0.6))
        self.assertEqual(stabilizer.update("right_hand_up", 1.2), "right_hand_up")


if __name__ == "__main__":
    unittest.main()
