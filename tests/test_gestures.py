import unittest
from dataclasses import dataclass

from wow_pose_controller.gestures import GestureStabilizer, classify_pose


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
