from collections.abc import Sequence
from typing import Literal, Protocol

GestureName = Literal["left_hand_up", "right_hand_up", "both_hands_up"]
GESTURES: tuple[GestureName, ...] = ("left_hand_up", "right_hand_up", "both_hands_up")


class Landmark(Protocol):
    x: float
    y: float
    visibility: float


def classify_pose(
    landmarks: Sequence[Landmark],
    visibility_threshold: float,
    wrist_raise_margin: float = 0.04,
) -> GestureName | None:
    left_shoulder_index = 11
    right_shoulder_index = 12
    left_wrist_index = 15
    right_wrist_index = 16
    if len(landmarks) <= right_wrist_index:
        return None

    def wrist_is_raised(wrist_index: int, shoulder_index: int) -> bool:
        wrist = landmarks[wrist_index]
        shoulder = landmarks[shoulder_index]
        return (
            wrist.visibility >= visibility_threshold
            and shoulder.visibility >= visibility_threshold
            and wrist.y < shoulder.y - wrist_raise_margin
        )

    left_raised = wrist_is_raised(left_wrist_index, left_shoulder_index)
    right_raised = wrist_is_raised(right_wrist_index, right_shoulder_index)

    if left_raised and right_raised:
        return "both_hands_up"
    if left_raised:
        return "left_hand_up"
    if right_raised:
        return "right_hand_up"
    return None


class GestureStabilizer:
    def __init__(
        self,
        stable_seconds: float,
        release_seconds: float,
        cooldown_seconds: float,
    ) -> None:
        if stable_seconds <= 0:
            raise ValueError("stable_seconds must be greater than zero.")
        if release_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("release_seconds and cooldown_seconds cannot be negative.")
        self._stable_seconds = stable_seconds
        self._release_seconds = release_seconds
        self._cooldown_seconds = cooldown_seconds
        self._candidate: GestureName | None = None
        self._candidate_since: float | None = None
        self._release_since: float | None = None
        self._latched = False
        self._last_trigger = float("-inf")

    def update(self, gesture: GestureName | None, now: float) -> GestureName | None:
        if self._latched:
            if gesture is None:
                if self._release_since is None:
                    self._release_since = now
                if now - self._release_since >= self._release_seconds:
                    self._latched = False
                    self._candidate = None
                    self._candidate_since = None
                    self._release_since = None
            else:
                self._release_since = None
            return None

        if gesture is None:
            self._candidate = None
            self._candidate_since = None
            return None

        if gesture != self._candidate:
            self._candidate = gesture
            self._candidate_since = now
            return None

        if self._candidate_since is None or now - self._candidate_since < self._stable_seconds:
            return None
        if now - self._last_trigger < self._cooldown_seconds:
            return None

        self._latched = True
        self._last_trigger = now
        return gesture
