import math
from collections.abc import Sequence
from typing import Literal, Protocol

GestureName = Literal["left_hand_up", "right_hand_up", "both_hands_up"]
GESTURES: tuple[GestureName, ...] = ("left_hand_up", "right_hand_up", "both_hands_up")
ArmSide = Literal["left", "right"]
PoseFeature = tuple[float, ...]
FEATURE_SIZE = 1
TEMPLATE_SAMPLE_COUNT = 24
MIN_RECORDING_SAMPLES = 6


class Landmark(Protocol):
    x: float
    y: float
    visibility: float


def extract_curl_feature(
    landmarks: Sequence[Landmark],
    side: ArmSide,
    visibility_threshold: float,
) -> PoseFeature | None:
    if not 0 <= visibility_threshold <= 1:
        raise ValueError("visibility_threshold must be between zero and one.")
    if side == "left":
        shoulder_index, elbow_index, wrist_index = 11, 13, 15
    elif side == "right":
        shoulder_index, elbow_index, wrist_index = 12, 14, 16
    else:
        raise ValueError("side must be 'left' or 'right'.")
    if len(landmarks) <= wrist_index:
        return None

    shoulder = landmarks[shoulder_index]
    elbow = landmarks[elbow_index]
    wrist = landmarks[wrist_index]
    points = (shoulder, elbow, wrist)
    if any(
        landmark.visibility < visibility_threshold
        or not math.isfinite(landmark.x)
        or not math.isfinite(landmark.y)
        or not math.isfinite(landmark.visibility)
        for landmark in points
    ):
        return None

    upper_arm = (shoulder.x - elbow.x, shoulder.y - elbow.y)
    forearm = (wrist.x - elbow.x, wrist.y - elbow.y)
    upper_arm_length = math.hypot(*upper_arm)
    forearm_length = math.hypot(*forearm)
    if upper_arm_length < 0.02 or forearm_length < 0.02:
        return None

    cosine = sum(first * second for first, second in zip(upper_arm, forearm))
    cosine /= upper_arm_length * forearm_length
    angle = math.acos(max(-1.0, min(1.0, cosine)))
    return (angle / math.pi,)


def resample_sequence(
    sequence: Sequence[PoseFeature],
    target_length: int = TEMPLATE_SAMPLE_COUNT,
) -> tuple[PoseFeature, ...]:
    if not sequence:
        raise ValueError("A pose sequence cannot be empty.")
    if target_length < 2:
        raise ValueError("target_length must be at least two.")
    dimensions = len(sequence[0])
    if dimensions != FEATURE_SIZE or any(len(frame) != dimensions for frame in sequence):
        raise ValueError(f"Every pose sample must have {FEATURE_SIZE} features.")

    resampled: list[PoseFeature] = []
    for target_index in range(target_length):
        position = target_index * (len(sequence) - 1) / (target_length - 1)
        left_index = int(position)
        right_index = min(left_index + 1, len(sequence) - 1)
        fraction = position - left_index
        resampled.append(
            tuple(
                left + (right - left) * fraction
                for left, right in zip(sequence[left_index], sequence[right_index])
            )
        )
    return tuple(resampled)


def build_template(samples: Sequence[PoseFeature]) -> tuple[PoseFeature, ...]:
    if len(samples) < MIN_RECORDING_SAMPLES:
        raise ValueError(
            f"Record at least {MIN_RECORDING_SAMPLES} visible pose samples before saving."
        )
    if any(
        len(sample) != FEATURE_SIZE
        or any(not math.isfinite(value) for value in sample)
        for sample in samples
    ):
        raise ValueError("The recording contains an invalid pose sample.")
    average_motion = sum(
        max(values) - min(values)
        for values in zip(*samples)
    ) / FEATURE_SIZE
    if average_motion < 0.025:
        raise ValueError("The recording did not contain enough movement. Record a full gesture.")
    return resample_sequence(samples)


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
        self._candidate: str | None = None
        self._candidate_since: float | None = None
        self._release_since: float | None = None
        self._latched = False
        self._last_trigger = float("-inf")

    def update(self, gesture: str | None, now: float) -> str | None:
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
