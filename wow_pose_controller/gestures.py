import math
from collections.abc import Sequence
from typing import Literal, Protocol

GestureName = Literal["left_hand_up", "right_hand_up", "both_hands_up"]
GESTURES: tuple[GestureName, ...] = ("left_hand_up", "right_hand_up", "both_hands_up")
PoseFeature = tuple[float, ...]
FEATURE_LANDMARKS = (11, 12, 13, 14, 15, 16, 23, 24)
FEATURE_SIZE = len(FEATURE_LANDMARKS) * 2
TEMPLATE_SAMPLE_COUNT = 24
MIN_RECORDING_SAMPLES = 8


class Landmark(Protocol):
    x: float
    y: float
    visibility: float


def extract_pose_features(
    landmarks: Sequence[Landmark],
    visibility_threshold: float,
) -> PoseFeature | None:
    if not 0 <= visibility_threshold <= 1:
        raise ValueError("visibility_threshold must be between zero and one.")
    if len(landmarks) <= max(FEATURE_LANDMARKS):
        return None

    points = [landmarks[index] for index in FEATURE_LANDMARKS]
    if any(
        landmark.visibility < visibility_threshold
        or not math.isfinite(landmark.x)
        or not math.isfinite(landmark.y)
        or not math.isfinite(landmark.visibility)
        for landmark in points
    ):
        return None

    left_shoulder, right_shoulder, _, _, _, _, left_hip, right_hip = points
    shoulder_center = (
        (left_shoulder.x + right_shoulder.x) / 2,
        (left_shoulder.y + right_shoulder.y) / 2,
    )
    hip_center = ((left_hip.x + right_hip.x) / 2, (left_hip.y + right_hip.y) / 2)
    torso_scale = math.dist(shoulder_center, hip_center)
    if torso_scale < 0.05:
        return None

    origin_x = (shoulder_center[0] + hip_center[0]) / 2
    origin_y = (shoulder_center[1] + hip_center[1]) / 2
    features: list[float] = []
    for landmark in points:
        features.extend(
            (
                (landmark.x - origin_x) / torso_scale,
                (landmark.y - origin_y) / torso_scale,
            )
        )
    return tuple(features)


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
