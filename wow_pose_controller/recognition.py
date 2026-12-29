import json
import math
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_pose_controller.gestures import (
    ArmSide,
    FEATURE_SIZE,
    TEMPLATE_SAMPLE_COUNT,
    PoseFeature,
    build_template,
    resample_sequence,
)
from wow_pose_controller.keyboard_output import resolve_key

SCHEMA_VERSION = 2
MAX_GESTURES = 20
MIN_WINDOW_SAMPLES = round(TEMPLATE_SAMPLE_COUNT * 0.4)
MAX_WINDOW_SAMPLES = round(TEMPLATE_SAMPLE_COUNT * 1.6)
MIN_CURL_EXCURSION = 0.06
RELATIVE_CURL_EXCURSION = 0.35


@dataclass(frozen=True)
class RecordedGesture:
    name: str
    key: str
    side: ArmSide
    template: tuple[PoseFeature, ...]


@dataclass(frozen=True)
class GestureMatch:
    name: str
    side: ArmSide
    distance: float


def _validate_gestures(gestures: list[RecordedGesture]) -> None:
    if len(gestures) > MAX_GESTURES:
        raise ValueError(f"You can save at most {MAX_GESTURES} gestures.")

    names: set[str] = set()
    for gesture in gestures:
        name = gesture.name.strip()
        if not name or len(name) > 48:
            raise ValueError("Gesture names must contain 1 to 48 characters.")
        if name != gesture.name:
            raise ValueError("Gesture names cannot start or end with whitespace.")
        if name.casefold() in names:
            raise ValueError(f"A gesture named {name!r} already exists.")
        names.add(name.casefold())
        resolve_key(gesture.key)
        if gesture.side not in ("left", "right"):
            raise ValueError(f"The arm side for {name!r} must be left or right.")
        if len(gesture.template) != TEMPLATE_SAMPLE_COUNT:
            raise ValueError(
                f"The template for {name!r} must contain {TEMPLATE_SAMPLE_COUNT} samples."
            )
        for sample in gesture.template:
            if len(sample) != FEATURE_SIZE or any(not math.isfinite(value) for value in sample):
                raise ValueError(f"The template for {name!r} contains invalid pose data.")


def load_gestures(path: Path) -> list[RecordedGesture]:
    if not path.exists():
        return []

    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid gesture data in {path}: {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"Unsupported gesture data format in {path}.")
    if data.get("schema_version") == 1:
        return _migrate_v1_gestures(data)
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported gesture data format in {path}.")
    raw_gestures = data.get("gestures")
    if not isinstance(raw_gestures, list):
        raise ValueError("The gestures property must be a list.")

    gestures: list[RecordedGesture] = []
    for index, item in enumerate(raw_gestures):
        if not isinstance(item, dict):
            raise ValueError(f"Gesture entry {index + 1} must be an object.")
        name = item.get("name")
        key = item.get("key")
        side = item.get("side")
        raw_template = item.get("template")
        if not isinstance(name, str) or not isinstance(key, str) or side not in ("left", "right"):
            raise ValueError(f"Gesture entry {index + 1} needs a name, key, and arm side.")
        if not isinstance(raw_template, list) or len(raw_template) != TEMPLATE_SAMPLE_COUNT:
            raise ValueError(
                f"Gesture entry {index + 1} needs {TEMPLATE_SAMPLE_COUNT} pose samples."
            )

        template: list[PoseFeature] = []
        for sample in raw_template:
            if not isinstance(sample, list) or len(sample) != FEATURE_SIZE:
                raise ValueError(f"Gesture entry {index + 1} contains an invalid pose sample.")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in sample
            ):
                raise ValueError(f"Gesture entry {index + 1} contains non-numeric pose data.")
            template.append(tuple(float(value) for value in sample))
        gestures.append(
            RecordedGesture(name=name, key=key, side=side, template=tuple(template))
        )

    _validate_gestures(gestures)
    return gestures


def save_gestures(path: Path, gestures: list[RecordedGesture]) -> None:
    _validate_gestures(gestures)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": SCHEMA_VERSION,
        "gestures": [
            {
                "name": gesture.name,
                "key": gesture.key,
                "side": gesture.side,
                "template": gesture.template,
            }
            for gesture in gestures
        ],
    }

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            delete=False,
            dir=path.parent,
            suffix=".tmp",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(data, temporary_file, indent=2)
            temporary_file.write("\n")
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class MotionMatcher:
    def __init__(self, gestures: list[RecordedGesture]) -> None:
        _validate_gestures(gestures)
        self._gestures = tuple(gestures)
        self._history: dict[ArmSide, deque[PoseFeature]] = {
            "left": deque(maxlen=MAX_WINDOW_SAMPLES),
            "right": deque(maxlen=MAX_WINDOW_SAMPLES),
        }

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()

    def match(
        self,
        features: dict[ArmSide, PoseFeature | None],
    ) -> GestureMatch | None:
        for side in ("left", "right"):
            feature = features.get(side)
            if feature is None:
                self._history[side].clear()
                continue
            if len(feature) != FEATURE_SIZE or any(
                not math.isfinite(value) for value in feature
            ):
                raise ValueError(f"The current {side}-arm pose contains invalid features.")
            self._history[side].append(feature)

        best_match: GestureMatch | None = None
        for gesture in self._gestures:
            history = tuple(self._history[gesture.side])
            if len(history) < MIN_WINDOW_SAMPLES:
                continue
            windows: list[tuple[PoseFeature, ...]] = []
            for duration in range(MIN_WINDOW_SAMPLES, MAX_WINDOW_SAMPLES + 1, 2):
                if len(history) >= duration:
                    candidate = resample_sequence(history[-duration:])
                    template_excursion = self._excursion(gesture.template)
                    candidate_excursion = self._excursion(candidate)
                    required_excursion = max(
                        MIN_CURL_EXCURSION,
                        template_excursion * RELATIVE_CURL_EXCURSION,
                    )
                    if candidate_excursion >= required_excursion:
                        windows.append(candidate)
            for window in windows:
                distance = self._distance(gesture.template, window)
                if best_match is None or distance < best_match.distance:
                    best_match = GestureMatch(gesture.name, gesture.side, distance)

        return best_match

    @staticmethod
    def _excursion(sequence: tuple[PoseFeature, ...]) -> float:
        return max(frame[0] for frame in sequence) - min(frame[0] for frame in sequence)

    @staticmethod
    def _distance(
        template: tuple[PoseFeature, ...],
        candidate: tuple[PoseFeature, ...],
    ) -> float:
        squared_error = sum(
            (expected - actual) ** 2
            for expected_frame, actual_frame in zip(template, candidate)
            for expected, actual in zip(expected_frame, actual_frame)
        )
        return math.sqrt(squared_error / (TEMPLATE_SAMPLE_COUNT * FEATURE_SIZE))


class MotionTriggerGate:
    def __init__(self, release_seconds: float, cooldown_seconds: float) -> None:
        if release_seconds < 0 or cooldown_seconds < 0:
            raise ValueError("release_seconds and cooldown_seconds cannot be negative.")
        self._release_seconds = release_seconds
        self._cooldown_seconds = cooldown_seconds
        self._candidate: str | None = None
        self._candidate_count = 0
        self._release_since: float | None = None
        self._latched = False
        self._last_trigger = float("-inf")

    def update(self, match: GestureMatch | None, now: float) -> str | None:
        if self._latched:
            if match is None:
                if self._release_since is None:
                    self._release_since = now
                if now - self._release_since >= self._release_seconds:
                    self._latched = False
                    self._candidate = None
                    self._candidate_count = 0
                    self._release_since = None
            else:
                self._release_since = None
            return None

        if match is None:
            self._candidate = None
            self._candidate_count = 0
            return None
        if match.name == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = match.name
            self._candidate_count = 1
        if self._candidate_count < 2:
            return None
        if now - self._last_trigger < self._cooldown_seconds:
            return None

        self._latched = True
        self._last_trigger = now
        return match.name


def _migrate_v1_gestures(data: dict[str, Any]) -> list[RecordedGesture]:
    raw_gestures = data.get("gestures")
    if not isinstance(raw_gestures, list):
        raise ValueError("The gestures property must be a list.")

    migrated: list[RecordedGesture] = []
    for index, item in enumerate(raw_gestures):
        if not isinstance(item, dict):
            raise ValueError(f"Legacy gesture entry {index + 1} must be an object.")
        name, key, raw_template = item.get("name"), item.get("key"), item.get("template")
        if not isinstance(name, str) or not isinstance(key, str):
            raise ValueError(f"Legacy gesture entry {index + 1} needs a name and key.")
        if not isinstance(raw_template, list) or len(raw_template) != TEMPLATE_SAMPLE_COUNT:
            raise ValueError(f"Legacy gesture entry {index + 1} has an invalid template.")
        side: ArmSide = (
            "right" if any(word in name.casefold() for word in ("right", "derech")) else "left"
        )
        samples: list[PoseFeature] = []
        for frame in raw_template:
            if (
                not isinstance(frame, list)
                or len(frame) != 16
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in frame
                )
            ):
                raise ValueError(f"Legacy gesture entry {index + 1} has invalid pose data.")
            shoulder_index, elbow_index, wrist_index = (
                (0, 4, 8) if side == "left" else (2, 6, 10)
            )
            shoulder = (float(frame[shoulder_index]), float(frame[shoulder_index + 1]))
            elbow = (float(frame[elbow_index]), float(frame[elbow_index + 1]))
            wrist = (float(frame[wrist_index]), float(frame[wrist_index + 1]))
            upper_arm = (shoulder[0] - elbow[0], shoulder[1] - elbow[1])
            forearm = (wrist[0] - elbow[0], wrist[1] - elbow[1])
            lengths = math.hypot(*upper_arm) * math.hypot(*forearm)
            if lengths < 0.0001:
                raise ValueError(f"Legacy gesture entry {index + 1} cannot be migrated.")
            cosine = sum(first * second for first, second in zip(upper_arm, forearm)) / lengths
            samples.append((math.acos(max(-1.0, min(1.0, cosine))) / math.pi,))
        try:
            template = build_template(samples)
        except ValueError as error:
            raise ValueError(
                f"Legacy gesture {name!r} cannot be migrated. Record it again as an arm curl."
            ) from error
        migrated.append(RecordedGesture(name, key, side, template))

    _validate_gestures(migrated)
    return migrated
