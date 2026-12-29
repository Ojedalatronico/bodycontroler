import json
import math
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wow_pose_controller.gestures import (
    FEATURE_SIZE,
    TEMPLATE_SAMPLE_COUNT,
    PoseFeature,
    resample_sequence,
)
from wow_pose_controller.keyboard_output import resolve_key

SCHEMA_VERSION = 1
MAX_GESTURES = 20
MIN_WINDOW_SAMPLES = round(TEMPLATE_SAMPLE_COUNT * 0.6)
MAX_WINDOW_SAMPLES = round(TEMPLATE_SAMPLE_COUNT * 1.4)


@dataclass(frozen=True)
class RecordedGesture:
    name: str
    key: str
    template: tuple[PoseFeature, ...]


@dataclass(frozen=True)
class GestureMatch:
    name: str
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

    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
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
        raw_template = item.get("template")
        if not isinstance(name, str) or not isinstance(key, str):
            raise ValueError(f"Gesture entry {index + 1} needs a name and a key.")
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
        gestures.append(RecordedGesture(name=name, key=key, template=tuple(template)))

    _validate_gestures(gestures)
    return gestures


def save_gestures(path: Path, gestures: list[RecordedGesture]) -> None:
    _validate_gestures(gestures)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema_version": SCHEMA_VERSION,
        "gestures": [
            {"name": gesture.name, "key": gesture.key, "template": gesture.template}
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
        self._history: deque[PoseFeature] = deque(maxlen=MAX_WINDOW_SAMPLES)

    def reset(self) -> None:
        self._history.clear()

    def match(self, feature: PoseFeature | None, threshold: float) -> GestureMatch | None:
        if not 0 < threshold <= 1:
            raise ValueError("The match threshold must be greater than zero and at most one.")
        if feature is None:
            self.reset()
            return None
        if len(feature) != FEATURE_SIZE or any(not math.isfinite(value) for value in feature):
            raise ValueError("The current pose contains invalid features.")
        self._history.append(feature)
        if not self._gestures or len(self._history) < MIN_WINDOW_SAMPLES:
            return None

        history = tuple(self._history)
        windows: list[tuple[PoseFeature, ...]] = []
        for duration in range(MIN_WINDOW_SAMPLES, MAX_WINDOW_SAMPLES + 1, 2):
            if len(history) >= duration:
                windows.append(resample_sequence(history[-duration:]))

        best_match: GestureMatch | None = None
        for gesture in self._gestures:
            for window in windows:
                distance = self._distance(gesture.template, window)
                if best_match is None or distance < best_match.distance:
                    best_match = GestureMatch(gesture.name, distance)

        return best_match if best_match is not None and best_match.distance <= threshold else None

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
