import json
import math
from dataclasses import dataclass
from pathlib import Path

from wow_pose_controller.gestures import GESTURES
from wow_pose_controller.keyboard_output import resolve_key

DEFAULT_KEY_MAPPINGS: dict[str, str] = {
    "left_hand_up": "1",
    "right_hand_up": "2",
    "both_hands_up": "3",
}


@dataclass(frozen=True)
class AppConfig:
    camera_index: int
    stable_seconds: float
    release_seconds: float
    cooldown_seconds: float
    visibility_threshold: float
    key_mappings: dict[str, str]


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "config.json"


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def load_config(path: Path) -> AppConfig:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"Configuration file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {path}: {error}") from error

    if not isinstance(raw, dict):
        raise ValueError("The configuration must be a JSON object.")

    allowed_fields = {
        "camera_index",
        "stable_seconds",
        "release_seconds",
        "cooldown_seconds",
        "visibility_threshold",
        "key_mappings",
    }
    unexpected_fields = set(raw) - allowed_fields
    if unexpected_fields:
        names = ", ".join(sorted(str(field) for field in unexpected_fields))
        raise ValueError(f"Unknown configuration field(s): {names}.")

    camera_index = raw.get("camera_index", 0)
    if isinstance(camera_index, bool) or not isinstance(camera_index, int) or camera_index < 0:
        raise ValueError("camera_index must be a non-negative integer.")

    stable_seconds = _number(raw.get("stable_seconds", 0.35), "stable_seconds")
    release_seconds = _number(raw.get("release_seconds", 0.25), "release_seconds")
    cooldown_seconds = _number(raw.get("cooldown_seconds", 0.8), "cooldown_seconds")
    visibility_threshold = _number(raw.get("visibility_threshold", 0.65), "visibility_threshold")

    if stable_seconds <= 0:
        raise ValueError("stable_seconds must be greater than zero.")
    if release_seconds < 0:
        raise ValueError("release_seconds cannot be negative.")
    if cooldown_seconds < 0:
        raise ValueError("cooldown_seconds cannot be negative.")
    if not 0 <= visibility_threshold <= 1:
        raise ValueError("visibility_threshold must be between zero and one.")

    raw_mappings = raw.get("key_mappings", DEFAULT_KEY_MAPPINGS)
    if not isinstance(raw_mappings, dict):
        raise ValueError("key_mappings must be a JSON object.")

    key_mappings: dict[str, str] = {}
    for gesture, key_name in raw_mappings.items():
        if not isinstance(gesture, str) or gesture not in GESTURES:
            raise ValueError(f"Unknown gesture in key_mappings: {gesture!r}.")
        if not isinstance(key_name, str):
            raise ValueError(f"The key for {gesture} must be a string.")
        resolve_key(key_name)
        key_mappings[gesture] = key_name

    return AppConfig(
        camera_index=camera_index,
        stable_seconds=stable_seconds,
        release_seconds=release_seconds,
        cooldown_seconds=cooldown_seconds,
        visibility_threshold=visibility_threshold,
        key_mappings=key_mappings,
    )
