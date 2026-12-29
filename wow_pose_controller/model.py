import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_SHA256 = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"
MODEL_MAX_BYTES = 50 * 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_cache_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    base = Path(local_app_data) if local_app_data else Path.home() / "AppData" / "Local"
    return base / "wow-pose-controller" / "pose_landmarker_lite.task"


def ensure_pose_model() -> Path:
    model_path = _model_cache_path()
    if model_path.exists():
        if _sha256(model_path) != MODEL_SHA256:
            raise RuntimeError(
                f"The cached pose model has an invalid checksum: {model_path}. "
                "Remove this file and run the app again to download a verified copy."
            )
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            delete=False,
            dir=model_path.parent,
            suffix=".download",
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            digest = hashlib.sha256()
            total_bytes = 0
            with urlopen(MODEL_URL, timeout=30) as response:
                while chunk := response.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > MODEL_MAX_BYTES:
                        raise RuntimeError("The pose model download exceeded the size limit.")
                    digest.update(chunk)
                    temporary_file.write(chunk)

        if digest.hexdigest() != MODEL_SHA256:
            raise RuntimeError("The downloaded pose model failed its SHA-256 checksum.")
        temporary_path.replace(model_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return model_path
