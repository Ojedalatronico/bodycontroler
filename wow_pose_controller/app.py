import argparse
import queue
import sys
import tkinter as tk
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput import keyboard

from wow_pose_controller.config import AppConfig, default_config_path, load_config
from wow_pose_controller.gui import PoseControllerGUI
from wow_pose_controller.gestures import GestureName, GestureStabilizer, Landmark, classify_pose
from wow_pose_controller.keyboard_output import KeyboardOutput, resolve_key
from wow_pose_controller.model import ensure_pose_model
from wow_pose_controller.recognition import load_gestures

WINDOW_NAME = "WoW Pose Controller"
POSE_CONNECTIONS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
)


def _start_keyboard_listener(commands: queue.Queue[str]) -> keyboard.Listener:
    held_hotkeys: set[keyboard.Key | keyboard.KeyCode] = set()

    def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None:
            return
        if key in (keyboard.Key.f8, keyboard.Key.f12) and key not in held_hotkeys:
            held_hotkeys.add(key)
            commands.put("toggle" if key == keyboard.Key.f8 else "pause")

    def on_release(key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is not None:
            held_hotkeys.discard(key)

    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return listener


def _stop_keyboard_listener(listener: keyboard.Listener) -> None:
    listener.stop()
    listener.join(timeout=1)


def _apply_control_commands(
    commands: queue.Queue[str],
    output: KeyboardOutput,
    enabled: bool,
) -> bool:
    while True:
        try:
            command = commands.get_nowait()
        except queue.Empty:
            return enabled

        if command == "toggle":
            enabled = not enabled
            if not enabled:
                output.release_all()
            state = "enabled" if enabled else "paused"
            print(f"Keyboard output {state}.")
        else:
            enabled = False
            output.release_all()
            print("Keyboard output paused by F12.")


def _draw_pose(frame, landmarks: list[Landmark]) -> None:
    height, width = frame.shape[:2]
    visible_points: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        if landmark.visibility >= 0.35:
            point = (int(landmark.x * width), int(landmark.y * height))
            visible_points[index] = point
            cv2.circle(frame, point, 4, (60, 220, 60), -1)

    for start, end in POSE_CONNECTIONS:
        if start in visible_points and end in visible_points:
            cv2.line(frame, visible_points[start], visible_points[end], (60, 220, 60), 2)


def _draw_status(
    frame,
    detected: GestureName | None,
    output_enabled: bool,
    message: str,
) -> None:
    height, _ = frame.shape[:2]
    output_text = "KEY OUTPUT: ACTIVE" if output_enabled else "KEY OUTPUT: PAUSED"
    output_color = (60, 220, 60) if output_enabled else (0, 165, 255)
    pose_text = f"POSE: {detected or 'neutral / not detected'}"
    cv2.putText(frame, output_text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, output_color, 2)
    cv2.putText(
        frame,
        pose_text,
        (16, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "F8 toggle | F12 pause | Q/Esc quit",
        (16, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    if message:
        cv2.putText(
            frame,
            message,
            (16, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            2,
        )


def _run(config: AppConfig) -> None:
    model_path = ensure_pose_model()
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    with ExitStack() as cleanup:
        landmarker = vision.PoseLandmarker.create_from_options(options)
        cleanup.callback(landmarker.close)

        camera = cv2.VideoCapture(config.camera_index)
        cleanup.callback(camera.release)
        if not camera.isOpened():
            raise RuntimeError(
                f"Could not open camera {config.camera_index}; check the index in config.json."
            )
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        output = KeyboardOutput()
        cleanup.callback(output.release_all)
        commands: queue.Queue[str] = queue.Queue()
        listener = _start_keyboard_listener(commands)
        cleanup.callback(_stop_keyboard_listener, listener)
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cleanup.callback(cv2.destroyAllWindows)

        stabilizer = GestureStabilizer(
            stable_seconds=config.stable_seconds,
            release_seconds=config.release_seconds,
            cooldown_seconds=config.cooldown_seconds,
        )
        output_enabled = False
        message = ""
        message_until = 0.0
        last_timestamp_ms = 0

        print("Camera preview running. Keyboard output starts paused.")
        print("F8 toggles output, F12 pauses it, and Q/Esc or Ctrl+C exits.")

        while True:
            if not listener.is_alive():
                raise RuntimeError("The global keyboard listener stopped unexpectedly.")

            output_enabled = _apply_control_commands(commands, output, output_enabled)
            camera_ok, frame = camera.read()
            if not camera_ok:
                raise RuntimeError("Could not read a frame from the camera.")

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            result = landmarker.detect_for_video(image, timestamp_ms)
            landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
            detected = (
                classify_pose(landmarks, config.visibility_threshold)
                if landmarks is not None
                else None
            )

            output_enabled = _apply_control_commands(commands, output, output_enabled)
            now = time.monotonic()
            triggered = stabilizer.update(detected, now)
            if triggered is not None:
                key_name = config.key_mappings.get(triggered)
                if key_name is None:
                    message = f"{triggered}: no key mapped"
                elif output_enabled:
                    output.tap(resolve_key(key_name))
                    message = f"{triggered} -> {key_name}"
                    print(f"Sent {key_name!r} for {triggered}.")
                else:
                    message = f"{triggered} detected; output is paused"
                message_until = now + 2.0

            if landmarks is not None:
                _draw_pose(frame, landmarks)
            if now >= message_until:
                message = ""
            _draw_status(frame, detected, output_enabled, message)
            cv2.imshow(WINDOW_NAME, frame)
            pressed = cv2.waitKey(1) & 0xFF
            if pressed in (ord("q"), 27):
                break


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record movement gestures and assign them keyboard keys."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config_path(),
        help="Path to the JSON configuration file.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Run the original pose preview without the recording interface.",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        if args.preview_only:
            _run(config)
            return 0
        gestures_path = args.config.resolve().parent / "gestures.json"
        gestures = load_gestures(gestures_path)
        PoseControllerGUI(config, gestures_path, gestures).run()
    except (OSError, RuntimeError, ValueError, tk.TclError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopping pose controller.")
    return 0
