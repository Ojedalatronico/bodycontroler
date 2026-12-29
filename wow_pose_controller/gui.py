import base64
import queue
import time
import tkinter as tk
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pynput import keyboard

from wow_pose_controller.config import AppConfig
from wow_pose_controller.gestures import (
    ArmSide,
    GestureStabilizer,
    Landmark,
    PoseFeature,
    build_template,
    classify_pose,
    extract_curl_feature,
)
from wow_pose_controller.keyboard_output import KeyboardOutput, resolve_key
from wow_pose_controller.model import ensure_pose_model
from wow_pose_controller.recognition import (
    MAX_GESTURES,
    MotionMatcher,
    MotionTriggerGate,
    RecordedGesture,
    save_gestures,
)

WINDOW_NAME = "WoW Pose Controller"
PREVIEW_SIZE = (400, 300)
SAMPLE_INTERVAL_SECONDS = 0.08
MAX_RECORDING_SECONDS = 10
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


def _draw_pose(frame, landmarks: Sequence[Landmark]) -> None:
    height, width = frame.shape[:2]
    points: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        if landmark.visibility >= 0.35:
            point = (int(landmark.x * width), int(landmark.y * height))
            points[index] = point
            cv2.circle(frame, point, 4, (60, 220, 60), -1)
    for start, end in POSE_CONNECTIONS:
        if start in points and end in points:
            cv2.line(frame, points[start], points[end], (60, 220, 60), 2)


class PoseControllerGUI:
    def __init__(
        self,
        config: AppConfig,
        gestures_path: Path,
        gestures: list[RecordedGesture],
    ) -> None:
        self.config = config
        self.gestures_path = gestures_path
        self.gestures = gestures
        self.matcher = MotionMatcher(gestures)
        self.static_gate = self._new_gate()
        self.custom_gate = self._new_motion_gate()
        self._cleanup = ExitStack()
        self._camera: Any | None = None
        self._landmarker: Any | None = None
        self._output: KeyboardOutput | None = None
        self._listener: keyboard.Listener | None = None
        self._commands: queue.Queue[str] = queue.Queue()
        self._closed = False
        self._output_enabled = False
        self._recording = False
        self._recording_started = 0.0
        self._recording_side: ArmSide = "left"
        self._recording_samples: list[PoseFeature] = []
        self._pending_template: tuple[PoseFeature, ...] | None = None
        self._last_sample_at = 0.0
        self._last_timestamp_ms = 0
        self._preview_image: tk.PhotoImage | None = None

        self.root = tk.Tk()
        self.root.title(WINDOW_NAME)
        self.root.geometry("1020x690")
        self.root.minsize(940, 620)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._build_widgets()
        self._refresh_gesture_list()
        self.root.after(100, self._initialize_runtime)

    def _new_gate(self) -> GestureStabilizer:
        return GestureStabilizer(
            stable_seconds=self.config.stable_seconds,
            release_seconds=self.config.release_seconds,
            cooldown_seconds=self.config.cooldown_seconds,
        )

    def _new_motion_gate(self) -> MotionTriggerGate:
        return MotionTriggerGate(
            release_seconds=self.config.release_seconds,
            cooldown_seconds=self.config.cooldown_seconds,
        )

    def _build_widgets(self) -> None:
        container = ttk.Frame(self.root, padding=12)
        container.grid(row=0, column=0, sticky="nsew")
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        container.columnconfigure(0, weight=1)
        container.columnconfigure(1, weight=1)
        container.rowconfigure(0, weight=1)

        preview_frame = ttk.LabelFrame(container, text="Camera preview", padding=8)
        preview_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        preview_frame.rowconfigure(0, weight=1)
        preview_frame.columnconfigure(0, weight=1)
        self.preview_label = ttk.Label(
            preview_frame,
            text="Starting camera...",
            anchor="center",
            width=56,
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew")
        self.pose_text = tk.StringVar(value="Pose: waiting for camera")
        ttk.Label(preview_frame, textvariable=self.pose_text).grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )

        panel = ttk.Frame(container)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(4, weight=1)

        ttk.Label(panel, text="Keyboard output starts paused.").grid(
            row=0, column=0, sticky="w"
        )
        self.output_button = ttk.Button(
            panel,
            text="Enable keyboard output (F8)",
            command=self._toggle_output,
        )
        self.output_button.grid(row=1, column=0, sticky="ew", pady=(5, 2))
        ttk.Label(panel, text="F12 pauses output immediately.").grid(
            row=2, column=0, sticky="w", pady=(0, 10)
        )

        record_frame = ttk.LabelFrame(panel, text="Record a movement, then assign it", padding=8)
        record_frame.grid(row=3, column=0, sticky="ew")
        record_frame.columnconfigure(1, weight=1)
        ttk.Label(record_frame, text="Gesture name").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.name_var = tk.StringVar()
        ttk.Entry(record_frame, textvariable=self.name_var).grid(row=0, column=1, sticky="ew")
        ttk.Label(record_frame, text="Keyboard key").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=(6, 0)
        )
        self.key_var = tk.StringVar()
        ttk.Entry(record_frame, textvariable=self.key_var, width=12).grid(
            row=1, column=1, sticky="w", pady=(6, 0)
        )
        ttk.Label(record_frame, text="Arm side").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=(6, 0)
        )
        self.side_var = tk.StringVar(value="left")
        ttk.Combobox(
            record_frame,
            textvariable=self.side_var,
            values=("left", "right"),
            state="readonly",
            width=10,
        ).grid(row=2, column=1, sticky="w", pady=(6, 0))

        record_buttons = ttk.Frame(record_frame)
        record_buttons.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.start_button = ttk.Button(
            record_buttons,
            text="Start recording",
            command=self._start_recording,
        )
        self.start_button.grid(row=0, column=0, sticky="ew")
        self.stop_button = ttk.Button(
            record_buttons,
            text="Stop",
            command=self._stop_recording,
            state="disabled",
        )
        self.stop_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.save_button = ttk.Button(
            record_buttons,
            text="Save gesture and key",
            command=self._save_recording,
            state="disabled",
        )
        self.save_button.grid(row=0, column=2, sticky="ew", padx=(6, 0))
        for column in range(3):
            record_buttons.columnconfigure(column, weight=1)

        ttk.Label(panel, text="Saved custom gestures").grid(
            row=4, column=0, sticky="sw", pady=(12, 4)
        )
        list_frame = ttk.Frame(panel)
        list_frame.grid(row=5, column=0, sticky="nsew")
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        self.gesture_list = ttk.Treeview(
            list_frame,
            columns=("name", "side", "key"),
            show="headings",
            height=7,
            selectmode="browse",
        )
        self.gesture_list.heading("name", text="Gesture")
        self.gesture_list.heading("side", text="Arm")
        self.gesture_list.heading("key", text="Key")
        self.gesture_list.column("name", width=220, anchor="w")
        self.gesture_list.column("side", width=65, anchor="center")
        self.gesture_list.column("key", width=70, anchor="center")
        self.gesture_list.grid(row=0, column=0, sticky="nsew")
        self.gesture_list.bind("<<TreeviewSelect>>", self._select_gesture)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.gesture_list.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.gesture_list.configure(yscrollcommand=scrollbar.set)

        saved_buttons = ttk.Frame(panel)
        saved_buttons.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(saved_buttons, text="Change selected key", command=self._change_key).grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(saved_buttons, text="Delete selected", command=self._delete_selected).grid(
            row=0, column=1, sticky="ew", padx=(6, 0)
        )
        saved_buttons.columnconfigure(0, weight=1)
        saved_buttons.columnconfigure(1, weight=1)

        tolerance_frame = ttk.LabelFrame(panel, text="Recognition tolerance", padding=8)
        tolerance_frame.grid(row=7, column=0, sticky="ew", pady=(10, 0))
        self.tolerance_var = tk.DoubleVar(value=0.18)
        self.tolerance_value = tk.StringVar(value="0.18")
        ttk.Scale(
            tolerance_frame,
            from_=0.05,
            to=0.5,
            variable=self.tolerance_var,
            command=self._update_tolerance_label,
        ).grid(row=0, column=0, sticky="ew")
        ttk.Label(tolerance_frame, textvariable=self.tolerance_value, width=5).grid(
            row=0, column=1, padx=(8, 0)
        )
        tolerance_frame.columnconfigure(0, weight=1)

        self.status_text = tk.StringVar(
            value="Record one complete movement, stop, then enter its name and key."
        )
        ttk.Label(panel, textvariable=self.status_text, wraplength=460).grid(
            row=8, column=0, sticky="ew", pady=(10, 0)
        )
        ttk.Label(
            panel,
            text="F8 toggles key output | F12 pauses | Close this window to quit",
            wraplength=460,
        ).grid(row=9, column=0, sticky="ew", pady=(8, 0))

    def _initialize_runtime(self) -> None:
        try:
            model_path = ensure_pose_model()
            options = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)
            self._landmarker = landmarker
            self._cleanup.callback(landmarker.close)

            self._camera = cv2.VideoCapture(self.config.camera_index)
            self._cleanup.callback(self._camera.release)
            if not self._camera.isOpened():
                raise RuntimeError(
                    f"Could not open camera {self.config.camera_index}; check config.json."
                )
            self._camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            self._output = KeyboardOutput()
            self._cleanup.callback(self._output.release_all)
            self._listener = _start_keyboard_listener(self._commands)
            self._cleanup.callback(_stop_keyboard_listener, self._listener)
            self.status_text.set("Camera ready. Keyboard output is paused.")
            self.root.after(40, self._poll_hotkeys)
            self.root.after(0, self._update_frame)
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            messagebox.showerror("Could not start controller", str(error), parent=self.root)
            self.close()

    def _poll_hotkeys(self) -> None:
        if self._closed:
            return
        if self._listener is not None and not self._listener.is_alive():
            self._set_output_enabled(False)
            self.status_text.set("Global keyboard controls stopped. Restart the app.")
            return

        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                break
            if command == "toggle":
                self._toggle_output()
            else:
                self._set_output_enabled(False)
                self.status_text.set("Keyboard output paused by F12.")
        self.root.after(40, self._poll_hotkeys)

    def _update_frame(self) -> None:
        if self._closed or self._camera is None or self._landmarker is None:
            return
        camera_ok, frame = self._camera.read()
        if not camera_ok:
            self._set_output_enabled(False)
            self.status_text.set("Camera frame unavailable; check the camera connection.")
            self.root.after(250, self._update_frame)
            return

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(int(time.monotonic() * 1000), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        landmarks = result.pose_landmarks[0] if result.pose_landmarks else None
        now = time.monotonic()
        if now - self._last_sample_at >= SAMPLE_INTERVAL_SECONDS:
            self._last_sample_at = now
            self._process_sample(landmarks, now)

        if landmarks is not None:
            _draw_pose(frame, landmarks)
        self._show_frame(frame)
        self.root.after(30, self._update_frame)

    def _process_sample(self, landmarks: Sequence[Landmark] | None, now: float) -> None:
        static_pose = classify_pose(landmarks, self.config.visibility_threshold) if landmarks else None
        static_trigger = self.static_gate.update(static_pose, now)
        static_action = False
        if static_trigger is not None:
            key_name = self.config.key_mappings.get(static_trigger)
            if key_name is not None:
                self._send_key(static_trigger, key_name)
                static_action = True

        if self._recording:
            feature = (
                extract_curl_feature(
                    landmarks,
                    self._recording_side,
                    self.config.visibility_threshold,
                )
                if landmarks is not None
                else None
            )
            if feature is not None:
                self._recording_samples.append(feature)
            elapsed = now - self._recording_started
            self.pose_text.set(
                f"Recording {self._recording_side}-arm curl: "
                f"{len(self._recording_samples)} samples, {elapsed:.1f}s"
            )
            if elapsed >= MAX_RECORDING_SECONDS:
                self._stop_recording()
            return

        features: dict[ArmSide, PoseFeature | None] = {
            side: (
                extract_curl_feature(landmarks, side, self.config.visibility_threshold)
                if landmarks is not None
                else None
            )
            for side in ("left", "right")
        }
        match = self.matcher.match(features)
        tolerance = self.tolerance_var.get()
        accepted_match = match if match is not None and match.distance <= tolerance else None
        if match is None:
            if any(feature is not None for feature in features.values()):
                self.pose_text.set("No moving curl match yet; perform a full curl.")
            else:
                self.pose_text.set("Arm landmarks unavailable; keep shoulder, elbow, and wrist visible.")
        else:
            match_state = "match" if accepted_match is not None else "outside tolerance"
            self.pose_text.set(
                f"Closest: {match.name} ({match.distance:.2f}, {match_state}; "
                f"limit {tolerance:.2f})"
            )
        triggered = self.custom_gate.update(accepted_match, now)
        if triggered is not None and not static_action:
            gesture = next((item for item in self.gestures if item.name == triggered), None)
            if gesture is not None:
                self._send_key(gesture.name, gesture.key)

    def _show_frame(self, frame) -> None:
        preview = cv2.resize(frame, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
        success, encoded = cv2.imencode(".png", preview)
        if not success:
            self.status_text.set("Could not encode the camera preview.")
            return
        self._preview_image = tk.PhotoImage(
            data=base64.b64encode(encoded).decode("ascii"),
            format="PNG",
        )
        self.preview_label.configure(image=self._preview_image, text="")

    def _send_key(self, gesture_name: str, key_name: str) -> None:
        if not self._output_enabled or self._output is None:
            self.status_text.set(f"Detected {gesture_name}; output is paused.")
            return
        try:
            self._output.tap(resolve_key(key_name))
        except (OSError, RuntimeError, ValueError) as error:
            self._set_output_enabled(False)
            messagebox.showerror("Keyboard input failed", str(error), parent=self.root)
            return
        self.status_text.set(f"Sent {key_name!r} for {gesture_name}.")

    def _toggle_output(self) -> None:
        if self._output_enabled:
            self._set_output_enabled(False)
            self.status_text.set("Keyboard output paused.")
            return
        if self._recording:
            self.status_text.set("Stop recording before enabling keyboard output.")
            return
        self._set_output_enabled(True)
        self.status_text.set("Keyboard output active.")

    def _set_output_enabled(self, enabled: bool) -> None:
        if not enabled and self._output is not None:
            self._output.release_all()
        self._output_enabled = enabled
        self.output_button.configure(
            text="Pause keyboard output (F8)" if enabled else "Enable keyboard output (F8)"
        )

    def _start_recording(self) -> None:
        if self._camera is None or self._landmarker is None:
            self.status_text.set("Wait for the camera to finish starting.")
            return
        if len(self.gestures) >= MAX_GESTURES:
            self.status_text.set(f"You can save at most {MAX_GESTURES} custom gestures.")
            return
        if self._pending_template is not None and not messagebox.askyesno(
            "Discard unsaved recording?",
            "Starting a new recording will discard the current unsaved one.",
            parent=self.root,
        ):
            return

        self._pending_template = None
        self.save_button.configure(state="disabled")
        self._recording_samples = []
        self._recording_started = time.monotonic()
        self._recording_side = "right" if self.side_var.get() == "right" else "left"
        self._recording = True
        self.matcher.reset()
        self.custom_gate = self._new_motion_gate()
        self._set_output_enabled(False)
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status_text.set(
            "Recording started. Perform one complete movement, then press Stop."
        )

    def _stop_recording(self) -> None:
        if not self._recording:
            return
        self._recording = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        try:
            self._pending_template = build_template(self._recording_samples)
        except ValueError as error:
            self._pending_template = None
            self.save_button.configure(state="disabled")
            messagebox.showerror("Recording too short", str(error), parent=self.root)
            self.status_text.set("Recording was not saved. Try recording the full movement again.")
            return
        self.save_button.configure(state="normal")
        self.status_text.set(
            f"Captured {len(self._recording_samples)} samples. Enter a name and key, then save."
        )

    def _save_recording(self) -> None:
        if self._pending_template is None:
            return
        name = self.name_var.get().strip()
        key_name = self.key_var.get().strip()
        if not name:
            messagebox.showerror("Gesture name required", "Enter a name for this movement.")
            return
        if any(existing.name.casefold() == name.casefold() for existing in self.gestures):
            messagebox.showerror("Name already used", "Choose a unique gesture name.")
            return
        if len(name) > 48:
            messagebox.showerror("Name too long", "Use a gesture name of at most 48 characters.")
            return
        try:
            resolve_key(key_name)
            gesture = RecordedGesture(
                name,
                key_name,
                self._recording_side,
                self._pending_template,
            )
            updated = [*self.gestures, gesture]
            save_gestures(self.gestures_path, updated)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save gesture", str(error), parent=self.root)
            return

        self.gestures = updated
        self.matcher = MotionMatcher(self.gestures)
        self.custom_gate = self._new_motion_gate()
        self._pending_template = None
        self.name_var.set("")
        self.key_var.set("")
        self.save_button.configure(state="disabled")
        self._refresh_gesture_list()
        self.status_text.set(f"Saved {name!r} with key {key_name!r}.")

    def _change_key(self) -> None:
        selection = self.gesture_list.selection()
        if not selection:
            self.status_text.set("Select a saved custom gesture first.")
            return
        index = int(selection[0])
        key_name = self.key_var.get().strip()
        try:
            resolve_key(key_name)
            updated = list(self.gestures)
            current = updated[index]
            updated[index] = RecordedGesture(
                current.name,
                key_name,
                current.side,
                current.template,
            )
            save_gestures(self.gestures_path, updated)
        except (OSError, ValueError, IndexError) as error:
            messagebox.showerror("Could not change key", str(error), parent=self.root)
            return
        self.gestures = updated
        self.matcher = MotionMatcher(self.gestures)
        self._refresh_gesture_list()
        self.gesture_list.selection_set(str(index))
        self.status_text.set(f"Updated {current.name!r} to use {key_name!r}.")

    def _delete_selected(self) -> None:
        selection = self.gesture_list.selection()
        if not selection:
            self.status_text.set("Select a saved custom gesture first.")
            return
        index = int(selection[0])
        gesture = self.gestures[index]
        if not messagebox.askyesno(
            "Delete gesture?",
            f"Delete {gesture.name!r} and its recorded movement?",
            parent=self.root,
        ):
            return
        updated = [item for position, item in enumerate(self.gestures) if position != index]
        try:
            save_gestures(self.gestures_path, updated)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not delete gesture", str(error), parent=self.root)
            return
        self.gestures = updated
        self.matcher = MotionMatcher(self.gestures)
        self.custom_gate = self._new_motion_gate()
        self._refresh_gesture_list()
        self.status_text.set(f"Deleted {gesture.name!r}.")

    def _select_gesture(self, _event) -> None:
        selection = self.gesture_list.selection()
        if selection:
            index = int(selection[0])
            if index < len(self.gestures):
                self.key_var.set(self.gestures[index].key)
                self.side_var.set(self.gestures[index].side)

    def _refresh_gesture_list(self) -> None:
        self.gesture_list.delete(*self.gesture_list.get_children())
        for index, gesture in enumerate(self.gestures):
            self.gesture_list.insert(
                "",
                "end",
                iid=str(index),
                values=(gesture.name, gesture.side, gesture.key),
            )

    def _update_tolerance_label(self, value: str) -> None:
        self.tolerance_value.set(f"{float(value):.2f}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._cleanup.close()
        finally:
            cv2.destroyAllWindows()
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
