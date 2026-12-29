# WoW Pose Controller

A Windows desktop app for recording a body movement with a webcam, assigning it a keyboard key, and detecting that movement later. For example, record one complete left-arm curl, stop the recording, name it, and assign `1`. The app processes pose landmarks locally and does not read or modify the game process.

## Requirements and setup

- 64-bit Windows, Python 3.14, `uv`, and a webcam
- Internet access the first time the app starts, to download the pose model

From PowerShell:

```powershell
uv sync
uv run main.py
```

The app opens a window with a camera preview and controls. The camera index defaults to `0`; change it in `config.json` if needed. On first launch, the app downloads Google's MediaPipe Lite model to `%LOCALAPPDATA%\wow-pose-controller\` and verifies its SHA-256 checksum.

## Record and assign a movement

1. Frame your upper body and hips in the camera view so shoulders, elbows, wrists, and hips are visible.
2. Select **Start recording**, perform one complete movement (such as one left-arm curl), then select **Stop**.
3. Enter a gesture name and a key, such as `Left-arm curl` and `1`.
4. Select **Save gesture and key**. The saved gesture appears in the list and is available for recognition.
5. Select a saved gesture to change its key, or delete it from the list.

Record one clear movement at a time. A recording needs visible motion and at least eight pose samples. The app normalizes landmarks to torso size and position, resamples the motion, and compares it with recent camera samples at several speeds. Use the **Recognition tolerance** slider to make matching stricter or looser. Higher tolerance can make false matches more likely.

Custom gesture templates and key assignments are saved locally in `gestures.json`. The app stores normalized pose data, not camera images or video. Existing simple raised-hand mappings remain configurable in `config.json`.

## Keyboard controls

Keyboard output starts **paused**:

- **F8** or the window button toggles keyboard output.
- **F12** or the pause state stops keyboard output.
- Close the app window to quit.
- **Ctrl+C** in the terminal also quits.

Each recognized gesture sends one key press and release. F8 and F12 are reserved application controls, and their key presses are not swallowed; leave them unbound in-game.

Keyboard input is sent through the operating system. The app does not interact with the game process or bypass anti-cheat. Check the current game rules before enabling external input, and use it only where permitted.

## Privacy and troubleshooting

Camera frames and pose inference stay on the local computer; frames are not saved or uploaded. MediaPipe's published privacy notice says its Tasks APIs may send performance and usage metrics, but not input images or video.

If the camera does not open, check camera permissions and try another `camera_index` in `config.json`. To run the original preview instead of the recording UI, use `uv run main.py --preview-only`.

## Tests

Run the unit tests without a webcam:

```powershell
uv run python -m unittest discover -s tests -v
```

Tests cover pose classification, normalized movement features, gesture matching and persistence, stability/cooldown behavior, configuration validation, and key-release cleanup. A physical camera and keyboard still need manual verification on the target computer.
