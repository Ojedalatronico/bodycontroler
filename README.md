# WoW Pose Controller

A Windows desktop app for recording a simple arm movement with a webcam, assigning it a keyboard key, and detecting that movement later. For example, choose the left arm, record one complete curl, then name it and assign `1`. The app processes pose landmarks locally and does not read or modify the game process.

## Requirements and setup

- 64-bit Windows, Python 3.14, `uv`, and a webcam
- Internet access the first time the app starts, to download the pose model

From PowerShell:

```powershell
uv sync
uv run main.py
```

The app opens a window with a camera preview and controls. The camera index defaults to `0`; change it in `config.json` if needed. On first launch, the app downloads Google's MediaPipe Lite model to `%LOCALAPPDATA%\wow-pose-controller\` and verifies its SHA-256 checksum.

## Record and assign an arm curl

1. Keep the selected arm's shoulder, elbow, and wrist visible in the camera preview.
2. Select **left** or **right** under **Arm side**.
3. Select **Start recording**, perform one smooth curl and return your arm, then select **Stop**.
4. Enter a gesture name and keyboard key, such as `Left-arm curl` and `1`.
5. Select **Save gesture and key**. The saved gesture appears in the list and is available for recognition.
6. Select a saved gesture to change its key, or delete it from the list.

Record one clear curl at a time. A recording needs visible movement and at least six samples. Recognition now uses only the selected arm's shoulder, elbow, and wrist, reducing them to the elbow angle. It compares recent elbow-angle samples with the recording at several speeds and triggers after two consecutive matches. You do not need to record eight separate moves or poses. The earlier recognizer compared many body landmarks, so a partially hidden or poorly tracked hip or arm could prevent an otherwise valid movement from matching.

Use the **Recognition tolerance** slider to make matching stricter or looser. A higher tolerance accepts more variation but can make false matches more likely. If an old saved gesture is recognized poorly, record it again as an arm curl.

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

Tests cover pose classification, elbow-angle features, curl matching and legacy-template migration, trigger gating, configuration validation, and key-release cleanup. A physical camera and keyboard still need manual verification on the target computer.
