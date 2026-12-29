# WoW Pose Controller

A Windows MVP that detects a few webcam poses locally and maps each stable pose to one keyboard tap. It starts with keyboard output paused, displays a live camera preview, and does not read or modify the game process.

## Requirements

- 64-bit Windows
- Python 3.14 (the version pinned in `.python-version`)
- `uv`
- A webcam
- An internet connection on first launch to download the pose model

## Setup and run

From the project directory in PowerShell:

```powershell
uv sync
uv run main.py
```

On first launch, the app downloads Google's MediaPipe Lite pose model to `%LOCALAPPDATA%\wow-pose-controller\` and verifies its SHA-256 checksum. Later runs use the cached model.

The camera index defaults to `0`. If the preview cannot open your camera, try another index in `config.json` (for example, `1`).

## Gestures and controls

The initial gestures are:

| Pose | Default key |
| --- | --- |
| Raise your left hand above your left shoulder | `1` |
| Raise your right hand above your right shoulder | `2` |
| Raise both hands above your shoulders | `3` |

A gesture must remain stable for `stable_seconds`. It triggers once and must return to neutral for `release_seconds` before it can trigger again. `cooldown_seconds` limits how quickly successive gestures can send keys. Visibility is filtered using `visibility_threshold`.

Keyboard output is **paused by default**:

- **F8**: toggle keyboard output on or off
- **F12**: immediately pause keyboard output
- **Q** or **Esc** while the preview window is focused: quit
- **Ctrl+C** in the terminal: quit

F8 and F12 are reserved and cannot be assigned as gesture keys. While output is active, each recognized pose sends one press-and-release for its mapped key. Configure a different camera, thresholds, or mappings in `config.json`; mappings accept a single printable ASCII character or a named key such as `enter`, `space`, `up`, or `f1`.

The global F8/F12 control presses are not swallowed by the app and can also reach the focused game. Leave those keys unbound in-game.

## Safety and privacy

The preview and pose inference run on the local computer. The app does not save or upload camera frames. MediaPipe's published privacy notice says its Tasks APIs may send performance and usage metrics, but not the input images or video. Keyboard output is disabled until enabled with F8, and F12 pauses it even if the game has focus.

Keyboard input is sent through the operating system; the app does not interact with the game process or bypass anti-cheat. Check the current game rules before using external input, and only enable it where permitted.

## Tests

Run the unit tests without a webcam:

```powershell
uv run python -m unittest discover -s tests -v
```

The tests cover pose classification, stability/cooldown behavior, configuration validation, and keyboard press/release cleanup. Camera access and real keyboard delivery still require a manual test on the target computer.
