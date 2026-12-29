# WoW Pose Controller

A Python application idea for mapping body poses detected by a camera to user-selected keyboard actions. This repository currently contains only the `uv` project scaffold; pose detection and keyboard input are not implemented yet.

## Development plan

1. **Define requirements and boundaries**
   - Choose the supported operating system, camera, and a small set of poses and keys for the first prototype.
   - Decide whether mappings are configurable and how users calibrate poses.
   - Check the current World of Warcraft rules and use only permitted, documented input methods. Do not bypass anti-cheat systems or interact with the game process.

2. **Build a camera and pose-detection prototype**
   - Add a camera capture module and select a pose-estimation library after checking its platform support and license.
   - Process frames locally and keep image data in memory; do not save video by default.
   - Show pose landmarks or confidence values so camera setup and lighting issues are easy to diagnose.

3. **Recognize stable gestures**
   - Define each pose using body landmarks, normalized distances, and/or joint angles.
   - Add a short calibration flow, confidence thresholds, and consecutive-frame checks to avoid triggering on a single noisy frame.
   - Add cooldowns and transitions between neutral and active poses to prevent repeated key presses.

4. **Add controlled key mapping**
   - Keep gesture recognition separate from a keyboard-output adapter.
   - Start with a small, explicit mapping from recognized poses to user-selected keys.
   - Require a visible active state, start disabled, and provide an immediate pause/stop control. Release any held key on errors, loss of focus, or shutdown.
   - Enable game use only if it complies with the game's current rules; never implement stealth or anti-cheat evasion.

5. **Test and refine**
   - Unit-test pose classification, thresholds, cooldowns, and key-release behavior without launching the game.
   - Test with sample or live camera frames in a harmless test window before considering any in-game use.
   - Measure false activations and missed gestures, then tune calibration and thresholds.

6. **Package and document**
   - Add only the selected runtime and development dependencies with `uv`.
   - Document camera setup, calibration, mappings, privacy behavior, limitations, and the stop control.
   - Add configuration and packaging only after the prototype requirements are clear.

## Current scaffold

The project was created with `uv`. To run the starter program:

```powershell
uv run main.py
```

No camera, pose-estimation, or keyboard-control dependencies have been added yet.