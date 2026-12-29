import unittest

from pynput.keyboard import Key, KeyCode

from wow_pose_controller.keyboard_output import KeyboardOutput, resolve_key


class FakeKeyboard:
    def __init__(self, fail_release_once: bool = False) -> None:
        self.events: list[tuple[str, object]] = []
        self.fail_release_once = fail_release_once

    def press(self, key: object) -> None:
        self.events.append(("press", key))

    def release(self, key: object) -> None:
        self.events.append(("release", key))
        if self.fail_release_once:
            self.fail_release_once = False
            raise RuntimeError("release failed")


class KeyboardOutputTests(unittest.TestCase):
    def test_resolves_character_and_named_keys(self) -> None:
        self.assertEqual(resolve_key("1"), KeyCode.from_char("1"))
        self.assertEqual(resolve_key("enter"), Key.enter)

    def test_releases_pressed_key_after_tap(self) -> None:
        keyboard = FakeKeyboard()
        output = KeyboardOutput(keyboard)
        output.tap(Key.f1)

        self.assertEqual(
            keyboard.events,
            [("press", Key.f1), ("release", Key.f1)],
        )

    def test_retries_release_during_cleanup_after_failure(self) -> None:
        keyboard = FakeKeyboard(fail_release_once=True)
        output = KeyboardOutput(keyboard)

        with self.assertRaisesRegex(RuntimeError, "release failed"):
            output.tap(Key.f1)
        output.release_all()

        self.assertEqual(
            keyboard.events,
            [
                ("press", Key.f1),
                ("release", Key.f1),
                ("release", Key.f1),
            ],
        )


if __name__ == "__main__":
    unittest.main()
