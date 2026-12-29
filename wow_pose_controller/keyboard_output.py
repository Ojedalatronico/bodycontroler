from typing import Protocol

from pynput.keyboard import Controller, Key, KeyCode

RESERVED_KEYS = frozenset({"f8", "f12"})

KEY_ALIASES: dict[str, Key | KeyCode] = {
    "space": Key.space,
    "enter": Key.enter,
    "tab": Key.tab,
    "backspace": Key.backspace,
    "delete": Key.delete,
    "home": Key.home,
    "end": Key.end,
    "page_up": Key.page_up,
    "page_down": Key.page_down,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "f1": Key.f1,
    "f2": Key.f2,
    "f3": Key.f3,
    "f4": Key.f4,
    "f5": Key.f5,
    "f6": Key.f6,
    "f7": Key.f7,
    "f9": Key.f9,
    "f10": Key.f10,
    "f11": Key.f11,
}


class KeyboardBackend(Protocol):
    def press(self, key: Key | KeyCode) -> None: ...

    def release(self, key: Key | KeyCode) -> None: ...


def resolve_key(key_name: str) -> Key | KeyCode:
    normalized = key_name.casefold()
    if normalized in RESERVED_KEYS:
        raise ValueError(f"{normalized.upper()} is reserved as an application control.")
    if len(key_name) == 1 and key_name.isascii() and key_name.isprintable() and not key_name.isspace():
        return KeyCode.from_char(key_name)
    try:
        return KEY_ALIASES[normalized]
    except KeyError as error:
        supported = "printable ASCII characters, named navigation keys, and F1-F7/F9-F11"
        raise ValueError(f"Unsupported key {key_name!r}; use {supported}.") from error


class KeyboardOutput:
    def __init__(self, controller: KeyboardBackend | None = None) -> None:
        self._controller = controller if controller is not None else Controller()
        self._held: set[Key | KeyCode] = set()

    def tap(self, key: Key | KeyCode) -> None:
        self._controller.press(key)
        self._held.add(key)
        self._controller.release(key)
        self._held.remove(key)

    def release_all(self) -> None:
        for key in tuple(self._held):
            self._controller.release(key)
            self._held.remove(key)
