"""Keyboard input with real "is this key still held?" tracking.

Plain terminals report presses but never releases. Three strategies, best first:
  1. kitty keyboard protocol: the terminal reports releases itself.
  2. X11: once a key is pressed *in this terminal*, ask the X server whether it
     is still down. Keys typed in other windows are never looked at.
  3. timing: treat a key as held while the terminal keeps auto-repeating it.
"""

import ctypes
import ctypes.util
import os
import re
import select
import termios
import time
import tty

ENTER_MODES = "\x1b[?1049h\x1b[?25l\x1b[?1004h\x1b[>11u\x1b[?u\x1b[2J"
LEAVE_MODES = "\x1b[<u\x1b[?1004l\x1b[?25h\x1b[0m\x1b[?1049l"

FIRST_HOLD = 0.56  # covers the usual 500 ms auto-repeat delay
REPEAT_HOLD = 0.12
TAP_HOLD = 0.05
FIRST_REPEAT = 0.45  # a gap this long, up to FIRST_HOLD, looks like the first repeat
X11_MAX_MISSES = 4

CSI = re.compile(r"\x1b\[([?<>]?)([\d:;]*)([A-Za-z~])")
ARROWS = {"A": "up", "B": "down", "C": "right", "D": "left"}
CODES = {13: "enter", 27: "esc", 9: "tab", 32: "space", 127: "backspace", 57414: "enter"}
CONTROL = {"\r": "enter", "\n": "enter", "\t": "tab", " ": "space",
           "\x7f": "backspace", "\x03": "ctrl-c"}
X_NAMES = {"up": "Up", "down": "Down", "left": "Left", "right": "Right", "space": "space",
           "enter": "Return", "esc": "Escape", "tab": "Tab", "backspace": "BackSpace"}
GAS_KEYS = frozenset(("right", "d", "up", "w"))
BRAKE_KEYS = frozenset(("left", "a", "down", "s"))
PEDALS = GAS_KEYS | BRAKE_KEYS  # also move the cursor, so only these may auto-repeat


class X11Keys:
    def __init__(self):
        name = ctypes.util.find_library("X11")
        if not name:
            raise OSError("libX11 not found")
        lib = ctypes.CDLL(name)
        lib.XOpenDisplay.restype = ctypes.c_void_p
        lib.XStringToKeysym.restype = ctypes.c_ulong
        lib.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        lib.XKeysymToKeycode.restype = ctypes.c_ubyte
        lib.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char * 32]
        self.lib = lib
        self.display = lib.XOpenDisplay(None)
        if not self.display:
            raise OSError("cannot open X display")
        self.codes = {}

    def is_down(self, key: str) -> bool:
        if key not in self.codes:
            sym = self.lib.XStringToKeysym(X_NAMES.get(key, key).encode())
            self.codes[key] = self.lib.XKeysymToKeycode(self.display, sym)
        code = self.codes[key]
        state = (ctypes.c_char * 32)()
        self.lib.XQueryKeymap(self.display, state)
        return bool(code and state.raw[code >> 3] >> (code & 7) & 1)


def open_x11():
    if os.environ.get("WAYLAND_DISPLAY") or not os.environ.get("DISPLAY"):
        return None
    try:
        return X11Keys()
    except (OSError, AttributeError):
        return None


class HeldKeys:
    """Decides which keys are down. Pure logic: time is passed in."""

    def __init__(self, x11=None):
        self.x11 = x11
        self.x11_trusted = False
        self.kitty = False
        self.latch = False
        self._misses = 0
        self._down = {}  # key -> (pressed at, last seen, expires at)
        self._seen = {}  # key -> time of its last press or repeat
        self._physical = frozenset()  # keys X11 has not seen released yet

    @property
    def method(self) -> str:
        if self.latch:
            return "latched"
        if self.kitty:
            return "kitty protocol"
        if self.x11:
            return "X11" if self.x11_trusted else "X11 (unconfirmed)"
        return "key-repeat timing"

    def press(self, key: str, now: float, repeat: bool = False) -> bool:
        """Register a press. Returns True when it is only auto-repeat."""
        repeat = repeat or self._is_repeat(key, now)
        self._seen[key] = now
        self._physical |= {key}
        self._register(key, now, repeat)
        return repeat

    def _is_repeat(self, key, now):
        if self.kitty or key not in self._seen:
            return False
        if self.x11_trusted:
            return key in self._physical
        gap = now - self._seen[key]
        return gap < REPEAT_HOLD or FIRST_REPEAT < gap < FIRST_HOLD

    def _register(self, key, now, repeat):
        if self.latch:
            self._press_latched(key, now, repeat)
        elif self.kitty:
            self._down[key] = (now, now, float("inf"))
        else:
            self._press_plain(key, now)

    def _press_latched(self, key, now, repeat):
        if key not in PEDALS or repeat:
            return
        if key in self._down:
            self._down = {}  # pressing the same pedal again lets go
        else:
            self._down = {key: (now, now, float("inf"))}

    def _press_plain(self, key, now):
        if self.x11 and not self.x11_trusted:
            if self.x11.is_down(key):
                self.x11_trusted = True
            else:
                self._misses += 1
                if self._misses >= X11_MAX_MISSES:
                    self.x11 = None
        old = self._down.get(key)
        if old and now >= old[2] and not self.x11_trusted:
            old = None  # that press ended long ago
        start = old[0] if old else now
        if not self.x11_trusted:
            self._down = {}  # only the newest key auto-repeats
        self._down[key] = (start, now, now + (REPEAT_HOLD if old else FIRST_HOLD))

    def release(self, key: str) -> None:
        if not self.latch:
            self._down.pop(key, None)

    def clear(self) -> None:
        self._down = {}

    def held(self, now: float) -> frozenset:
        if self.x11_trusted:
            self._physical = frozenset(k for k in self._physical if self.x11.is_down(k))
        self._down = {k: v for k, v in self._down.items() if self._still(k, v, now)}
        return frozenset(self._down)

    def _still(self, key, entry, now):
        if self.latch or self.kitty:
            return True
        if self.x11_trusted:
            return now - entry[1] < TAP_HOLD or self.x11.is_down(key)
        return now < entry[2]


def parse(data: str):
    """Split raw input into (event, key): press, repeat, release or kitty."""
    events = []
    i = 0
    while i < len(data):
        m = CSI.match(data, i)
        if m:
            i = m.end()
            event = _parse_csi(*m.groups())
            if event:
                events.append(event)
        elif data[i] == "\x1b" and data[i + 1:i + 2] == "O" and data[i + 2:i + 3] in ARROWS:
            events.append(("press", ARROWS[data[i + 2]]))
            i += 3
        elif data[i] == "\x1b":
            events.append(("press", "esc"))
            i += 1
        else:
            ch = data[i]
            i += 1
            key = CONTROL.get(ch) or (ch.lower() if ch.isprintable() else None)
            if key:
                events.append(("press", key))
    return events


def _parse_csi(prefix, params, final):
    if prefix == "?" and final == "u":
        return "kitty", ""
    if prefix:
        return None
    if final == "O":
        return "press", "focus-out"
    parts = params.split(";")
    mods = parts[1].split(":") if len(parts) > 1 else ["1"]
    kind = {"2": "repeat", "3": "release"}.get(mods[1] if len(mods) > 1 else "", "press")
    if final in ARROWS:
        return kind, ARROWS[final]
    if final != "u":
        return None
    code = int(parts[0].split(":")[0] or 0)
    ctrl = (int(mods[0] or 1) - 1) & 4
    if ctrl and code == ord("c"):
        return "press", "ctrl-c"
    if code in CODES:
        return kind, CODES[code]
    if 32 < code < 127:
        return kind, chr(code).lower()
    return None


class Keyboard:
    """Owns the terminal's raw mode; use as a context manager."""

    def __init__(self, fd_in: int, fd_out: int):
        self.fd_in, self.fd_out = fd_in, fd_out
        self.state = HeldKeys(open_x11())

    def __enter__(self):
        self._saved = termios.tcgetattr(self.fd_in)
        tty.setraw(self.fd_in)
        os.write(self.fd_out, ENTER_MODES.encode())
        return self

    def __exit__(self, *exc):
        os.write(self.fd_out, LEAVE_MODES.encode())
        termios.tcflush(self.fd_in, termios.TCIFLUSH)
        termios.tcsetattr(self.fd_in, termios.TCSADRAIN, self._saved)

    def _read(self) -> str:
        chunks = []
        while select.select([self.fd_in], [], [], 0)[0]:
            chunk = os.read(self.fd_in, 4096)
            if not chunk:
                raise EOFError("terminal closed")
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", "ignore")

    def poll(self):
        """Keys pressed since the last call; only cursor keys auto-repeat."""
        pressed = []
        now = time.monotonic()
        for kind, key in parse(self._read()):
            if kind == "kitty":
                self.state.kitty = True
            elif kind == "release":
                self.state.release(key)
            elif key == "focus-out":
                self.state.clear()
                pressed.append(key)
            else:
                repeat = self.state.press(key, now, kind == "repeat")
                if not repeat or key in PEDALS:
                    pressed.append(key)
        return pressed

    def held(self) -> frozenset:
        return self.state.held(time.monotonic())
