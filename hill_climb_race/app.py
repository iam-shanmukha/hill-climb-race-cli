"""Main loop: terminal setup, timing and screen switching."""

import argparse
import os
import signal
import sys
import time

from . import __version__, save
from .canvas import Canvas
from .keys import Keyboard
from .screens import CREATIVE_RULES, Title
from .stages import STAGES
from .vehicles import VEHICLES

MIN_COLS, MIN_ROWS = 80, 20
MAX_COLS, MAX_ROWS = 260, 75  # larger terminals keep the picture in this area
MAX_STEP = 0.1  # seconds; after a stall the game slows instead of leaping


class Game:
    """State shared by all screens."""

    def __init__(self, path, canvas, key_method=lambda: "none"):
        self.path = path
        self.notice = ""  # a problem the player should know about
        self.profile = save.load(path, self._warn)
        self.canvas = canvas
        self.key_method = key_method
        self.rules = CREATIVE_RULES
        self.creative_pick = (STAGES[0], VEHICLES[0])

    def _warn(self, message: str) -> None:
        self.notice = message

    def save(self, profile) -> None:
        if profile == self.profile:
            return
        self.profile = profile
        try:
            save.store(profile, self.path)
            self.notice = ""
        except OSError as error:  # keep playing, but say so
            self.notice = f"Progress is NOT being saved: {error.strerror}"


def supports_truecolor() -> bool:
    return os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit")


def write_all(fd: int, text: str) -> None:
    data = memoryview(text.encode())
    while data:
        data = data[os.write(fd, data):]


class Loop:
    def __init__(self, path, keyboard, fd_out):
        self.keyboard, self.fd = keyboard, fd_out
        self.size = None
        self.game = Game(path, self._canvas(), lambda: keyboard.state.method)
        self.screen = Title(self.game)

    def _canvas(self):
        cols, rows = os.get_terminal_size(self.fd)
        self.size = (cols, rows)
        self.too_small = cols < MIN_COLS or rows < MIN_ROWS
        write_all(self.fd, "\x1b[0m\x1b[2J")
        return Canvas(max(MIN_COLS, min(cols, MAX_COLS)), max(MIN_ROWS, min(rows, MAX_ROWS)),
                      supports_truecolor())

    def run(self) -> None:
        last = time.monotonic()
        try:
            while self.screen is not None:
                now = time.monotonic()
                self._tick(min(MAX_STEP, now - last))
                last = now
                spare = 1.0 / self.game.profile.fps - (time.monotonic() - now)
                if spare > 0:
                    time.sleep(spare)
        finally:
            if hasattr(self.screen, "leave"):
                self.screen.leave()  # coins survive Ctrl-C and closed windows

    def _tick(self, dt):
        if tuple(os.get_terminal_size(self.fd)) != self.size:
            self.game.canvas = self._canvas()
        self.keyboard.state.latch = self.game.profile.latch
        keys = self.keyboard.poll()
        if "ctrl-c" in keys:
            raise KeyboardInterrupt
        if self.too_small:
            self.screen.key("focus-out")  # nothing to see, so pause the race
            self._ask_for_space()
            return
        for key in keys:
            before = self.screen
            self.screen = before.key(key)
            if self.screen is None:
                return
            if self.screen is not before:
                self.keyboard.state.clear()
        self.screen = self.screen.update(dt, self.keyboard.held())
        self._draw()

    def _ask_for_space(self):
        cols, rows = self.size
        write_all(self.fd, f"\x1b[H\x1b[2JNeed {MIN_COLS}x{MIN_ROWS}, have {cols}x{rows}."
                           " Please enlarge the window (Ctrl-C quits).")
        time.sleep(0.1)

    def _draw(self):
        self.screen.draw(self.game.canvas)
        write_all(self.fd, self.game.canvas.frame())


def _terminate(signum, frame):
    raise SystemExit(128 + signum)


def main() -> int:
    parser = argparse.ArgumentParser(prog="hillclimb", description="Hill climb racing in "
                                     "your terminal. Arrow keys or WASD to drive.")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--save", type=save.Path, default=save.default_path(),
                        help="save file (default: %(default)s)")
    args = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("hillclimb needs an interactive terminal.", file=sys.stderr)
        return 2
    try:
        claim = save.lock(args.save)
    except OSError as error:
        print(f"Cannot use the save folder {args.save.parent}: {error.strerror}", file=sys.stderr)
        return 1
    if claim is None:
        print("Hill Climb is already running in another terminal.", file=sys.stderr)
        return 1
    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGHUP, _terminate)
    try:
        with Keyboard(sys.stdin.fileno(), sys.stdout.fileno()) as keyboard:
            Loop(args.save, keyboard, sys.stdout.fileno()).run()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        claim.close()
    return 0
