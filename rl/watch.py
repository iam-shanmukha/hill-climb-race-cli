"""Watch the agent play in the real game: python -m rl.watch

Loads the newest weights before every race, so leave it open during training to
see the agent improve. Your save file is never touched.

Keys: R restart, P pause, F fast-forward (1x, 2x, 4x), A agent / built-in
autopilot, Q or Ctrl-C quit.
"""

import argparse
import dataclasses
import sys
import tempfile
import time
from pathlib import Path

from hill_climb_race import colors as C
from hill_climb_race.app import Loop
from hill_climb_race.keys import Keyboard
from hill_climb_race.run import autopilot
from hill_climb_race.screens import Race
from hill_climb_race.vehicles import PARTS, VEHICLES

from .features import Driver, Policy, countryside, parse_kit

HERE = Path(__file__).parent
FRAME = 1 / 60
SPEEDS = (1, 2, 4)
PAUSE = 4.0  # seconds the result stays up before the next race


def newest_model() -> Path:
    found = sorted((HERE / "runs").glob("*/latest.npz"), key=lambda p: p.stat().st_mtime)
    if found and time.time() - found[-1].stat().st_mtime < 120:
        return found[-1]  # training is running
    shipped = HERE / "model.npz"
    if shipped.exists():
        return shipped
    if found:
        return found[-1]
    sys.exit("No trained model yet. Run: python -m rl.train")


class Show(Race):
    """A normal survival race with the agent on the pedals."""

    def __init__(self, game, model, kit, stage):
        self.kit = kit
        game.profile = dataclasses.replace(
            game.profile, upgrades={VEHICLES[0].key: dict(zip(PARTS, kit))})
        self.model, self.speed, self.use_autopilot = model, 0, False
        self.races, self.top = 0, 0
        super().__init__(game, stage, VEHICLES[0], False)

    def _start(self):
        super()._start()
        path = self.model or newest_model()
        self.source = f"{path.parent.name}/{path.name}"
        self.driver = Driver(Policy(path), self.kit)
        self.waited = 0.0

    def bank(self):
        """Every race counts as a first race on a new save, so pay is comparable."""
        if not self.banked:
            self.races, self.top = self.races + 1, max(self.top, self.run.coins)
        self.banked = True

    def key(self, key):
        if key in ("q", "esc"):
            return None
        if key == "f":
            self.speed = (self.speed + 1) % len(SPEEDS)
        elif key == "a":
            self.use_autopilot = not self.use_autopilot
            self._start()
        elif key != "focus-out":  # keep playing while another window is active
            return super().key(key)
        return self

    def update(self, dt, held):
        if self.paused:
            return self
        if self.run.finished:
            self.waited += dt
            if self.waited > PAUSE:
                self._start()
            return self
        for _ in range(SPEEDS[self.speed]):
            self.gas, self.brake = (autopilot(self.run) if self.use_autopilot
                                    else self.driver(self.run, dt))
            self.run.update(dt, self.gas, self.brake)
            self.scene.update(dt)
        if self.run.finished:
            self.bank()
        return self

    def draw(self, cv):
        super().draw(cv)
        who = "AUTOPILOT" if self.use_autopilot else f"AI {self.source}"
        kit = "" if not any(self.kit) else f"  upgrades {'/'.join(map(str, self.kit))}"
        text = (f" {who}{kit}  {SPEEDS[self.speed]}x  race {self.races + 1}  best {self.top:,}"
                f"  {self.run.time:.0f}s ")
        cv.text(1, 2, text, C.INDEX["accent"], C.INDEX["panel"])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, help="weights to use (default: the newest)")
    parser.add_argument("--kit", type=parse_kit, default=(0, 0, 0, 0),
                        help="upgrade levels: engine,suspension,tyres,4WD (default: 0,0,0,0)")
    parser.add_argument("--road", type=int, help="drive a random road with this seed, such as "
                        "1000, instead of the real Countryside")
    args = parser.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("The watch mode needs an interactive terminal.")
    if not args.model:
        newest_model()
    with tempfile.TemporaryDirectory() as folder:
        try:
            with Keyboard(sys.stdin.fileno(), sys.stdout.fileno()) as keyboard:
                loop = Loop(Path(folder) / "save.json", keyboard, sys.stdout.fileno())
                loop.screen = Show(loop.game, args.model, args.kit, countryside(args.road))
                loop.run()
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
