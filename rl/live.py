"""Watch learning itself: python -m rl.live

An agent that knows nothing starts driving. Every car on screen is a real
training car: it tries things, crashes, restarts at the start line, and every
64 decisions the network learns from what happened to all of them.

Keys: F faster, S slower, Tab follow one car / the leader, N next car,
P pause, Q or Ctrl-C quit.
"""

import argparse
import math
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from hill_climb_race import colors as C
from hill_climb_race.app import Loop
from hill_climb_race.keys import Keyboard
from hill_climb_race.pickups import PickupField
from hill_climb_race.run import Run, phase_at
from hill_climb_race.scene import Scene
from hill_climb_race.screens import Screen
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import VEHICLES

from .sim import Sim
from .train import WEIGHTS, Net, experience, learn, new_run

I = C.INDEX
RATE = 15  # decisions per second of game time
SPEEDS = (1, 2, 4, 8, 16, 1000)  # the last one: as fast as the computer can
BUDGET = 0.04  # seconds of simulation per picture
LESSON = 64  # decisions between lessons
LONGEST = 3600  # seconds of game time; long enough never to cut off a good race
MOURN = 1.0  # seconds the followed car's wreck stays in view
GHOSTS = 40
BARS = " ▁▂▃▄▅▆▇█"
END = {1: "CRASHED", 2: "OUT OF FUEL", 3: "TIME UP"}


class Learner:
    """Training from scratch, one decision at a time."""

    def __init__(self, cars, threads, seed, resume=None):
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = Net(256).to(self.device)
        if resume:
            self.net.load_state_dict(torch.load(resume, map_location=self.device))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=4e-4, eps=1e-5)
        self.sim = Sim(cars, threads, seed)
        self.obs = self.sim.reset(jitter=True)
        self.now = self.before = self.sim.stats()
        self.rows, self.lessons, self.decisions = [], 0, 0
        self.ends = {1: 0, 2: 0, 3: 0}
        self.lives = np.ones(cars, int)
        self.recent = deque(maxlen=400)  # (distance, coins) of the latest finished lives
        self.curve, self.best = [], 0.0
        self.where = np.zeros(4000, int)  # failures per 10 m of road

    def step(self):
        """Returns the cars that ended: [(car, why, x, y)]."""
        self.before = self.now
        self.obs, row = experience(self.net, self.sim, self.obs, WEIGHTS, self.device,
                                   LONGEST)
        self.now = self.sim.stats()
        self.rows.append(row)
        self.decisions += self.sim.n
        b, over = self.before, []
        for k in np.flatnonzero(self.sim.done):
            why = int(self.sim.done[k])
            self.ends[why] += 1
            self.lives[k] += 1
            self.recent.append((b["distance"][k], b["total"][k]))
            self.where[min(3999, int(max(0.0, b["x"][k]) / 10))] += why != 3
            over.append((int(k), why, b["x"][k], b["y"][k]))
        self.best = max(self.best, self.now["distance"].max())
        if len(self.rows) == LESSON:
            learn(self.net, self.opt, self.rows, self.obs, self.device, 0.005, size=8192)
            self.rows, self.lessons = [], self.lessons + 1
            if self.recent:
                self.curve.append(self.average(0))
        return over

    def average(self, column):
        return sum(r[column] for r in self.recent) / max(1, len(self.recent))

    def save(self):
        """Every session gets its own folder, so none replaces an earlier one."""
        out = new_run(kind="live")
        self.net.save(out / "live.npz")
        torch.save(self.net.state_dict(), out / "live.pt")
        return out


def spark(values, width, top=None):
    """Values squeezed into `width` characters of bar chart."""
    if len(values) == 0:
        return " " * width
    if len(values) > width:
        edges = np.linspace(0, len(values), width + 1).astype(int)
        values = [np.mean(values[a:b]) for a, b in zip(edges, edges[1:])]
    top = max(top or max(values), 1e-9)
    return "".join(BARS[min(8, math.ceil(8 * v / top))] for v in values).ljust(width)


class LiveScreen(Screen):
    def __init__(self, game, learner):
        super().__init__(game)
        self.l, self.speed, self.debt, self.paused = learner, 1, 0.0, False
        self.car, self.leader, self.mourn, self.message = 0, False, 0.0, ""
        self.wrecks = deque(maxlen=60)  # (x, y, why, seconds left)
        # a game run that is only posed for drawing, never simulated
        self.run = Run(STAGES[0], VEHICLES[0], {})
        self.scene = Scene(game.canvas, self.run)

    def key(self, key):
        if key in ("q", "esc"):
            return None
        if key == "f":
            self.speed = min(self.speed + 1, len(SPEEDS) - 1)
        elif key == "s":
            self.speed = max(self.speed - 1, 0)
        elif key == "p":
            self.paused = not self.paused
        elif key == "tab":
            self.leader = not self.leader
            self.mourn = 0.0
        elif key == "n":
            self.car = (self.car + 1) % self.l.sim.n
            self.leader, self.mourn = False, 0.0
        return self

    def update(self, dt, held):
        if self.paused:
            return self
        self.wrecks = deque(((x, y, why, t - dt) for x, y, why, t in self.wrecks if t > dt),
                            maxlen=60)
        self.debt += dt * RATE * SPEEDS[self.speed]
        stop = time.monotonic() + BUDGET
        while self.debt >= 1 and time.monotonic() < stop:
            self.debt -= 1
            for k, why, x, y in self.l.step():
                self.wrecks.append((x, y, why, 1.5))
                if k == self.car and not self.leader and self.mourn <= 0:
                    self._mourn(why, x)
        self.debt = min(self.debt, 1.0)
        self.mourn -= dt
        if self.mourn <= 0:
            self._pose()
        self.scene.update(dt)
        return self

    def _mourn(self, why, x):
        self.mourn = MOURN if SPEEDS[self.speed] <= 8 else 0.4
        self.run.over = "crash" if why == 1 else None
        self.message = f" ✖ {END[why]} at {x:,.0f} m, starting life {self.l.lives[self.car]:,} "

    def _where(self, k):
        """Position between the last two decisions, so slow speeds look smooth."""
        a, b = self.l.before, self.l.now
        t = 1.0 if self.l.sim.done[k] else min(1.0, self.debt)
        return [a[n][k] + (b[n][k] - a[n][k]) * t for n in ("x", "y", "angle")]

    def _pose(self):
        if self.leader:
            self.car = int(self.l.now["x"].argmax())
        run, car = self.run, self.run.car
        run.over = None
        x, y, car.angle = self._where(self.car)
        jumped = abs(x - car.x) > 60
        car.x, car.y, car.vx = x, y, self.l.now["vx"][self.car]
        if jumped:
            run.field = PickupField(run.terrain)
            self.scene.camera.x = None  # cut to the new place instead of flying there
        for w in car.wheels:
            w.x, w.y = car.to_world(w.ax, w.ay)
            w.angle = -x / w.r
        run.field.update(x)
        run.field.collect(x, y, 1.9)
        run.phase = phase_at(max(0.0, x))

    def draw(self, cv):
        if self.scene.canvas is not cv:
            self.scene.resize(cv)
        self.scene.draw()
        self._crowd(cv)
        self._panel(cv)

    def _crowd(self, cv):
        cam = self.scene.camera
        xs = self.l.now["x"]
        near = [k for k in np.flatnonzero((xs > cam.left - 2) & (xs < cam.right + 2))
                if k != self.car][:GHOSTS]
        for k in near:
            x, y, angle = self._where(k)
            c, s = math.cos(angle), math.sin(angle)

            def at(lx, ly):
                return cam.px(x + lx * c - ly * s), cam.py(y + lx * s + ly * c)
            cv.line(*at(-1.5, 0.0), *at(1.5, 0.0), I["accent"], 2)
            cv.line(*at(-0.6, 0.7), *at(-0.4, 0.1), I["white"], 2)
            for wx in (-1.12, 1.12):
                cv.ellipse(*at(wx, -0.55), 0.4 * cam.sx, 0.4 * cam.sy, I["tyre"])
        for x, y, why, _ in self.wrecks:
            col, row = round(cam.px(x)) // 2, round(cam.py(y + 1)) // 2
            if 0 <= col < cv.cols and 6 < row < cv.rows - 4:
                cv.text(col, row, "✖" if why == 1 else "▽", I["bad" if why == 1 else "gold"])

    def _panel(self, cv):
        l, panel = self.l, I["panel"]
        for row in (0, 1, 2, 3, cv.rows - 3, cv.rows - 2, cv.rows - 1):
            cv.text(0, row, " " * cv.cols, I["white"], panel)
        speed = "MAX" if SPEEDS[self.speed] == 1000 else f"{SPEEDS[self.speed]}x"
        cv.text(1, 0, f"LEARNING  {l.sim.n} cars  {speed}{'  PAUSED' if self.paused else ''}",
                I["accent"], panel)
        cv.text(38, 0, f"lesson {l.lessons:,}  driven {l.decisions / RATE / 3600:,.1f} hours",
                I["white"], panel)
        cv.text(1, 1, f"✖ crashed {l.ends[1]:,}", I["bad"], panel)
        cv.text(22, 1, f"▽ out of fuel {l.ends[2]:,}", I["gold"], panel)
        cv.text(45, 1, f"last {len(l.recent)} lives: {l.average(0):,.0f} m, "
                       f"{l.average(1):,.0f} coins", I["good"], panel)
        cv.text(1, 2, "progress ", I["grey"], panel)
        cv.text(10, 2, spark(l.curve, cv.cols - 32), I["good"], panel)
        cv.text(cv.cols - 21, 2, f"farthest {l.best:,.0f} m", I["white"], panel)
        who = "leader" if self.leader else "following"
        cv.text(1, 3, f"{who} car {self.car}, life {l.lives[self.car]:,}, "
                      f"{self.run.car.x:,.0f} m", I["white"], panel)
        if self.mourn > 0:
            cv.center(5, self.message, I["bad"], panel)
        self._road(cv)

    def _road(self, cv):
        """The whole road squeezed into two lines: where cars are, where they fail."""
        l, panel, width = self.l, I["panel"], cv.cols - 11
        length = max(200.0, l.best)
        cars = np.histogram(l.now["x"], width, (0, length))[0]
        bins = (np.arange(4000) * 10 / length * width).astype(int)
        fails = np.bincount(bins[bins < width], l.where[bins < width], width)
        cv.text(1, cv.rows - 3, "cars", I["grey"], panel)
        cv.text(10, cv.rows - 3, spark(np.sqrt(cars), width), I["accent"], panel)
        cv.text(1, cv.rows - 2, "failures", I["grey"], panel)
        cv.text(10, cv.rows - 2, spark(np.sqrt(fails), width), I["bad"], panel)
        cv.text(1, cv.rows - 1, "F faster  S slower  Tab one car/leader  N next car  P pause"
                                "  Q quit", I["dim"], panel)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cars", type=int, default=1024)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=int(time.time()) % 100000)
    p.add_argument("--resume", type=Path, help="continue from a .pt file instead of zero")
    a = p.parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("The live view needs an interactive terminal.")
    print("Preparing the road and the network...", flush=True)
    learner = Learner(a.cars, a.threads, a.seed, a.resume)
    with tempfile.TemporaryDirectory() as folder:
        try:
            with Keyboard(sys.stdin.fileno(), sys.stdout.fileno()) as keyboard:
                loop = Loop(Path(folder) / "save.json", keyboard, sys.stdout.fileno())
                loop.screen = LiveScreen(loop.game, learner)
                loop.run()
        except (KeyboardInterrupt, EOFError):
            pass
    if not learner.lessons:
        print("Stopped before the first lesson, so there was nothing to save.")
        return
    out = learner.save()
    print(f"{learner.lessons} lessons, {sum(learner.ends.values()):,} lives. Saved to {out}\n"
          f"Race it:  python -m rl.watch --model {out / 'live.npz'}\n"
          f"Continue: python -m rl.live --resume {out / 'live.pt'}")


if __name__ == "__main__":
    main()
