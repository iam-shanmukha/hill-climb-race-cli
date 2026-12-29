"""What the agent sees and how it decides, for the real Python game.

`observe` must stay in step with `observe` in sim.c (rl/tests checks it).
"""

import math
from dataclasses import replace

import numpy as np

from hill_climb_race.stages import STAGES

OFFSETS = (-4, -2, -1, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12,
           14, 17, 20, 24, 28, 33, 38, 44, 50, 58, 66, 75)
COINS = 4
SIZE = 58
DECISION = 4 / 60  # seconds each action is held
PEDALS = ((False, False), (True, False), (False, True))  # coast, gas, brake


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _wheel(car, w, sin, cos):
    rx, ry = w.x - car.x, w.y - car.y
    return [float(w.grounded), _clamp(w.spin * w.r / 15, -3, 3),
            (-rx * sin + ry * cos - w.ay) / car.spec.travel]


def _coins(run):
    car, out = run.car, []
    ahead = [p for p in run.field.items if p.kind == "coin" and p.x >= car.x - 1.0][:COINS]
    for p in ahead:
        dx = p.x - car.x
        out += [min(dx, 60) / 20, (p.y - car.y) / (dx + 2) if dx < 60 else 0.0]
    return out + [3.0, 0.0] * (COINS - len(ahead))


def observe(run, kit=(0, 0, 0, 0)) -> np.ndarray:
    """kit: upgrade levels (engine, suspension, tyres, special) of the car in this run."""
    car, height = run.car, run.terrain.height
    here, sin, cos = height(car.x), math.sin(car.angle), math.cos(car.angle)
    up, air = car.y - here, run._air_time
    can = next(p.x for p in run.field.items if p.kind == "fuel" and p.x >= car.x - 1.9) - car.x \
        if any(p.kind == "fuel" and p.x >= car.x - 1.9 for p in run.field.items) \
        else _next_can(run) - car.x
    return np.array([
        *((height(car.x + o) - here) / (abs(o) + 1) for o in OFFSETS),
        min(up, 3) / 1.5, math.tanh(up / 10), car.vx / 15, car.vy / 10,
        sin, cos, car.omega / 4,
        _clamp((car.angle - run._air_start) / math.pi, -4, 4) if air else 0.0,
        min(air, 4) / 2, float(car.hull_contact),
        *_wheel(car, car.wheels[0], sin, cos), *_wheel(car, car.wheels[-1], sin, cos),
        run.fuel / run.spec.fuel, float(run.fuel <= 0),
        can / 300, min(can / max(run.fuel, 1), 45) / 15,
        _clamp(math.log(1 + max(car.x, 0) / 500), 0, 5),
        *_coins(run), *(level / 10 for level in kit)], dtype=np.float32)


def _next_can(run) -> float:
    """The next can when it is still beyond the part of the road laid out so far."""
    from hill_climb_race.pickups import fuel_position
    return fuel_position(run.stage, run.field._next_fuel)


def countryside(seed=None):
    """The real stage, or one with the same kind of hills in other places."""
    return STAGES[0] if seed is None else replace(STAGES[0], seed=seed)


def parse_kit(text: str) -> tuple:
    """"9,4,7,12" -> upgrade levels for engine, suspension, tyres and 4WD."""
    kit = tuple(int(v) for v in text.split(","))
    if len(kit) != 4 or min(kit) < 0:
        raise ValueError("a kit is four levels, such as 9,4,7,12")
    return kit


class Policy:
    """The trained network, run with plain numpy."""

    def __init__(self, path):
        with np.load(path) as data:
            self.layers = [(data[f"w{n}"], data[f"b{n}"]) for n in range(len(data.files) // 2)]

    def __call__(self, obs) -> int:
        obs = obs[:self.layers[0][0].shape[1]]  # older models do not see the upgrades
        *hidden, (w, b) = self.layers
        for hw, hb in hidden:
            obs = np.tanh(hw @ obs + hb)
        return int(np.argmax(w @ obs + b))


class Driver:
    """Presses the pedals: a new decision every DECISION seconds of game time."""

    def __init__(self, policy, kit=(0, 0, 0, 0)):
        self.kit = kit
        self.policy, self.run, self.wait, self.pedals = policy, None, 0.0, PEDALS[0]

    def __call__(self, run, dt: float):
        if run is not self.run:
            self.run, self.wait = run, 0.0
        if self.wait <= 1e-9:
            self.pedals = PEDALS[self.policy(observe(run, self.kit))]
            self.wait += DECISION
        self.wait -= dt
        return self.pedals
