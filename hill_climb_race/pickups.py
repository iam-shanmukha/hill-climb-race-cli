"""Deterministic placement of coins and fuel cans along an endless stage."""

import math
import random
from dataclasses import dataclass

CHUNK = 38.0
FIRST_CHUNK = 1
FUEL_GAP_STEP = 14.0
FUEL_REACH = 16.0  # a jump over a can still collects it; missing one ends the run
DENOMINATIONS = ((0, 5), (150, 10), (400, 25), (900, 50), (1800, 100), (3500, 250), (7000, 500))


@dataclass(frozen=True)
class Pickup:
    kind: str  # "coin" or "fuel"
    x: float
    y: float
    value: int = 0


def coin_value(x: float) -> int:
    return [v for start, v in DENOMINATIONS if x >= start][-1]


def coin_chunk(terrain, index: int) -> tuple:
    """One group of coins: hugging the road or arcing over it."""
    rng = random.Random(f"{terrain.stage.seed}:{index}")
    x0 = index * CHUNK + rng.uniform(0, 14)
    count = rng.randint(5, 9)
    arc = rng.uniform(1.0, 2.4) if rng.random() < 0.35 else 0.0
    value = coin_value(x0)
    coins = []
    for i in range(count):
        x = x0 + i * 1.7
        t = i / (count - 1)
        lift = 1.0 + arc * 4 * t * (1 - t)
        bonus = 5 if i == count - 1 and rng.random() < 0.2 else 1
        coins.append(Pickup("coin", x, terrain.height(x) + lift, value * bonus))
    return tuple(coins)


def fuel_position(stage, n: int) -> float:
    """Distance of the n-th can; the gaps widen up to the stage's maximum."""
    widening = max(0, int((stage.fuel_gap_max - stage.fuel_gap) / FUEL_GAP_STEP))
    k = min(n, widening)
    x = (n + 1) * stage.fuel_gap + FUEL_GAP_STEP * k * (k + 1) / 2
    return x + (n - k) * widening * FUEL_GAP_STEP


class PickupField:
    """Tracks what is lying on the road ahead and hands out what is touched."""

    def __init__(self, terrain):
        self.terrain = terrain
        self.items = ()
        self._next_chunk = FIRST_CHUNK
        self._next_fuel = 0

    def update(self, car_x: float, ahead: float = 120.0) -> None:
        fresh = []
        while self._next_chunk * CHUNK < car_x + ahead:
            fresh.extend(coin_chunk(self.terrain, self._next_chunk))
            self._next_chunk += 1
        while (x := fuel_position(self.terrain.stage, self._next_fuel)) < car_x + ahead:
            fresh.append(Pickup("fuel", x, self.terrain.height(x) + 1.0))
            self._next_fuel += 1
        if fresh:
            kept = tuple(p for p in self.items if p.x > car_x - 90)
            self.items = kept + tuple(fresh)

    def collect(self, x: float, y: float, reach: float) -> tuple:
        got = tuple(p for p in self.items if abs(p.x - x) < reach
                    and abs(p.y - y) < (FUEL_REACH if p.kind == "fuel" else reach)
                    and (p.kind == "fuel" or math.hypot(p.x - x, p.y - y) < reach))
        if got:
            self.items = tuple(p for p in self.items if p not in got)
        return got
