"""One attempt at a stage: rules, scoring, fuel and phases."""

import math
from dataclasses import dataclass

from .physics import DT, Car
from .pickups import PickupField
from .terrain import Terrain
from .vehicles import build_spec

FLIP_BONUS = 1000
AIR_TIME_MIN = 0.9
AIR_TIME_BONUS = 60
PHASE_BONUS = 250
REPEAT_SHARE = 0.25  # phases already reached in earlier runs pay less
IDLE_BURN = 0.8
CRASH_LINGER = 1.6
EMPTY_LINGER = 2.5  # seconds without getting further on an empty tank
LOW_FUEL = 0.25
RIGHTING_DELAY = 1.2  # seconds on the roof before creative puts the car back


@dataclass(frozen=True)
class Rules:
    """Sandbox switches. Career runs always use the defaults."""
    gravity: float = 1.0
    grip: float = 1.0
    power: float = 1.0
    endless_fuel: bool = False
    unbreakable: bool = False
    career: bool = True


@dataclass(frozen=True)
class Popup:
    text: str
    color: str
    ttl: float


def phase_start(phase: int) -> float:
    """Distance where a 1-based phase begins: 0, 100, 250, 450, 700, ..."""
    n = phase - 1
    return 50.0 * n + 25.0 * n * (n + 1)


def phase_at(distance: float) -> int:
    phase = 1
    while distance >= phase_start(phase + 1):
        phase += 1
    return phase


class Run:
    def __init__(self, stage, vehicle, levels, best: float = 0.0, rules: Rules = Rules()):
        self.stage, self.rules = stage, rules
        self.best = best
        self._best_phase = phase_at(best)
        self.terrain = Terrain(stage)
        self._fit(vehicle, levels, 0.0)
        self.field = PickupField(self.terrain)
        self.field.update(0.0)
        self.fuel = self.spec.fuel
        self.time = 0.0
        self.distance = 0.0
        self.phase = 1
        self.earned = {"Coins": 0, "Phases": 0, "Air time": 0, "Flips": 0}
        self.flips = 0
        self.best_air = 0.0
        self.popups = ()
        self.over = None  # None, "crash" or "fuel"
        self.finished = False
        self._linger = 0.0
        self._empty_for = 0.0
        self._empty_mark = 0.0
        self._air_time = 0.0
        self._air_start = 0.0
        self._flips_paid = 0
        self._debt = 0.0
        self._low_warned = False
        self._roof_time = 0.0

    def _fit(self, vehicle, levels, x):
        gravity = self.stage.gravity * self.rules.gravity
        self.vehicle = vehicle
        self.spec = build_spec(vehicle, levels, gravity, self.rules.power,
                               self.rules.grip * self.stage.grip)
        self.car = Car(self.spec, self.terrain, gravity, x)

    def swap_vehicle(self, vehicle, levels) -> None:
        """Change cars on the spot (creative mode)."""
        self._fit(vehicle, levels, self.car.x)
        self._air_time = 0.0
        self.fuel = self.spec.fuel

    def place(self, x: float) -> None:
        """Set the car upright at x; a jump in progress no longer counts."""
        self.car.place(x)
        self._air_time = 0.0

    @property
    def coins(self) -> int:
        return sum(self.earned.values())

    @property
    def record(self) -> bool:
        return int(self.distance) > self.best

    def update(self, dt: float, gas: bool, brake: bool) -> None:
        """Advance by dt seconds of real time."""
        if self.finished:
            return
        self.time += dt
        self.popups = tuple(Popup(p.text, p.color, p.ttl - dt)
                            for p in self.popups if p.ttl > dt)
        if self.over or self.fuel <= 0:
            gas = brake = False
        self._debt += dt
        while self._debt >= DT:
            self._debt -= DT
            self.car.step(gas, brake)
            if self.car.head_hit and not self.rules.unbreakable and not self.over:
                self._end("crash", "NECK BROKEN!")
                gas = brake = False
        if not self.over:
            self._progress(dt, gas)
        else:
            self._linger -= dt
            self.finished = self._linger <= 0

    def _progress(self, dt, gas):
        self._burn(dt, gas)
        self._right_car(dt)
        self._collect()
        self._tricks(dt)
        self.distance = max(self.distance, self.car.x)
        while self.distance >= phase_start(self.phase + 1):
            self.phase += 1
            self._phase_reached()

    def _right_car(self, dt):
        """With an unbreakable neck, a car left on its roof is set upright."""
        car = self.car
        if not self.rules.unbreakable or math.cos(car.angle) > 0.3:
            self._roof_time = 0.0
        elif car.hull_contact or car.head_hit:
            self._roof_time += dt
            if self._roof_time > RIGHTING_DELAY:
                self._roof_time = 0.0
                self.place(car.x)
                self._popup("BACK ON WHEELS", "good")

    def _end(self, why, message):
        self.over = why
        self._linger = CRASH_LINGER if why == "crash" else 0.4
        self._popup(message, "bad", 3.0)

    def _popup(self, text, color, ttl=1.8):
        self.popups = (self.popups + (Popup(text, color, ttl),))[-4:]

    def _earn(self, source, amount):
        self.earned = {**self.earned, source: self.earned[source] + int(amount)}

    def _reward(self, source, amount, label, color, ttl=1.8):
        """Pay and announce it. Creative has no coins, so no amount is shown."""
        self._earn(source, amount)
        text = f"{label}  +{int(amount):,}" if self.rules.career else label
        self._popup(text, color, ttl)

    def _burn(self, dt, gas):
        if self.rules.endless_fuel:
            return
        self.fuel = max(0.0, self.fuel - dt * (1.0 if gas else IDLE_BURN))
        low = self.fuel < self.spec.fuel * LOW_FUEL
        if low and not self._low_warned:
            self._popup("LOW FUEL", "bad")
        self._low_warned = low
        if self.fuel > 0 or self.car.x > self._empty_mark + 0.3:
            # coasting onwards is fine, rocking about in a valley is not
            self._empty_for = 0.0
            self._empty_mark = max(self.car.x, self.distance)
        elif not self.car.airborne:
            self._empty_for += dt
            if self._empty_for > EMPTY_LINGER:
                self._end("fuel", "OUT OF FUEL")

    def _collect(self):
        self.field.update(self.car.x)
        for item in self.field.collect(self.car.x, self.car.y, 1.9):
            if item.kind == "fuel":
                self.fuel = self.spec.fuel
                self._popup("FUEL!", "good")
            else:
                self._earn("Coins", item.value * self.stage.coin_factor)

    def _phase_reached(self):
        bonus = PHASE_BONUS * (self.phase - 1) * self.stage.coin_factor
        if self.phase <= self._best_phase:
            bonus *= REPEAT_SHARE
        self._reward("Phases", bonus, f"PHASE {self.phase}", "gold", 2.6)

    def _tricks(self, dt):
        car = self.car
        if car.airborne:
            if self._air_time == 0.0:
                self._air_start = car.angle
                self._flips_paid = 0
            self._air_time += dt
            turned = car.angle - self._air_start
            # 330 degrees counts, since you land leaning into the flip
            flips = int((abs(turned) + math.radians(30)) / math.tau)
            if flips > self._flips_paid:
                self._flips_paid = flips
                self.flips += 1
                name = "BACKFLIP" if turned > 0 else "FRONTFLIP"
                self._reward("Flips", FLIP_BONUS, name, "gold")
        elif self._air_time:
            air, self._air_time = self._air_time, 0.0
            self.best_air = max(self.best_air, air)
            if air >= AIR_TIME_MIN:
                bonus = AIR_TIME_BONUS * air * air * self.stage.coin_factor
                self._reward("Air time", bonus, f"AIR {air:.1f}s", "good")


def autopilot(run: Run):
    """A decent driver, used by the title screen demo and the balance tests."""
    car = run.car
    ahead = max(1.5, car.vx * 0.7)
    road = math.atan((run.terrain.height(car.x + ahead) - run.terrain.height(car.x - 1))
                     / (ahead + 1))
    lean = (car.angle - road + math.pi) % math.tau - math.pi
    if car.airborne:
        steer = lean + car.omega * 0.35
        return steer < -0.12, steer > 0.12
    if lean + car.omega * 0.25 > 0.5:
        return False, car.vx > 3
    return car.vx < 17, car.vx > 22
