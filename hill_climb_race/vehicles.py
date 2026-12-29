"""Vehicle catalogue and how upgrades turn into physics numbers."""

import math
from dataclasses import dataclass

from .physics import CarSpec

COST_GROWTH = 1.42
MAX_LEVEL = 15  # what creative mode hands out; survival can go beyond
PARTS = ("engine", "suspension", "tyres", "special")
PART_NAMES = {"engine": "Engine", "suspension": "Suspension", "tyres": "Tyres"}
PART_HELP = {
    "engine": "More torque and a higher top speed",
    "suspension": "Longer, better damped travel for hard landings",
    "tyres": "More grip on climbs and under braking",
    "4WD": "Sends drive to the front wheels too",
    "Air control": "Rotates faster in the air",
    "Downforce": "Pushes the car down at speed",
    "Fuel tank": "Goes further on every can",
}


@dataclass(frozen=True)
class Vehicle:
    key: str
    name: str
    blurb: str
    cost: int
    upgrade_cost: int
    mass: float
    size: tuple  # box used for rotational inertia
    wheel_mass: float
    wheels: tuple  # (x, y, radius, drive share)
    torque: float
    top_speed: float
    travel: float
    sag: float  # how far the springs settle under the car's weight
    grip: float
    air_control: float
    fuel: float
    special: str
    head: tuple
    hull: tuple
    shapes: tuple  # (colour name, polygon)


VEHICLES = (
    Vehicle("jeep", "Jeep", "Honest all-rounder. Tips if you floor it uphill.",
            0, 700, 10, (3.0, 1.2), 1.0,
            ((-1.12, -0.55, 0.42, 1.0), (1.12, -0.55, 0.42, 0.0)),
            36, 18.5, 0.28, 0.13, 0.95, 2.4, 34, "4WD", (-0.35, 0.92, 0.27),
            ((-1.6, -0.25), (1.65, -0.25), (1.65, 0.22), (-1.6, 0.35), (0.45, 0.8)),
            (("body", ((-1.6, -0.28), (1.65, -0.28), (1.65, 0.2), (0.6, 0.32), (-1.6, 0.36))),
             ("trim", ((0.38, 0.3), (0.56, 0.3), (0.4, 0.85), (0.28, 0.85))),
             ("trim", ((-1.45, 0.3), (-1.3, 0.3), (-1.3, 0.75), (-1.45, 0.75))))),
    Vehicle("bike", "Dirt Bike", "Featherweight. Flips on command, wanted or not.",
            30000, 1400, 5.5, (2.2, 1.1), 0.7,
            ((-0.85, -0.5, 0.46, 1.0), (0.85, -0.5, 0.46, 0.0)),
            21, 21.0, 0.42, 0.16, 1.0, 3.8, 34, "Air control", (-0.12, 1.15, 0.25),
            ((-0.9, -0.05), (0.9, 0.05), (0.7, 0.55), (0.0, -0.4)),
            (("trim", ((-0.45, -0.4), (0.4, -0.4), (0.55, 0.1), (-0.5, 0.1))),
             ("body", ((-1.05, 0.2), (0.65, 0.05), (0.72, 0.4), (-0.95, 0.38))),
             ("trim", ((0.5, 0.0), (0.72, 0.0), (0.62, 0.72), (0.42, 0.72))))),
    Vehicle("monster", "Monster Truck", "Giant tyres and soft springs swallow anything.",
            80000, 2200, 17, (3.2, 1.7), 2.2,
            ((-1.25, -0.85, 0.75, 0.6), (1.25, -0.85, 0.75, 0.4)),
            112, 18.5, 0.5, 0.2, 1.1, 2.4, 34, "Fuel tank", (0.0, 1.0, 0.27),
            ((-1.75, -0.2), (1.75, -0.2), (1.75, 0.35), (-1.75, 0.35), (-0.5, 1.05), (0.5, 1.0)),
            (("body", ((-1.75, -0.22), (1.75, -0.22), (1.75, 0.3), (0.75, 0.42), (-1.75, 0.42))),
             ("trim", ((-0.62, 0.4), (-0.48, 0.4), (-0.48, 1.0), (-0.62, 1.0))),
             ("trim", ((0.5, 0.4), (0.7, 0.4), (0.52, 0.98), (0.4, 0.98))))),
    Vehicle("racer", "Race Car", "Low, wide and very fast. Hates bumps.",
            200000, 3500, 11, (3.6, 0.9), 1.0,
            ((-1.3, -0.32, 0.4, 0.8), (1.35, -0.32, 0.4, 0.2)),
            58, 28.0, 0.18, 0.07, 1.3, 2.4, 36, "Downforce", (-0.3, 0.55, 0.25),
            ((-1.9, -0.2), (2.1, -0.25), (2.1, -0.05), (-1.9, 0.5), (0.3, 0.3)),
            (("body", ((-1.8, -0.28), (2.15, -0.28), (2.1, -0.08), (0.5, 0.2), (-1.8, 0.26))),
             ("trim", ((-1.95, 0.5), (-1.35, 0.5), (-1.35, 0.62), (-1.95, 0.62))),
             ("trim", ((-1.75, 0.2), (-1.6, 0.2), (-1.6, 0.55), (-1.75, 0.55))))),
    Vehicle("tank", "Tank", "Slow, heavy, climbs walls. Nearly impossible to flip.",
            450000, 5000, 30, (3.8, 1.4), 2.0,
            ((-1.5, -0.5, 0.42, 0.25), (-0.5, -0.6, 0.42, 0.25),
             (0.5, -0.6, 0.42, 0.25), (1.5, -0.5, 0.42, 0.25)),
            165, 16.0, 0.26, 0.09, 1.5, 2.2, 40, "Fuel tank", (-0.35, 1.05, 0.25),
            ((-1.95, -0.2), (1.95, -0.2), (1.8, 0.3), (-1.8, 0.3), (0.7, 0.7), (-0.9, 0.7)),
            (("body", ((-1.95, -0.3), (1.95, -0.3), (2.0, 0.05), (1.6, 0.32), (-1.8, 0.32))),
             ("trim", ((-0.95, 0.3), (0.65, 0.3), (0.45, 0.78), (-0.8, 0.78))),
             ("trim", ((0.5, 0.48), (2.3, 0.6), (2.3, 0.74), (0.5, 0.66))))),
)

BY_KEY = {v.key: v for v in VEHICLES}


def upgrade_price(vehicle: Vehicle, level: int) -> int:
    """Price of going from `level` to `level + 1`. There is no top level."""
    price = vehicle.upgrade_cost * COST_GROWTH ** level
    return int(round(price, -2))


MAXED = dict.fromkeys(PARTS, MAX_LEVEL)


def part_label(vehicle: Vehicle, part: str) -> str:
    return PART_NAMES.get(part, vehicle.special)


def gain(level: int, per_level: float) -> float:
    """Upgrade multiplier: strong early levels, never quite stops growing."""
    return 1.0 + per_level * level ** 0.85


def _drive_split(vehicle, level):
    """4WD moves up to half of the torque to the undriven front wheels."""
    front = 0.5 * (1.0 - math.exp(-level / 4.0))
    return tuple((x, y, r, front if x > 0 else 1.0 - front)
                 for x, y, r, _ in vehicle.wheels)


def _tame(torque: float, vehicle: Vehicle, gravity: float) -> float:
    """Soft-limit torque so full gas on flat ground cannot flip the car."""
    mass = vehicle.mass + vehicle.wheel_mass * len(vehicle.wheels)
    rear_x, rear_y, radius, _ = vehicle.wheels[0]
    limit = mass * gravity * -rear_x * radius / (radius - rear_y)
    return torque / (1.0 + (torque / limit) ** 4) ** 0.25


def build_spec(vehicle: Vehicle, levels: dict, gravity: float,
               power: float = 1.0, grip: float = 1.0) -> CarSpec:
    engine, susp = levels.get("engine", 0), levels.get("suspension", 0)
    tyres, special = levels.get("tyres", 0), levels.get("special", 0)
    boost = {vehicle.special: special}
    w, h = vehicle.size
    load = vehicle.mass / len(vehicle.wheels)
    # springs are tuned for the local gravity so the car sits right everywhere
    spring = load * max(gravity, 5.0) / vehicle.sag * gain(susp, 0.03)
    critical = 2.0 * math.sqrt(spring * load)
    wheels = _drive_split(vehicle, special) if "4WD" in boost else vehicle.wheels
    return CarSpec(
        mass=vehicle.mass,
        inertia=vehicle.mass * (w * w + h * h) / 12.0,
        wheel_mass=vehicle.wheel_mass,
        wheels=wheels,
        hull=vehicle.hull,
        head=vehicle.head,
        torque=_tame(vehicle.torque * gain(engine, 0.10), vehicle, gravity) * power,
        top_speed=vehicle.top_speed * gain(engine, 0.05) * math.sqrt(power),
        spring=spring,
        damping=critical * min(0.8, 0.38 + 0.03 * susp),
        travel=vehicle.travel * min(1.6, gain(susp, 0.04)),
        grip=vehicle.grip * gain(tyres, 0.06) * grip,
        air_control=vehicle.air_control * gain(boost.get("Air control", 0), 0.10),
        downforce=0.05 * boost.get("Downforce", 0) ** 0.85,
        fuel=vehicle.fuel * gain(boost.get("Fuel tank", 0), 0.07),
    )
