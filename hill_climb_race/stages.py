"""Stage catalogue: terrain shape, physics and colours."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layer:
    wavelength: float
    amplitude: float
    start: float = 0.0  # metres before this layer appears
    ramp: float = 200.0  # metres to reach full strength


@dataclass(frozen=True)
class Kicker:
    """Repeating take-off ramp."""
    height: float
    length: float
    gap: float


@dataclass(frozen=True)
class Look:
    sky: tuple  # (top rgb, horizon rgb)
    far: tuple
    near: tuple
    top: tuple  # surface strip
    soil: tuple
    deep: tuple
    decor: str
    decor_colors: tuple
    stars: bool = False


@dataclass(frozen=True)
class Stage:
    key: str
    name: str
    blurb: str
    cost: int
    seed: int
    gravity: float
    grip: float
    max_slope: float
    growth: float
    layers: tuple
    kicker: Kicker
    coin_factor: float
    fuel_gap: float  # metres between the first cans
    fuel_gap_max: float
    look: Look


STAGES = (
    Stage("countryside", "Countryside", "Rolling green hills. Learn the pedals here.",
          0, 11, 9.8, 1.0, 0.85, 2.6,
          (Layer(38, 4.2, 0, 110), Layer(15, 0.9, 16, 150), Layer(6, 0.22, 80, 300)),
          Kicker(2.3, 12, 52),
          1.0, 120, 330,
          Look(((70, 150, 235), (190, 225, 250)), (120, 165, 190), (85, 145, 110),
               (95, 200, 70), (130, 88, 52), (98, 64, 40), "tree",
               ((40, 130, 55), (100, 70, 45)))),
    Stage("desert", "Desert", "Long steep dunes and loose sand that eats grip.",
          15000, 23, 9.8, 0.78, 0.85, 1.9,
          (Layer(55, 6.0, 0, 100), Layer(20, 1.4, 24, 150), Layer(5, 0.12, 40, 200)),
          Kicker(2.8, 14, 58),
          1.4, 125, 340,
          Look(((95, 170, 225), (250, 225, 170)), (215, 170, 120), (200, 145, 90),
               (240, 205, 120), (215, 165, 85), (180, 130, 65), "cactus",
               ((60, 140, 70), (45, 110, 55)))),
    Stage("arctic", "Arctic", "Sheet ice and frozen ripples. Go easy on the gas.",
          40000, 37, 9.8, 0.5, 0.7, 1.5,
          (Layer(42, 3.4, 0, 100), Layer(13, 0.7, 12, 125), Layer(4, 0.14, 48, 250)),
          Kicker(2.0, 12, 55),
          1.8, 120, 320,
          Look(((110, 165, 215), (225, 238, 248)), (165, 190, 215), (190, 210, 228),
               (250, 252, 255), (165, 205, 232), (110, 160, 200), "pine",
               ((55, 105, 90), (85, 65, 50)))),
    Stage("moon", "Moon", "Low gravity, craters and enormous jumps.",
          90000, 41, 2.6, 0.95, 0.8, 1.0,
          (Layer(48, 5.5, 0, 80), Layer(17, 2.0, 8, 125), Layer(7, 0.35, 60, 200)),
          Kicker(1.6, 13, 75),
          2.2, 140, 380,
          Look(((6, 7, 18), (24, 26, 48)), (62, 64, 82), (88, 90, 106),
               (205, 206, 214), (138, 139, 150), (98, 99, 112), "rock",
               ((120, 121, 134), (165, 166, 176)), True)),
    Stage("volcano", "Volcano", "Jagged basalt walls. Bring torque and tyres.",
          180000, 59, 9.8, 1.05, 0.95, 1.5,
          (Layer(33, 5.2, 0, 100), Layer(12, 1.5, 8, 125), Layer(4.5, 0.25, 40, 200)),
          Kicker(2.6, 11, 50),
          3.0, 105, 280,
          Look(((40, 14, 24), (205, 82, 36)), (92, 36, 38), (62, 28, 34),
               (255, 122, 32), (66, 48, 50), (42, 30, 34), "rock",
               ((88, 64, 64), (255, 150, 50)))),
    Stage("coaster", "Roller Coaster", "Huge smooth waves built for insane speed.",
          350000, 67, 9.8, 1.3, 0.75, 1.0,
          (Layer(62, 13.0, 0, 125), Layer(28, 3.0, 40, 200)),
          Kicker(4.5, 20, 80),
          3.5, 190, 520,
          Look(((56, 34, 108), (240, 130, 160)), (120, 70, 140), (90, 52, 120),
               (255, 70, 90), (92, 80, 128), (66, 56, 98), "post",
               ((235, 235, 245), (255, 205, 70)))),
    Stage("mars", "Mars", "Weak gravity, red ridges, fuel far apart.",
          700000, 73, 3.7, 0.9, 0.85, 1.0,
          (Layer(58, 8.0, 0, 90), Layer(21, 2.6, 12, 125), Layer(6, 0.3, 40, 200)),
          Kicker(1.9, 13, 68),
          4.5, 160, 430,
          Look(((92, 52, 48), (228, 158, 112)), (168, 92, 66), (146, 72, 52),
               (222, 112, 66), (164, 74, 46), (122, 52, 36), "rock",
               ((130, 62, 44), (190, 104, 70)))),
)

BY_KEY = {s.key: s for s in STAGES}
