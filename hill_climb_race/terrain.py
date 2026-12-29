"""Endless, deterministic terrain built from layered 1-D noise."""

import math

DX = 0.25  # metres between height samples
X_START = -40.0
WALL_X = -9.0  # left of this the ground rises so you cannot leave the map
WALL_SLOPE = 1.6
FLAT_UNTIL = 14.0
FIRST_KICKER = 34.0
EASY_KICKERS = 4
KICKER_DROP = 0.45  # the back of a kicker is this share of its run-up


def lattice(i: int, seed: int) -> float:
    """Pseudo-random value in [-1, 1] for an integer position."""
    n = (i * 374761393 + seed * 668265263) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF) / 32767.5 - 1.0


def noise(x: float, seed: int) -> float:
    i = math.floor(x)
    f = x - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    a = lattice(i, seed)
    return a + (lattice(i + 1, seed) - a) * f


class Terrain:
    """Heights are generated lazily as the car advances, so there is no end."""

    def __init__(self, stage):
        self.stage = stage
        self._heights = []
        self._prev_raw = 0.0
        self._extend(400)

    def _raw(self, x: float) -> float:
        if x <= FLAT_UNTIL:
            return 0.0
        d = x - FLAT_UNTIL
        difficulty = 1.0 + self.stage.growth * (d / 1000.0) ** 0.7
        total = 0.0
        for n, layer in enumerate(self.stage.layers):
            if d <= layer.start:
                continue
            ramp = min(1.0, (d - layer.start) / layer.ramp)
            total += layer.amplitude * ramp * noise(
                x / layer.wavelength, self.stage.seed + n * 101)
        return total * difficulty + self._kicker(x, difficulty)

    def _kicker(self, x: float, difficulty: float) -> float:
        """Take-off ramps: a curved run-up ending in a sharp lip, then a drop."""
        k = self.stage.kicker
        n = math.floor((x - FIRST_KICKER) / k.gap)
        if n < 0:
            return 0.0
        size = 1.0 + 0.3 * lattice(n, self.stage.seed + 700)
        slack = k.gap - k.length * (1.0 + KICKER_DROP)
        shift = slack * (lattice(n, self.stage.seed + 701) + 1.0) / 2.0
        t = (x - FIRST_KICKER - n * k.gap - shift) / k.length
        easing = min(1.0, 0.6 + 0.4 * n / EASY_KICKERS)  # gentle first jumps
        height = k.height * size * easing * min(1.6, difficulty)
        if 0.0 < t <= 1.0:
            return height * t * t
        if 1.0 < t < 1.0 + KICKER_DROP:
            return height * (0.5 + 0.5 * math.cos(math.pi * (t - 1.0) / KICKER_DROP))
        return 0.0

    def _extend(self, count: int) -> None:
        heights = self._heights
        limit = self.stage.max_slope
        for _ in range(count):
            x = X_START + len(heights) * DX
            if x <= WALL_X:
                heights.append((WALL_X - x) * WALL_SLOPE)
                continue
            raw = self._raw(x)
            slope = (raw - self._prev_raw) / DX
            self._prev_raw = raw
            # tanh keeps every hill below the stage's steepest allowed slope
            heights.append(heights[-1] + DX * limit * math.tanh(slope / limit))

    def sample(self, i: int) -> float:
        """Height of sample i (clamped on the left, generated on the right)."""
        if i < 0:
            i = 0
        if i >= len(self._heights):
            self._extend(i - len(self._heights) + 400)
        return self._heights[i]

    def height(self, x: float) -> float:
        p = (x - X_START) / DX
        i = math.floor(p)
        a = self.sample(i)
        return a + (self.sample(i + 1) - a) * (p - i)

    def slope(self, x: float) -> float:
        i = math.floor((x - X_START) / DX)
        return (self.sample(i + 1) - self.sample(i)) / DX

    def normal(self, x: float):
        s = self.slope(x)
        k = 1.0 / math.sqrt(1.0 + s * s)
        return -s * k, k

    def circle_contact(self, x: float, y: float, r: float):
        """Deepest contact of a circle: (nx, ny, penetration), or None."""
        lo = math.floor((x - r - X_START) / DX)
        hi = math.floor((x + r - X_START) / DX)
        hs = [self.sample(i) for i in range(lo, hi + 2)]
        if y - r > max(hs):
            return None
        ground = self.height(x)
        if y <= ground:  # centre is underground: push out along the surface normal
            nx, ny = self.normal(x)
            return nx, ny, r + (ground - y) * ny
        best = None
        best_d2 = r * r
        for k in range(len(hs) - 1):
            ax = X_START + (lo + k) * DX
            ay = hs[k]
            ey = hs[k + 1] - ay
            t = ((x - ax) * DX + (y - ay) * ey) / (DX * DX + ey * ey)
            t = 0.0 if t < 0 else 1.0 if t > 1 else t
            dx = x - ax - t * DX
            dy = y - ay - t * ey
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2 = d2
                best = (dx, dy)
        if best is None:
            return None
        d = math.sqrt(best_d2) or 1e-9
        return best[0] / d, best[1] / d, r - d
