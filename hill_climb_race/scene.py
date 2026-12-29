"""Draws the world: sky, hills, road, pickups and the car."""

import math

from . import colors as C
from .run import phase_at, phase_start
from .terrain import lattice, noise

I = C.INDEX
VIEW_WIDTH = 23.0  # metres visible across a typical terminal
VIEW_HEIGHT = 12.0
RACE_ANCHOR = 0.62  # how far down the screen the car sits
MENU_ANCHOR = 0.8
DECOR_GAP = 9.0
STONE_GAP = 1.3
TINT_SECONDS = 2.0
MAX_DUST = 40


class Camera:
    """World to pixel mapping. Pixels are half as wide as they are tall."""

    def __init__(self, canvas, anchor):
        self.anchor = anchor
        self.x = self.y = None
        self.zoom = 1.0
        self.resize(canvas)

    def resize(self, canvas):
        self.w, self.h = canvas.w, canvas.h
        self.base = max(1.6, min(canvas.cols / VIEW_WIDTH, canvas.h / VIEW_HEIGHT))
        self._scale()

    def _scale(self):
        self.sy = self.base * self.zoom
        self.sx = self.sy * 2.0

    def follow(self, car, dt: float) -> None:
        height = car.y - car.terrain.height(car.x)
        want = max(0.42, 1.0 / (1.0 + max(0.0, height - 3.5) * 0.06 + abs(car.vx) * 0.006))
        self.zoom += (want - self.zoom) * min(1.0, dt * 2.5)
        self._scale()
        tx = car.x + min(6.0, max(-3.0, car.vx * 0.22)) + self.w / self.sx * 0.12
        ty = car.y - min(height * 0.75, self.h / self.sy * 0.4) \
            + (self.anchor - 0.5) * self.h / self.sy
        if self.x is None:
            self.x, self.y = tx, ty
        k = min(1.0, dt * 7.0)
        self.x += (tx - self.x) * k
        self.y += (ty - self.y) * k

    def px(self, x: float) -> float:
        return (x - self.x) * self.sx + self.w / 2

    def py(self, y: float) -> float:
        return self.h / 2 - (y - self.y) * self.sy

    @property
    def left(self) -> float:
        return self.x - self.w / 2 / self.sx

    @property
    def right(self) -> float:
        return self.x + self.w / 2 / self.sx


class Scene:
    def __init__(self, canvas, run, anchor=RACE_ANCHOR):
        self.canvas = canvas
        self.run = run
        self.camera = Camera(canvas, anchor)
        self.camera.follow(run.car, 0.0)
        self._tint = C.TINTS[0]
        self._dust = ()
        self._clock = 0.0

    def resize(self, canvas) -> None:
        self.canvas = canvas
        self.camera.resize(canvas)

    def update(self, dt: float) -> None:
        self._clock += dt
        self.camera.follow(self.run.car, dt)
        target = C.TINTS[(self.run.phase - 1) % len(C.TINTS)]
        step = dt / TINT_SECONDS
        self._tint = tuple(a + max(-step, min(step, b - a))
                           for a, b in zip(self._tint, target))
        self._update_dust(dt)

    def draw(self) -> None:
        # rounding the tint limits full repaints while it fades
        tint = tuple(round(t * 25) / 25 for t in self._tint)
        self.canvas.set_palette(C.build_palette(self.run.stage.look, tint))
        self._sky()
        self._parallax()
        self._decor()
        self._ground()
        self._flags()
        self._pickups()
        for x, y, *_ in self._dust:
            self._dot(x, y, I["dust"])
        draw_car(self.canvas, self.camera, self.run)

    def _sky(self):
        cv = self.canvas
        for i in range(C.SKY_STEPS):
            cv.fill_rows(i * cv.h // C.SKY_STEPS, (i + 1) * cv.h // C.SKY_STEPS, C.SKY0 + i)
        night = (self.run.phase - 1) % len(C.TINTS) == C.NIGHT
        if night or self.run.stage.look.stars:
            for i in range(cv.cols // 2):
                x = int((lattice(i, 5) + 1) / 2 * (cv.w - 1))
                y = int((lattice(i, 6) + 1) / 2 * cv.h * 0.7)
                cv.span(y, x, x + 1, C.STAR)

    def _parallax(self):
        cv, cam = self.canvas, self.camera
        for color, speed, base, amp, wave, seed in (
                (C.FAR, 0.12, 0.50, 0.20, 46.0, 901), (C.NEAR, 0.3, 0.64, 0.14, 26.0, 902)):
            shift = cam.x * speed * 4.0
            step = 54.0 / cv.w
            for px in range(cv.w):
                n = (px * step + shift) / wave * 4.0
                y = base - amp * (noise(n, seed) + 0.35 * noise(n * 2.7, seed + 7)) * 0.7
                cv.column(px, int(y * cv.h), cv.h, color)

    def _ground(self):
        cv, cam, terrain = self.canvas, self.camera, self.run.terrain
        strip = max(1, round(0.32 * cam.sy))
        soil = max(2, round(2.4 * cam.sy))
        for px in range(cv.w):
            x = cam.x + (px + 0.5 - cv.w / 2) / cam.sx
            y = math.floor(cam.py(terrain.height(x)))
            cv.column(px, y, y + strip, C.TOP)
            cv.column(px, y + strip, y + soil, C.SOIL)
            cv.column(px, y + soil, cv.h, C.DEEP)
        self._stones()

    def _stones(self):
        cam, terrain = self.camera, self.run.terrain
        for i in range(math.floor(cam.left / STONE_GAP), math.ceil(cam.right / STONE_GAP)):
            for k in range(8):
                r = lattice(i * 17 + k, 77)
                if r > -0.1:
                    x = (i + r) * STONE_GAP
                    self._dot(x, terrain.height(x) - 0.8 - k * 0.95 - r * 0.5, C.STONE)

    def _dot(self, x, y, color):
        px, py = round(self.camera.px(x)), math.floor(self.camera.py(y))
        self.canvas.span(py, px, px + 2, color)

    def _decor(self):
        cam = self.camera
        for i in range(math.floor(cam.left / DECOR_GAP) - 1, math.ceil(cam.right / DECOR_GAP) + 1):
            r = lattice(i, self.run.stage.seed + 500)
            if r < -0.2:
                continue
            x = (i + r * 0.4) * DECOR_GAP
            draw_decor(self.canvas, cam, self.run.stage.look.decor, x,
                       self.run.terrain.height(x) - 0.15, 0.8 + 0.4 * abs(r))

    def _flags(self):
        cam = self.camera
        first = phase_at(max(0.0, cam.left))
        for phase in range(max(2, first), first + 4):
            x = phase_start(phase)
            if cam.left < x < cam.right:
                self._flag(x, 4.2, "gold", f"PHASE {phase}")
        best = self.run.best
        if best > 5 and cam.left < best < cam.right:
            self._flag(best, 3.0, "accent", "BEST")

    def _flag(self, x, height, color, label):
        cv, cam = self.canvas, self.camera
        ground = self.run.terrain.height(x)
        px, top = round(cam.px(x)), math.floor(cam.py(ground + height))
        cv.rect(px, top, px + 1, math.floor(cam.py(ground)), I["white"])
        cv.rect(px + 1, top, px + 1 + round(1.3 * cam.sx), top + max(2, round(0.8 * cam.sy)),
                I[color])
        cv.text(px // 2 - len(label) // 2 + 1, top // 2 - 1, label, I[color])

    def _pickups(self):
        cv, cam = self.canvas, self.camera
        for p in self.run.field.items:
            if not cam.left - 1 < p.x < cam.right + 1:
                continue
            px, py = cam.px(p.x), cam.py(p.y + 0.08 * math.sin(self._clock * 4 + p.x))
            if p.kind == "coin":
                spin = 0.35 + 0.65 * abs(math.cos(self._clock * 3 + p.x * 0.4))
                r = 0.36 * cam.sy
                cv.ellipse(px, py, 2 * r * spin, r, I["gold"])
                if cam.sy > 3:
                    cv.ellipse(px, py, r * spin, r * 0.5, I["gold2"])
            else:
                w, h = 0.5 * cam.sx, 0.6 * cam.sy
                cv.rect(round(px - w), round(py - h), round(px + w), round(py + h), I["fuel"])
                cv.rect(round(px - w * 0.5), round(py - h) - 1, round(px + w * 0.2),
                        round(py - h), I["white"])
                cv.rect(round(px - w * 0.5), round(py - 1), round(px + w * 0.5),
                        round(py + 1), I["white"])

    def _update_dust(self, dt):
        car = self.run.car
        alive = [(x + vx * dt, y + vy * dt, vx, vy - 3 * dt, ttl - dt)
                 for x, y, vx, vy, ttl in self._dust if ttl > dt]
        for n, w in enumerate(car.wheels):
            slip = w.spin * w.r - car.vx
            if w.grounded and abs(slip) > 2.5 and len(alive) < MAX_DUST:
                r = lattice(int(self._clock * 1000) + n, 3)
                alive.append((w.x, w.y - w.r + 0.1, -math.copysign(1.5 + r, slip),
                              1.6 + r, 0.45 + 0.2 * r))
        self._dust = tuple(alive)


def draw_decor(cv, cam, kind, x, y, size):
    px, py, sx, sy = cam.px(x), cam.py(y), cam.sx * size, cam.sy * size

    def box(x0, y0, x1, y1, color):
        left = round(px + x0 * sx)
        cv.rect(left, round(py - y1 * sy), max(left + 1, round(px + x1 * sx)),
                round(py - y0 * sy), color)
    if kind == "tree":
        box(-0.15, 0, 0.15, 1.6, C.DECOR2)
        cv.ellipse(px, py - 2.4 * sy, 1.1 * sx, 1.2 * sy, C.DECOR1)
    elif kind == "pine":
        box(-0.12, 0, 0.12, 0.8, C.DECOR2)
        for k in range(3):
            half, base = (1.1 - 0.28 * k) * sx, py - (0.6 + 0.8 * k) * sy
            cv.polygon([(px - half, base), (px + half, base), (px, base - 1.3 * sy)], C.DECOR1)
    elif kind == "cactus":
        box(-0.2, 0, 0.2, 2.3, C.DECOR1)
        box(-0.8, 0.9, 0.0, 1.2, C.DECOR2)
        box(-0.8, 0.9, -0.55, 1.8, C.DECOR2)
        box(0.0, 1.2, 0.8, 1.5, C.DECOR2)
        box(0.55, 1.2, 0.8, 2.1, C.DECOR2)
    elif kind == "post":
        box(-0.1, 0, 0.1, 2.2, C.DECOR1)
        cv.ellipse(px, py - 2.4 * sy, 0.35 * sx, 0.35 * sy, C.DECOR2)
    else:
        cv.polygon([(px - 0.9 * sx, py), (px - 0.5 * sx, py - 0.8 * sy),
                    (px + 0.2 * sx, py - 1.0 * sy), (px + 0.9 * sx, py)], C.DECOR1)
        cv.polygon([(px - 0.4 * sx, py - 0.8 * sy), (px + 0.2 * sx, py - 1.0 * sy),
                    (px + 0.3 * sx, py - 0.5 * sy)], C.DECOR2)


def draw_car(cv, cam, run) -> None:
    car, vehicle = run.car, run.vehicle

    def at(lx, ly):
        x, y = car.to_world(lx, ly)
        return cam.px(x), cam.py(y)
    hx, hy, hr = vehicle.head
    neck = 0.55 if run.over == "crash" else 0.0
    cv.polygon([at(hx - 0.25, hy - 0.75), at(hx + 0.22, hy - 0.75),
                at(hx + 0.16, hy - 0.1), at(hx - 0.18, hy - 0.1)], I["shirt"])
    head = at(hx + neck, hy - neck * 0.4)
    cv.ellipse(*head, hr * cam.sx, hr * cam.sy, I["skin"])
    cap = at(hx + neck - 0.04, hy - neck * 0.4 + 0.12)
    cv.ellipse(*cap, hr * cam.sx, hr * 0.7 * cam.sy, I["helmet"])
    for name, shape in vehicle.shapes:
        color = I[vehicle.key] if name == "body" else I[name]
        cv.polygon([at(x, y) for x, y in shape], color)
    for w in car.wheels:
        px, py = cam.px(w.x), cam.py(w.y)
        cv.ellipse(px, py, w.r * cam.sx, w.r * cam.sy, I["tyre"])
        if w.r * cam.sy < 2.5:  # too small for spokes: one turning highlight
            a = w.angle
            cv.span(math.floor(py - math.sin(a) * 0.6), round(px + math.cos(a) - 0.5),
                    round(px + math.cos(a) + 0.5), I["hub"])
            continue
        cv.ellipse(px, py, w.r * 0.4 * cam.sx, w.r * 0.4 * cam.sy, I["hub"])
        for k in (0, math.pi):  # spokes show how fast the wheel turns
            a = w.angle + k
            cv.line(px, py, px + math.cos(a) * w.r * 0.75 * cam.sx,
                    py - math.sin(a) * w.r * 0.75 * cam.sy, I["hub"])
