"""2-D car physics: a rigid chassis, sprung wheels, a motor and friction.

Angles are counter-clockwise, so a positive chassis angle means nose up.
Wheel spin is positive when rolling forward. Motor torque pushes back on the
chassis, which is why gas lifts the nose and brake drops it.
"""

import math
from dataclasses import dataclass

DT = 1.0 / 600.0
GUIDE_K = 26000.0  # keeps wheels on their suspension axis
GUIDE_C = 130.0
STOP_FACTOR = 9.0  # spring stiffening at the end of the travel
BRAKE_GRIP = 0.6  # braking force as a share of the car's weight
BALANCE = 0.7  # pedal leverage while balancing on one axle, share of weight
HOLD_UP = 0.3  # leverage of gas once a wheelie is under way
WHEELIE = 0.3  # radians above the road that count as a wheelie
ROLL_OVER = 1.3  # pedal leverage for rolling a car that lies on its body
ON_BODY = 0.35  # cosine of the tilt beyond which the car counts as toppled
REVERSE_SHARE = 0.55
CONTACT_MARGIN = 0.006  # keeps a resting wheel in contact every step
LEFT_LIMIT = -5.0  # cars stop here instead of climbing the wall and flipping
MAX_SPIN = 400.0
MAX_ANGULAR = 9.0
MAX_SPEED = 120.0


@dataclass(frozen=True)
class CarSpec:
    """Final numbers for one car, after upgrades and modifiers."""
    mass: float
    inertia: float
    wheel_mass: float
    wheels: tuple  # (x, y, radius, drive share)
    hull: tuple  # collision points
    head: tuple  # (x, y, radius)
    torque: float
    top_speed: float
    spring: float
    damping: float
    travel: float
    grip: float
    air_control: float
    downforce: float
    fuel: float


class Wheel:
    __slots__ = ("x", "y", "vx", "vy", "spin", "angle", "ax", "ay", "r",
                 "drive", "inertia", "grounded")

    def __init__(self, ax, ay, r, drive, mass, x, y):
        self.ax, self.ay, self.r, self.drive = ax, ay, r, drive
        self.x, self.y = x, y
        self.vx = self.vy = self.spin = self.angle = 0.0
        self.inertia = 0.5 * mass * r * r
        self.grounded = False


class Car:
    def __init__(self, spec: CarSpec, terrain, gravity: float, x: float = 0.0):
        self.spec = spec
        self.terrain = terrain
        self.gravity = gravity
        self.place(x)

    def place(self, x: float) -> None:
        """Put the car upright at rest just above the ground."""
        spec = self.spec
        lowest = min(ay - r for _, ay, r, _ in spec.wheels)
        half = max(abs(ax) for ax, *_ in spec.wheels) + 0.6
        top = max(self.terrain.height(x + d * half / 4) for d in range(-4, 5))
        self.x, self.y = x, top - lowest + 0.05
        self.vx = self.vy = self.angle = self.omega = 0.0
        self.wheels = [Wheel(ax, ay, r, drive, spec.wheel_mass, x + ax, self.y + ay)
                       for ax, ay, r, drive in spec.wheels]
        self.hull_contact = False
        self.head_hit = False

    @property
    def airborne(self) -> bool:
        return not self.hull_contact and not any(w.grounded for w in self.wheels)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def to_world(self, lx: float, ly: float):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return self.x + lx * c - ly * s, self.y + lx * s + ly * c

    def step(self, gas: bool, brake: bool) -> None:
        self._drive(gas, brake)
        self._suspension()
        for wheel in self.wheels:
            self._wheel_contact(wheel)
        self._integrate()
        self._hull_contacts()
        self._check_head()

    def _drive(self, gas, brake):
        spec = self.spec
        tilt = self._pedal_tilt(gas, brake)
        for w in self.wheels:
            torque = 0.0
            if gas and not brake:
                limit = spec.top_speed / w.r
                torque = spec.torque * w.drive * max(0.0, 1.0 - (w.spin / limit) ** 3
                                                     if w.spin > 0 else 1.0)
            elif brake and not gas:
                torque = self._brake_torque(w)
            else:
                torque = -0.12 * w.spin * w.inertia
            w.spin += torque / w.inertia * DT
            w.spin = max(-MAX_SPIN, min(MAX_SPIN, w.spin))
            self.omega += torque / spec.inertia * DT
        self.omega += tilt * DT

    def _pedal_tilt(self, gas, brake) -> float:
        """Angular push from the driver: gas lifts the nose, brake drops it.

        In the air it always works. On one axle both pedals work against
        gravity, so a tipping car can be saved and a wheelie can be held.
        """
        if gas == brake:
            return 0.0
        spec = self.spec
        way = 1.0 if gas else -1.0
        rear = any(w.grounded for w in self.wheels if w.ax < 0)
        front = any(w.grounded for w in self.wheels if w.ax > 0)
        weight = spec.mass * self.gravity * max(w.ax for w in self.wheels) / spec.inertia
        if self.hull_contact and self._toppled():
            return way * max(ROLL_OVER * weight, spec.air_control)
        if not rear and not front:
            return 0.0 if self.hull_contact else way * spec.air_control
        if rear and front:
            return 0.0
        if gas == front:  # the pedal that brings the lifted axle down
            return way * BALANCE * weight
        lift = abs(self.angle - math.atan(self.terrain.slope(self.x)))
        return way * HOLD_UP * weight if lift > WHEELIE else 0.0

    def _toppled(self) -> bool:
        return math.cos(self.angle) < ON_BODY

    def _brake_torque(self, w):
        spec = self.spec
        if w.spin > 0.5:
            weight = (spec.mass + spec.wheel_mass * len(self.wheels)) * self.gravity
            return -min(BRAKE_GRIP * weight * w.r / len(self.wheels),
                        w.spin * w.inertia / DT)
        if self.x < LEFT_LIMIT + 0.5:
            return 0.0
        limit = spec.top_speed * 0.45 / w.r
        return -spec.torque * REVERSE_SHARE * w.drive * max(0.0, 1.0 + w.spin / limit)

    def _suspension(self):
        spec = self.spec
        c, s = math.cos(self.angle), math.sin(self.angle)
        fx_sum = fy_sum = torque = 0.0
        for w in self.wheels:
            rx, ry = w.x - self.x, w.y - self.y
            along = rx * c + ry * s - w.ax
            comp = -rx * s + ry * c - w.ay  # > 0 when compressed
            dvx = w.vx - (self.vx - self.omega * ry)
            dvy = w.vy - (self.vy + self.omega * rx)
            f_up = -spec.spring * comp - spec.damping * (-dvx * s + dvy * c)
            if comp > spec.travel:
                f_up -= spec.spring * STOP_FACTOR * (comp - spec.travel)
            elif comp < -0.08:
                f_up -= spec.spring * STOP_FACTOR * (comp + 0.08)
            f_along = -GUIDE_K * along - GUIDE_C * (dvx * c + dvy * s)
            fx = f_along * c - f_up * s
            fy = f_along * s + f_up * c
            w.vx += fx / spec.wheel_mass * DT
            w.vy += (fy / spec.wheel_mass - self.gravity) * DT
            fx_sum -= fx
            fy_sum -= fy
            torque -= rx * fy - ry * fx
        if spec.downforce and any(w.grounded for w in self.wheels):
            push = spec.downforce * min(self.vx * self.vx + self.vy * self.vy, 900.0)
            fx_sum += push * s
            fy_sum -= push * c
        self.vx += fx_sum / spec.mass * DT
        self.vy += (fy_sum / spec.mass - self.gravity) * DT
        self.omega += torque / spec.inertia * DT

    def _wheel_contact(self, w):
        hit = self.terrain.circle_contact(w.x, w.y, w.r + CONTACT_MARGIN)
        w.grounded = hit is not None
        if hit is None:
            return
        nx, ny, pen = hit
        m = self.spec.wheel_mass
        push = max(0.0, pen - CONTACT_MARGIN)
        w.x += nx * push
        w.y += ny * push
        vn = w.vx * nx + w.vy * ny
        jn = -vn * m if vn < 0 else 0.0
        tx, ty = ny, -nx
        slip = w.vx * tx + w.vy * ty - w.spin * w.r
        jt = -slip / (1.0 / m + w.r * w.r / w.inertia)
        cap = self.spec.grip * jn
        jt = max(-cap, min(cap, jt))
        w.vx += (nx * jn + tx * jt) / m
        w.vy += (ny * jn + ty * jt) / m
        w.spin -= jt * w.r / w.inertia

    def _integrate(self):
        drag = 1.0 - 0.015 * DT
        self.vx = max(-MAX_SPEED, min(MAX_SPEED, self.vx * drag))
        self.vy = max(-MAX_SPEED, min(MAX_SPEED, self.vy * drag))
        self.omega *= 1.0 - 0.6 * DT
        self.omega = max(-MAX_ANGULAR, min(MAX_ANGULAR, self.omega))
        self.x += self.vx * DT
        self.y += self.vy * DT
        self.angle += self.omega * DT
        if self.x < LEFT_LIMIT:
            self._stop_at_wall()
        for w in self.wheels:
            w.x += w.vx * DT
            w.y += w.vy * DT
            w.angle -= w.spin * DT

    def _stop_at_wall(self):
        """Block leftward motion of all parts at once, so nothing tips over."""
        self.vx = max(0.0, self.vx)
        for w in self.wheels:
            w.vx = max(0.0, w.vx)
            w.spin = max(0.0, w.spin)

    def _hull_contacts(self):
        spec = self.spec
        self.hull_contact = False
        for lx, ly in spec.hull:
            px, py = self.to_world(lx, ly)
            depth = self.terrain.height(px) - py
            if depth <= 0:
                continue
            self.hull_contact = True
            nx, ny = self.terrain.normal(px)
            self._hull_impulse(px - self.x, py - self.y, nx, ny)
            self.x += nx * depth * ny * 0.2
            self.y += ny * depth * ny * 0.2

    def _hull_impulse(self, rx, ry, nx, ny):
        spec = self.spec
        vx, vy = self.vx - self.omega * ry, self.vy + self.omega * rx
        vn = vx * nx + vy * ny
        if vn >= 0:
            return
        rn = rx * ny - ry * nx
        jn = -1.1 * vn / (1.0 / spec.mass + rn * rn / spec.inertia)
        tx, ty = ny, -nx
        rt = rx * ty - ry * tx
        jt = -(vx * tx + vy * ty) / (1.0 / spec.mass + rt * rt / spec.inertia)
        jt = max(-0.35 * jn, min(0.35 * jn, jt))
        jx, jy = nx * jn + tx * jt, ny * jn + ty * jt
        self.vx += jx / spec.mass
        self.vy += jy / spec.mass
        self.omega += (rx * jy - ry * jx) / spec.inertia

    def _check_head(self):
        lx, ly, r = self.spec.head
        hx, hy = self.to_world(lx, ly)
        _, ny = self.terrain.normal(hx)
        self.head_hit = (hy - self.terrain.height(hx)) * ny < r
