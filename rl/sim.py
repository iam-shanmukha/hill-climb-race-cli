"""Builds sim.c on first use and wraps it for numpy."""

import ctypes as ct
import os
import subprocess
from pathlib import Path

import numpy as np

from hill_climb_race.pickups import CHUNK, coin_chunk, fuel_position
from hill_climb_race.stages import STAGES
from hill_climb_race.terrain import Terrain
from hill_climb_race.vehicles import PARTS, VEHICLES, build_spec

from .features import SIZE

HERE = Path(__file__).parent
ROAD = 30000.0  # metres of road prepared for training
STATS = ("x", "y", "angle", "vx", "vy", "omega", "fuel", "time", "distance",
         "coins", "phases", "air", "flips", "over", "started")
STOCK = (0, 0, 0, 0)
P = np.ctypeslib.ndpointer
F64, F32, I32 = P(np.float64), P(np.float32), P(np.int32)


class Spec(ct.Structure):
    _fields_ = [(n, ct.c_double) for n in (
        "mass", "inertia", "wheel_mass", "torque", "top_speed", "spring", "damping", "travel",
        "grip", "air_control", "downforce", "fuel", "gravity", "coin_factor")] + [
        (n, ct.c_double * size) for n, size in (
            ("wx", 4), ("wy", 4), ("wr", 4), ("wd", 4), ("hx", 8), ("hy", 8), ("head", 3), ("level", 4))] + [
        ("nw", ct.c_int32), ("nh", ct.c_int32)]


class Road(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("h", "cx", "cy", "cv", "fx", "fy", "chunk")] + [
        (n, ct.c_int32) for n in ("nh", "nc", "nf", "nchunk")]


def _library():
    source, lib = HERE / "sim.c", HERE / "build" / "sim.so"
    if not lib.exists() or lib.stat().st_mtime < source.stat().st_mtime:
        lib.parent.mkdir(exist_ok=True)
        # no fused multiply-add: results must equal Python's, bit for bit
        fresh = lib.with_suffix(f".{os.getpid()}.so")  # never overwrite a library in use
        subprocess.run(["cc", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp", "-shared",
                        "-fPIC", str(source), "-o", str(fresh), "-lm"], check=True)
        fresh.replace(lib)
    c = ct.CDLL(str(lib))
    i, d = ct.c_int, ct.c_double
    c.sim_new.restype = ct.c_void_p
    c.sim_new.argtypes = [ct.POINTER(Spec), i, i, ct.POINTER(Road), i, i, i, ct.c_uint64]
    c.sim_reset.argtypes = [ct.c_void_p, d, d, d, i, F32]
    c.sim_step.argtypes = [ct.c_void_p, I32, i, d, i, d, d, d, i, F64, F32, F32, I32]
    c.sim_frame.argtypes = [ct.c_void_p, d, i, i]
    c.sim_observe.argtypes = [ct.c_void_p, F32]
    c.sim_stats.argtypes = [ct.c_void_p, F64]
    c.sim_free.argtypes = [ct.c_void_p]
    return c


def _c_spec(stage, vehicle, levels):
    s = build_spec(vehicle, levels, stage.gravity, 1.0, stage.grip)
    out = Spec(gravity=stage.gravity, coin_factor=stage.coin_factor,
               nw=len(s.wheels), nh=len(s.hull))
    for name in ("mass", "inertia", "wheel_mass", "torque", "top_speed", "spring", "damping",
                 "travel", "grip", "air_control", "downforce", "fuel"):
        setattr(out, name, getattr(s, name))
    for n, (x, y, r, drive) in enumerate(s.wheels):
        out.wx[n], out.wy[n], out.wr[n], out.wd[n] = x, y, r, drive
    for n, (x, y) in enumerate(s.hull):
        out.hx[n], out.hy[n] = x, y
    out.head[:] = s.head
    out.level[:] = [levels.get(p, 0) for p in PARTS]
    return out


class Track:
    """The stage as arrays, produced by the game's own code."""

    def __init__(self, stage, road=ROAD):
        terrain = Terrain(stage)
        terrain.height(road + 200)
        coins = [c for n in range(1, int(road / CHUNK) + 1) for c in coin_chunk(terrain, n)]
        cans, n = [], 0
        while (x := fuel_position(stage, n)) < road:
            cans.append(x)
            n += 1
        self.heights = np.array(terrain._heights)
        self.cx, self.cy, self.cv = (np.array([getattr(c, a) for c in coins], dtype=np.float64)
                                     for a in ("x", "y", "value"))
        self.chunk = np.searchsorted(
            self.cx, np.arange(int(road / CHUNK) + 1) * CHUNK).astype(np.int32)
        self.fx = np.array(cans)
        self.fy = np.array([terrain.height(x) + 1.0 for x in cans])

    def as_road(self) -> Road:
        """Pointers into the arrays; keep the Track alive as long as they are used."""
        arrays = dict(h=self.heights, cx=self.cx, cy=self.cy, cv=self.cv,
                      fx=self.fx, fy=self.fy, chunk=self.chunk)
        return Road(**{n: a.ctypes.data for n, a in arrays.items()}, nh=len(self.heights),
                    nc=len(self.cx), nf=len(self.fx), nchunk=len(self.chunk))


class Sim:
    """Many cars at once. Defaults: first stage, stock first vehicle.

    kits: upgrade levels as (engine, suspension, tyres, special) tuples. Car k drives
    kit k % len(kits), or a random one in every life with shuffle. track may be a list of
    roads: a random one in every life with shuffle, otherwise shared out in turn.
    """

    def __init__(self, n, threads=8, seed=0, stage=STAGES[0], vehicle=VEHICLES[0], kits=(STOCK,),
                 shuffle=False, track=None):
        self.c, self.n, self.kits = _library(), n, kits
        tracks = track if isinstance(track, (list, tuple)) else [track or Track(stage)]
        self.tracks, self.track = tracks, tracks[0]
        specs = (Spec * len(kits))(*(_c_spec(stage, vehicle, dict(zip(PARTS, k))) for k in kits))
        roads = (Road * len(tracks))(*(t.as_road() for t in tracks))
        self.ptr = self.c.sim_new(
            specs, len(kits), int(shuffle), roads, len(tracks), n, threads, seed)
        self.obs = np.zeros((n, SIZE), np.float32)
        self.rew = np.zeros(n, np.float32)
        self.done = np.zeros(n, np.int32)

    def __del__(self):
        if getattr(self, "ptr", None):
            self.c.sim_free(self.ptr)

    def reset(self, near=0.0, far=0.0, p_start=1.0, jitter=False):
        self.args = (near, far, p_start, int(jitter))
        self.c.sim_reset(self.ptr, *self.args, self.obs)
        return self.obs

    def step(self, actions, weights, limit=1e9, auto=True, frames=4):
        self.c.sim_step(self.ptr, actions.astype(np.int32), frames, limit, int(auto), *self.args,
                        weights, self.obs, self.rew, self.done)
        return self.obs, self.rew, self.done

    def stats(self) -> dict:
        out = np.zeros((self.n, len(STATS)))
        self.c.sim_stats(self.ptr, out)
        s = dict(zip(STATS, out.T))
        return {**s, "total": s["coins"] + s["phases"] + s["air"] + s["flips"]}
