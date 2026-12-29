"""Saved progress: a small JSON file under the XDG data directory."""

import fcntl
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from . import stages, vehicles

FREE_STAGE = stages.STAGES[0].key
FREE_VEHICLE = vehicles.VEHICLES[0].key


@dataclass(frozen=True)
class Profile:
    coins: int = 0
    stages: tuple = (FREE_STAGE,)
    vehicles: tuple = (FREE_VEHICLE,)
    upgrades: dict = field(default_factory=dict)  # vehicle -> {part: level}
    best: dict = field(default_factory=dict)  # stage -> metres
    stage: str = FREE_STAGE
    vehicle: str = FREE_VEHICLE
    runs: int = 0
    metres: int = 0
    flips: int = 0
    earned: int = 0
    longest_air: float = 0.0
    latch: bool = False
    fps: int = 60

    def levels(self, vehicle: str) -> dict:
        return self.upgrades.get(vehicle, {})

    def after_run(self, run) -> "Profile":
        key = run.stage.key
        best = max(self.best.get(key, 0), int(run.distance))
        return replace(
            self, coins=self.coins + run.coins, best={**self.best, key: best},
            runs=self.runs + 1, metres=self.metres + int(run.distance),
            flips=self.flips + run.flips, earned=self.earned + run.coins,
            longest_air=max(self.longest_air, round(run.best_air, 2)))

    def buy_stage(self, stage) -> "Profile":
        if stage.key in self.stages or self.coins < stage.cost:
            return self
        return replace(self, coins=self.coins - stage.cost, stages=(*self.stages, stage.key))

    def buy_vehicle(self, vehicle) -> "Profile":
        if vehicle.key in self.vehicles or self.coins < vehicle.cost:
            return self
        return replace(self, coins=self.coins - vehicle.cost,
                       vehicles=(*self.vehicles, vehicle.key))

    def buy_upgrade(self, vehicle, part: str) -> "Profile":
        levels = self.levels(vehicle.key)
        level = levels.get(part, 0)
        price = vehicles.upgrade_price(vehicle, level)
        if vehicle.key not in self.vehicles or self.coins < price:
            return self
        return replace(self, coins=self.coins - price, upgrades={
            **self.upgrades, vehicle.key: {**levels, part: level + 1}})


def default_path() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "hillclimb" / "save.json"


def _checked(raw) -> Profile:
    """Build a profile from untrusted JSON; raises ValueError when malformed."""
    if not isinstance(raw, dict):
        raise ValueError("save is not an object")
    defaults = Profile()
    values = {}
    for name, default in asdict(defaults).items():
        value = raw.get(name, default)
        if isinstance(default, tuple):
            value = tuple(value) if isinstance(value, list) else value
        if isinstance(default, float) and type(value) is int:
            value = float(value)
        if type(value) is not type(default):
            raise ValueError(f"bad value for {name}")
        values[name] = value
    if values["coins"] < 0 or values["fps"] not in (30, 60):
        raise ValueError("value out of range")
    _check_maps(values)
    owned_stages = tuple(k for k in values["stages"] if k in stages.BY_KEY)
    owned_vehicles = tuple(k for k in values["vehicles"] if k in vehicles.BY_KEY)
    values["stages"] = owned_stages or defaults.stages
    values["vehicles"] = owned_vehicles or defaults.vehicles
    if values["stage"] not in values["stages"]:
        values["stage"] = values["stages"][0]
    if values["vehicle"] not in values["vehicles"]:
        values["vehicle"] = values["vehicles"][0]
    return Profile(**values)


def _check_maps(values):
    numbers = list(values["best"].values())
    for levels in values["upgrades"].values():
        if not isinstance(levels, dict):
            raise ValueError("bad upgrades")
        numbers.extend(levels.values())
    if any(type(n) is not int or n < 0 for n in numbers):
        raise ValueError("bad number in save")


def lock(path: Path):
    """Claim the save for this process. Returns None if another game has it.

    Keep the returned file open: the claim ends when it is closed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path.with_suffix(".lock"), "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _backup_name(path: Path) -> Path:
    n, name = 1, path.with_suffix(".damaged.json")
    while name.exists():
        n += 1
        name = path.with_suffix(f".damaged-{n}.json")
    return name


def load(path: Path, warn=lambda message: None) -> Profile:
    """Load progress. A damaged file is set aside, never overwritten."""
    try:
        return _checked(json.loads(path.read_text()))
    except FileNotFoundError:
        return Profile()
    except (ValueError, TypeError):
        backup = _backup_name(path)
        path.replace(backup)
        warn(f"Save was damaged. Started fresh, old file kept as {backup.name}")
        return Profile()


def store(profile: Profile, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".save-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(asdict(profile), f, indent=1)
        os.replace(tmp, path)
    except OSError:
        os.unlink(tmp)
        raise
