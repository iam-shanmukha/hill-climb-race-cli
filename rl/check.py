"""Race a model in the real Python game: python -m rl.check [model.npz] [--minutes 30]"""

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

from hill_climb_race.run import Run, autopilot
from hill_climb_race.vehicles import PARTS, VEHICLES

from .features import Driver, Policy, countryside, parse_kit


def race(job):
    """seed 0 is an ideal 60 fps; others have the uneven frames of a real terminal."""
    path, seed, minutes, kit, road = job
    run, rng = Run(countryside(road), VEHICLES[0], dict(zip(PARTS, kit))), random.Random(seed)
    base = rng.uniform(1 / 62, 1 / 48) if seed else 1 / 60
    driver = Driver(Policy(path), kit) if path else lambda run, dt: autopilot(run)
    while not run.finished and run.time < minutes * 60:
        dt = base * rng.uniform(0.92, 1.08) if seed else base
        run.update(dt, *driver(run, dt))
    return run.coins, run.distance, run.time, run.over or "still driving", run.earned


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", type=Path, default=Path(__file__).parent / "model.npz")
    p.add_argument("--autopilot", action="store_true", help="test the built-in driver instead")
    p.add_argument("--kit", type=parse_kit, default=(0, 0, 0, 0),
                   help="upgrade levels: engine,suspension,tyres,4WD")
    p.add_argument("--road", type=int, help="random road with this seed instead of the real one")
    p.add_argument("--races", type=int, default=8)
    p.add_argument("--minutes", type=float, default=30)
    a = p.parse_args()
    path = None if a.autopilot else a.model
    with Pool(8) as pool:
        rows = pool.map(race, [(path, s, a.minutes, a.kit, a.road) for s in range(a.races)], chunksize=1)
    for seed, (coins, metres, seconds, end, earned) in enumerate(rows):
        print(f"race {seed}: {coins:>9,} coins {metres:>7,.0f} m {seconds:>5.0f} s  {end}  {earned}")
    print(f"mean {sum(r[0] for r in rows) / len(rows):,.0f} coins, "
          f"{sum(r[3] == 'crash' for r in rows)} of {len(rows)} crashed")


if __name__ == "__main__":
    main()
