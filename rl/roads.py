"""Test a driver on roads it has never seen: python -m rl.roads [--kit 9,9,9,9]

New roads are the Countryside with another random seed: the same recipe for
hills, coins and cans, but every hill in a different place. The built-in
autopilot drives the same roads, which shows how hard they are.
"""

import argparse
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from hill_climb_race.run import Run, autopilot
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import PARTS, VEHICLES

from .features import Policy, parse_kit
from .sim import Sim, Track
from .train import WEIGHTS

HERE = Path(__file__).parent
HOME = STAGES[0]
FIRST_SEED = 1000  # new roads use seeds from here on; none is used by a stage


def road(seed):
    return HOME if seed is None else replace(HOME, seed=seed)


def prepare(job):
    """The road for the simulator, and one race of the autopilot on it in the real game."""
    seed, length, kit = job
    track = Track(road(seed), length)
    run = Run(road(seed), VEHICLES[0], dict(zip(PARTS, kit)))
    rng = random.Random(seed or 0)
    while not run.over and run.time < 1800:
        run.update(rng.uniform(1 / 62, 1 / 48), *autopilot(run))
    return track, (run.coins, run.distance, run.over == "crash")


def drive(policy, tracks, kit, cars, workers):
    """Coins, distance and crash share per road, averaged over `cars` races each."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = [(torch.tensor(w, device=device), torch.tensor(b, device=device))
              for w, b in policy.layers]
    sims = [Sim(cars, 1, n, kits=(kit,), track=t) for n, t in enumerate(tracks)]
    obs = np.stack([s.reset(jitter=True) for s in sims])
    with ThreadPoolExecutor(workers) as pool, torch.no_grad():
        for _ in range(45 * 60 * 15):
            x = torch.from_numpy(obs[..., :layers[0][0].shape[1]]).to(device)
            for w, b in layers[:-1]:
                x = torch.tanh(x @ w.T + b)
            act = (x @ layers[-1][0].T + layers[-1][1]).argmax(-1).cpu().numpy()
            active = [n for n, s in enumerate(sims) if not s.done.all()]
            if not active:
                break
            list(pool.map(lambda n: sims[n].step(act[n], WEIGHTS, auto=False), active,
                          chunksize=max(1, len(active) // workers)))
            for n in active:
                obs[n] = sims[n].obs
    stats = [s.stats() for s in sims]
    return np.array([(s["total"].mean(), s["distance"].mean(), (s["over"] == 1).mean())
                     for s in stats])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, help="default: model.npz, or model_upgrades.npz with a kit")
    p.add_argument("--kit", type=parse_kit, default=(0, 0, 0, 0))
    p.add_argument("--roads", type=int, default=100)
    p.add_argument("--cars", type=int, default=8, help="races per road")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--length", type=float, default=20000, help="metres of road prepared")
    p.add_argument("--csv", type=Path, help="write one line per road")
    a = p.parse_args()
    model = a.model or HERE / ("model_upgrades.npz" if any(a.kit) else "model.npz")
    seeds = [None, *range(FIRST_SEED, FIRST_SEED + a.roads)]
    with Pool(a.workers) as pool:
        tracks, pilot = zip(*pool.map(prepare, [(s, a.length, a.kit) for s in seeds], chunksize=2))
    agent, pilot = drive(Policy(model), tracks, a.kit, a.cars, a.workers), np.array(pilot, float)
    print(f"{model.name}, upgrades {'/'.join(map(str, a.kit))}, {a.cars} races per road "
          "(autopilot: 1)")
    for name, r in (("agent", agent), ("autopilot", pilot)):
        new = r[1:]
        low, mid, high = np.percentile(new[:, 1], (10, 50, 90))
        print(f"{name:>9}: home road {r[0, 0]:>9,.0f} coins {r[0, 1]:>6,.0f} m | new roads "
              f"{new[:, 0].mean():>9,.0f} coins (median {np.median(new[:, 0]):,.0f}) "
              f"{new[:, 1].mean():>6,.0f} m, 10/50/90%: {low:,.0f}/{mid:,.0f}/{high:,.0f} m, "
              f"crashes {new[:, 2].mean():.0%}")
    won = (agent[1:, 0] > pilot[1:, 0]).mean()
    print(f"the agent beats the autopilot on {won:.0%} of the new roads")
    if a.csv:
        np.savetxt(a.csv, np.column_stack([[s or 0 for s in seeds], agent, pilot]), "%.6g", ",",
                   header="seed,agent_coins,agent_m,agent_crash,pilot_coins,pilot_m,pilot_crash",
                   comments="")


if __name__ == "__main__":
    main()
