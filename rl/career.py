"""Play a whole career from an empty save: race, buy upgrades, race again.

    python -m rl.career [--races 6] [--model rl/model_upgrades.npz]

The races run in the real game. Between them the buyer tries affordable
upgrades in the fast simulator and buys the mix that earns the most without crashing. Your own
save file is never touched.
"""

import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np

from hill_climb_race.run import PHASE_BONUS, REPEAT_SHARE, Run, phase_at
from hill_climb_race.save import Profile
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import PARTS, VEHICLES, upgrade_price

from .features import Driver, Policy
from .sim import Sim, Track
from .train import WEIGHTS

STAGE, CAR = STAGES[0], VEHICLES[0]
MODEL = Path(__file__).parent / "model_upgrades.npz"
STOCK_MODEL = Path(__file__).parent / "model.npz"  # better as long as nothing is upgraded
SAFE = 0.02  # highest share of simulated crashes that still counts as safe
MAX_BASKETS = 96  # mixes tried per shopping trip
TRIES = 4  # simulated races per mix
FINALISTS, FINAL_TRIES = 12, 48  # the best mixes race again, more often


def kit_of(profile) -> tuple:
    levels = profile.levels(CAR.key)
    return tuple(levels.get(p, 0) for p in PARTS)


def price(old, new) -> int:
    """Cost of going from one kit to a better one, level by level."""
    return sum(upgrade_price(CAR, n) for a, b in zip(old, new) for n in range(a, b))


def affordable(kit, coins, top) -> list:
    """Every mix within budget, up to level `top`. Saving coins is allowed: more is not always better."""
    choices = [[(n, price((a,), (n,))) for n in range(a, max(a, top) + 1)] for a in kit]
    return [tuple(level for level, _ in mix) for mix in itertools.product(*choices)
            if sum(cost for _, cost in mix) <= coins]


def shortlist(kit, coins, top, size, rng) -> list:
    """The current kit, then half mixes that spend all they can and half any affordable ones."""
    every = affordable(kit, coins, top)
    full = [new for new in every
            if all(n >= top or upgrade_price(CAR, n) > coins - price(kit, new) for n in new)]

    def some(mixes):
        return [mixes[i] for i in rng.permutation(len(mixes))[:size // 2]]
    return list(dict.fromkeys([kit, *some(full), *some(every)]))


def choose(pay, crash) -> int:
    """The best paid mix among the safe ones; if none is safe, weigh pay against crashes."""
    safe = crash <= SAFE
    return int(np.where(safe, pay, -1).argmax() if safe.any() else (pay * (1 - crash)).argmax())


def income(stats, best) -> np.ndarray:
    """Coins per simulated race; phases reached before `best` pay a quarter."""
    known = phase_at(best)
    phases = [sum(int(PHASE_BONUS * (p - 1) * STAGE.coin_factor *
                      (REPEAT_SHARE if p <= known else 1.0))
                  for p in range(2, phase_at(d) + 1)) for d in stats["distance"]]
    return stats["coins"] + stats["air"] + stats["flips"] + np.array(phases)


def simulate(policy, kits, track, best, tries, threads=8, seed=0):
    """Mean income and crash share of every kit."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers = [(torch.tensor(w, device=device), torch.tensor(b, device=device))
              for w, b in policy.layers]
    seen = layers[0][0].shape[1]
    sim = Sim(len(kits) * tries, threads, seed, kits=kits, track=track)
    obs = sim.reset(jitter=True)
    for _ in range(60 * 60 * 15):
        x = torch.from_numpy(obs[:, :seen]).to(device)
        for w, b in layers[:-1]:
            x = torch.tanh(x @ w.T + b)
        x = x @ layers[-1][0].T + layers[-1][1]
        obs, _, done = sim.step(x.argmax(-1).cpu().numpy(), WEIGHTS, auto=False)
        if done.all():
            break
    stats = sim.stats()
    shape = (tries, len(kits))
    return (income(stats, best).reshape(shape).mean(0),
            (stats["over"] == 1).reshape(shape).mean(0))


def shop(policy, profile, track, top, seed):
    """Returns the kit to own next, its expected income and crash share."""
    baskets = shortlist(kit_of(profile), profile.coins, top, MAX_BASKETS,
                        np.random.default_rng(seed))
    best = profile.best.get(STAGE.key, 0)
    pay, crash = simulate(policy, baskets, track, best, TRIES, seed=seed)
    # the winner of a few noisy tries is partly luck, so race the finalists again
    finalists = [baskets[i] for i in np.argsort(-pay * (1 - crash))[:FINALISTS]]
    pay, crash = simulate(policy, finalists, track, best, FINAL_TRIES, seed=seed + 1)
    k = choose(pay, crash)
    return finalists[k], pay[k], crash[k], len(baskets)


def race(policy, profile, seed):
    """One race with the uneven frames of a real terminal, so no two races are the same."""
    rng = random.Random(seed)
    base = rng.uniform(1 / 62, 1 / 48)
    run = Run(STAGE, CAR, profile.levels(CAR.key), profile.best.get(STAGE.key, 0))
    driver = Driver(policy, kit_of(profile))
    while not run.finished:
        dt = base * rng.uniform(0.92, 1.08)
        run.update(dt, *driver(run, dt))
    return run


def buy(profile, kit) -> Profile:
    for part, want in zip(PARTS, kit):
        while profile.levels(CAR.key).get(part, 0) < want:
            richer = profile.buy_upgrade(CAR, part)
            if richer is profile:
                raise ValueError(f"cannot afford {part} level {want}")
            profile = richer
    return profile


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--races", type=int, default=6)
    p.add_argument("--seed", type=int, default=0, help="another seed plays another career")
    p.add_argument("--top", type=int, default=14, help="highest level to buy; the model was "
                   "trained up to 14")
    a = p.parse_args()
    policy, stock, profile, track = Policy(a.model), Policy(STOCK_MODEL), Profile(), Track(STAGE)
    print("levels are engine/suspension/tyres/4WD")
    for n in range(1, a.races + 1):
        run = race(policy if any(kit_of(profile)) else stock, profile, a.seed * 1000 + n)
        profile = profile.after_run(run)
        print(f"race {n}: {'/'.join(map(str, kit_of(profile))):>11}  {run.coins:>9,} coins  "
              f"{run.distance:>6,.0f} m  {run.time / 60:4.1f} min  ends: {run.over}  "
              f"purse {profile.coins:,}", flush=True)
        if n == a.races:
            break
        start = time.time()
        kit, pay, crash, tried = shop(policy, profile, track, a.top, a.seed * 1000 + n)
        cost = price(kit_of(profile), kit)
        profile = buy(profile, kit)
        print(f"   shop: tried {tried} mixes in {time.time() - start:.0f} s, bought "
              f"{'/'.join(map(str, kit))} for {cost:,}; expects {pay:,.0f} coins, "
              f"{crash:.0%} crashes", flush=True)
    print(f"career: {profile.earned:,} coins earned in {profile.runs} races")


if __name__ == "__main__":
    main()
