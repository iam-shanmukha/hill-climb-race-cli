"""Train a driver with PPO. Run: python -m rl.train --minutes 15"""

import argparse
import csv
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import SIZE, countryside
from .sim import STOCK, Sim, Track

RUNS = Path(__file__).parent / "runs"
# reward: per metre, per coin (relative to local coin value), trick cap, crash, out of fuel, per can
WEIGHTS = np.array([0.05, 0.3, 2.0, 10.0, 5.0, 5.0])
# upgrade levels used to compare models when training with --upgrades
TEST_KITS = (STOCK, (3, 3, 3, 3), (6, 6, 6, 6), (9, 9, 9, 9), (12, 12, 12, 12),
             (16, 16, 16, 16))
# random roads by seed. rl.roads tests on 1000-1099, which must never be trained on.
TRAIN_ROADS, CHECK_ROADS = 10_000, 5_000
LIMIT = 300  # seconds of game time before a training race is cut off
GAMMA, LAMBDA, CLIP = 0.998, 0.95, 0.2


def new_run(name=None, kind="train", root=RUNS) -> Path:
    """Make a folder for a new run. Raises FileExistsError instead of reusing one."""
    out = root / (name or time.strftime(f"{kind}-%Y%m%d-%H%M%S"))
    out.mkdir(parents=True)
    return out


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()

        def body(out, gain):
            layers = [nn.Linear(SIZE, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                      nn.Linear(width, out)]
            for layer in layers[::2]:
                nn.init.orthogonal_(layer.weight, 2 ** 0.5)
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(layers[-1].weight, gain)
            return nn.Sequential(*layers)
        self.pi, self.v = body(3, 0.01), body(1, 1.0)

    def save(self, path):
        linear = [m for m in self.pi if isinstance(m, nn.Linear)]
        arrays = {f"{k}{n}": getattr(m, a).detach().cpu().numpy()
                  for n, m in enumerate(linear) for k, a in (("w", "weight"), ("b", "bias"))}
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **arrays)
        temporary.replace(path)  # a watcher never sees half a file


def load_weights(net, path, device):
    """Load a .pt file. Models from before the upgrades were visible still fit:
    their missing inputs start with weight zero, so they drive as before."""
    state = torch.load(path, map_location=device)
    for key in ("pi.0.weight", "v.0.weight"):
        missing = SIZE - state[key].shape[1]
        state[key] = nn.functional.pad(state[key], (0, missing))
    net.load_state_dict(state)


def _track(seed):
    return Track(countryside(seed), 16_000)


def random_roads(first, count, workers):
    """Countryside with other seeds: the same kind of hills in other places."""
    with get_context("spawn").Pool(workers) as pool:
        return pool.map(_track, range(first, first + count), chunksize=4)


def random_kits(n, top, rng):
    """Upgrade mixes for training: a fifth stock, two fifths lightly upgraded, the rest any level.

    Light kits get extra practice because they crashed most."""
    base = rng.uniform(0, top, (n, 1))
    base[: 3 * n // 5] *= min(1.0, 6 / top)
    kits = np.clip(np.rint(base + rng.uniform(-4, 4, (n, 4))), 0, top).astype(int)
    kits[: n // 5] = 0
    return [tuple(int(v) for v in k) for k in kits]


@torch.no_grad()
def evaluate(net, sim, device, minutes=30, jitter=True):
    """Real races from the start line with the best-known action every time."""
    obs = sim.reset(jitter=jitter)
    for _ in range(int(minutes * 60 * 15)):
        action = net.pi(torch.from_numpy(obs).to(device)).argmax(-1).cpu().numpy()
        _, _, done = sim.step(action, WEIGHTS, auto=False)
        if done.all():
            break
    s = sim.stats()
    kits = getattr(sim, "kits", (STOCK,))
    each = [s["total"][k::len(kits)].mean() for k in range(len(kits))]
    extra = {f"kit{kit[0]}": c for kit, c in zip(kits, each)} if len(kits) > 1 else {}
    # the geometric mean counts a 10% gain the same for a weak and a strong car
    return {"coins": float(np.exp(np.mean(np.log(np.maximum(each, 1))))), **extra,
            "coins_median": np.median(s["total"]),
            "coins_min": s["total"].min(), "coins_max": s["total"].max(),
            "distance": s["distance"].mean(), "crash": (s["over"] == 1).mean(),
            "dry": (s["over"] == 2).mean(), "minutes": s["time"].mean() / 60}


def advantages(rew, val, done, last):
    adv, run = torch.zeros_like(rew), torch.zeros_like(last)
    for t in reversed(range(len(rew))):
        alive = 1.0 - done[t]
        following = last if t == len(rew) - 1 else val[t + 1]
        run = rew[t] + GAMMA * following * alive - val[t] + GAMMA * LAMBDA * alive * run
        adv[t] = run
    return adv


def update(net, opt, batch, entropy, epochs, size):
    obs, act, logp, adv, ret = batch
    for _ in range(epochs):
        for idx in torch.randperm(len(obs), device=obs.device).split(size):
            dist = torch.distributions.Categorical(logits=net.pi(obs[idx]))
            ratio = (dist.log_prob(act[idx]) - logp[idx]).exp()
            a = adv[idx]
            a = (a - a.mean()) / (a.std() + 1e-8)
            gain = torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
            error = (net.v(obs[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
            loss = -gain + 0.25 * error - entropy * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()


def experience(net, sim, obs, weights, device, limit=LIMIT):
    """One decision for every car. Returns the new view and what there is to learn from."""
    x = torch.from_numpy(obs).to(device, copy=True)
    with torch.no_grad():
        dist, value = torch.distributions.Categorical(logits=net.pi(x)), net.v(x).squeeze(-1)
        action = dist.sample()
    obs, rew, done = sim.step(action.cpu().numpy(), weights, limit)
    ended = torch.from_numpy(done).to(device, copy=True)
    # running out of time is not a failure: credit what was still to come
    reward = torch.from_numpy(rew).to(device, copy=True) + GAMMA * value * (ended == 3)
    return obs, (x, action, dist.log_prob(action), value, reward, (ended > 0).float())


def learn(net, opt, rows, obs, device, entropy, epochs=4, size=16384):
    """Improve the network from the collected rows."""
    x, act, logp, val, rew, done = [torch.stack(c) for c in zip(*rows)]
    with torch.no_grad():
        last = net.v(torch.from_numpy(obs).to(device)).squeeze(-1)
    adv = advantages(rew, val, done, last)
    update(net, opt, [t.flatten(0, 1) for t in (x, act, logp, adv, adv + val)],
           entropy, epochs, size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", help="folder under rl/runs, must be new (default: date and time)")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--cars", type=int, default=2048)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--entropy", type=float, default=0.005)
    p.add_argument("--near", type=float, default=0, help="practice starts from here, metres")
    p.add_argument("--tricks", type=float, default=2, help="most reward for one trick")
    p.add_argument("--crash", type=float, default=10, help="penalty for a crash")
    p.add_argument("--far", type=float, default=5000, help="practice starts up to here, metres")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--upgrades", type=int, default=0,
                   help="train with random upgrades up to this level (default: stock car)")
    p.add_argument("--roads", type=int, default=0,
                   help="train on this many random roads instead of the real one")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", type=Path, help="a model.pt to continue from")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        out = new_run(a.name)
    except FileExistsError:
        p.error(f"rl/runs/{a.name} already exists. Pick another --name; to continue that run, "
                f"add --resume rl/runs/{a.name}/best.pt")
    print(f"Saving to {out}", flush=True)
    net = Net(a.width).to(device)
    if a.resume:
        load_weights(net, a.resume, device)
    weights = WEIGHTS.copy()
    weights[2], weights[3] = a.tricks, a.crash
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    kits = random_kits(512, a.upgrades, np.random.default_rng(a.seed)) if a.upgrades else (STOCK,)
    roads = random_roads(TRAIN_ROADS, a.roads, a.threads) if a.roads else None
    checks = random_roads(CHECK_ROADS, 32, a.threads) if a.roads else None
    start = time.time()
    sim = Sim(a.cars, a.threads, a.seed, kits=kits, shuffle=True, track=roads)
    test = Sim(192 if a.upgrades else 64, a.threads, 10_000, track=checks or sim.track,
               kits=TEST_KITS if a.upgrades else (STOCK,))
    obs, best, n = sim.reset(a.near, a.far, 0.3, True), -1.0, 0
    with open(out / "log.csv", "w", newline="") as f:
        log = None
        while (spent := (time.time() - start) / 60) < a.minutes:
            for group in opt.param_groups:
                group["lr"] = a.lr * max(0.05, 1 - spent / a.minutes)
            rows = []
            for _ in range(a.steps):
                obs, row = experience(net, sim, obs, weights, device)
                rows.append(row)
            learn(net, opt, rows, obs, device, a.entropy * max(0.1, 1 - spent / a.minutes))
            if n % a.eval_every == 0:
                row = {"minute": spent, "decisions": (n + 1) * a.cars * a.steps,
                       **evaluate(net, test, device)}
                if log is None:
                    log = csv.DictWriter(f, row)
                    log.writeheader()
                log.writerow({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in row.items()})
                f.flush()
                net.save(out / "latest.npz")
                torch.save(net.state_dict(), out / "latest.pt")
                if row["coins"] > best:
                    best = row["coins"]
                    net.save(out / "best.npz")
                    torch.save(net.state_dict(), out / "best.pt")
                print(" ".join(f"{k}={v:,.2f}" for k, v in row.items()), flush=True)
            n += 1
    print(f"EXIT 0 best={best:,.0f}", flush=True)


if __name__ == "__main__":
    main()
