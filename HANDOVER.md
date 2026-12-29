## HANDOVER (2026-12-29)

Goal: reinforcement learning drivers that earn the most coins without crashing, first with default values (stock Jeep,
Countryside), now also buying upgrades from an empty save. The user wants to watch learning and playing.

Current state:
- Branch `feat/rl-agent`, committed locally, not pushed, no PR.
- Working: C simulator equal to the Python game (parity tests), PPO trainer, `rl.watch`, `rl.live`, `rl.check`, `rl.career`.
- `rl/model_upgrades.npz` = best of run `up-resume` (from `round3`, `--upgrades 14 --minutes 15 --far 10000 --seed 7
  --lr 3e-4`): 721,919 mean coins in the real game at kit 9/9/9/9, 0 of 8 crashed. Run `up-zero` (from nothing) was worse.
- `rl.career`: about 160k in race 1, then 680-711k per race; 0 crashes in 8 real races over three careers.
- `rl/model.npz` = best of run `round3`: 163,090 mean coins in the real game, 0 of 8 crashed (2 of 512 in the simulator).
  Built-in autopilot: 59,449. Every race ends out of fuel at about 5,232 m, 16 m before the can at 5,250 m is in reach.
- Runs `wall-a` and `wall-b` (from `round3`, practice at 4,400-6,500 m) are finished and failed: scores fell to 114k and
  83k. Their `best.npz` is the first test, so practically `round3`. Of about 61,000 direct attempts at the 4,920-5,250 m leg
  none passed; the farthest stopped at 5,240 m (the road climbs 41 m in the last 90 m).
- `rl/HOW_IT_WORKS.md` teaches RL with this project; the user is new to RL. No training is running.

Key facts:
- Usage, files and design: `rl/README.md`. Environment: `.venv-rl` (uv; numpy, CUDA torch, pytest, pyte). RTX 5060 laptop
  GPU, 16 threads; 10 minutes is about 110M decisions with two runs at once, 180M alone.
- Lineage: `far5` (from zero) -> `legs` -> `round3` -> `wall-a`, `wall-b`; and `round3` -> `up-resume`. All in `rl/runs/`, which is not in git and only on this machine.
- Repo is `iam-shanmukha/hill-climb-race-cli`: personal, so `GH_TOKEN=$(gh auth token --user iam-shanmukha) gh ...`.
- Pushing a `feat:`, `fix:` or `perf:` commit to `main` publishes to PyPI. `rl/` is not in the package, so use a type that
  releases nothing (`chore:`, `docs:`) unless a release is wanted.
- Per-leg diagnosis (where cars fail, seconds per leg): `.venv-rl/bin/python
  ~/Github/tmp/hill-climb-race-cli/diag.py <run name>`, from the repo root.
- Do not edit `sim.c` during training: the next import rebuilds the library in use.
- Do not mix numpy matrix products with the simulator in one loop: they fight over threads. Use torch.

Decisions:
- C simulator instead of the Python game for training: Python runs at only ~160x real time.
- `rl/` stays outside the package, so the game keeps zero dependencies.
- Every run gets its own folder and `rl.train` refuses an existing name (user request).
- `model.npz` changes only by hand.

Next steps:
1. Weak spots of `model_upgrades.npz`: 34% crashes at level 3, 9% at level 6, and 140k instead of 163k with the stock car.
   Train on more low kits (`random_kits` in `rl/train.py`).
2. New fuel wall near 11,840 m for every kit from level 9 up. Run `diag.py`-style leg timing there first. Practice starts
   ended at 10 km, so try `--far 14000`, keeping `--near 0`.
3. Bigger scope, ask first: other vehicles and stages, which the coins now pay for.
4. Ask the user before pushing or opening a PR.

Don't:
- Judge a career by its last races alone: phases reached before pay a quarter, about 39,000 less per race at 11.8 km.
- Race at a perfectly steady frame rate more than once: every repeat is identical.
- Expect flips from `--tricks 10`: it gave none. It was a weak test, since past 3.5 km a flip never reached the old cap.
- Resume with a narrow far window (`--near 4400`): the agent got worse on the road before it.
- Trust `best.npz` without checking which log row it came from.
- Practise evenly over 0-10 km from zero (`far10`): slower and more crashes than 0-5 km.
