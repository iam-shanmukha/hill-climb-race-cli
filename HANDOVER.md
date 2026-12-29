## HANDOVER (2026-12-29)

Goal: a reinforcement learning driver that earns the most coins without crashing, using default game values (stock Jeep,
Countryside, no upgrades, new save), and that the user can watch learning and playing.

Current state:
- Branch `feat/rl-agent`, local only. **Nothing is committed**: `rl/` and `HANDOVER.md` are new, `.gitignore` and
  `README.md` are edited. No PR.
- Working: C simulator equal to the Python game (parity tests), PPO trainer, `rl.watch`, `rl.live`, `rl.check`.
- `rl/model.npz` = best of run `round3`: 163,090 mean coins in the real game, 0 of 8 crashed (2 of 512 in the simulator).
  Built-in autopilot: 59,449. Every race ends out of fuel at about 5,232 m, 16 m before the can at 5,250 m is in reach.
- Runs `wall-a` and `wall-b` (from `round3`, practice at 4,400-6,500 m) are finished and failed: scores fell to 114k and
  83k. Their `best.npz` is the first test, so practically `round3`. Of about 61,000 direct attempts at the 4,920-5,250 m leg
  none passed; the farthest stopped at 5,240 m (the road climbs 41 m in the last 90 m).
- `rl/HOW_IT_WORKS.md` teaches RL with this project; the user is new to RL. No training is running.

Key facts:
- Usage, files and design: `rl/README.md`. Environment: `.venv-rl` (uv; numpy, CUDA torch, pytest, pyte). RTX 5060 laptop
  GPU, 16 threads; 10 minutes is about 110M decisions with two runs at once, 180M alone.
- Lineage: `far5` (from zero) -> `legs` -> `round3` -> `wall-a`, `wall-b`. All in `rl/runs/`, which is not in git and only on this machine.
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
1. Ask the user which way to go: stop here with the stock Jeep, or let the agent spend its coins on upgrades (a new
   question: `Sim` takes `levels`, but training, watch and check use none yet, and the agent must be retrained).
2. If the stock Jeep is pushed further: train from zero with new seeds to get a different driving style, and keep a wide
   practice window.
3. Ask the user before committing or opening a PR.

Don't:
- Expect flips from `--tricks 10`: it gave none. It was a weak test, since past 3.5 km a flip never reached the old cap.
- Resume with a narrow far window (`--near 4400`): the agent got worse on the road before it.
- Trust `best.npz` without checking which log row it came from.
- Practise evenly over 0-10 km from zero (`far10`): slower and more crashes than 0-5 km.
