# RL Lab: train, watch and race PPO agents from the game menu (release 1.1.0)

**Goal:** everything in `rl/` becomes usable from a new title menu entry, **RL Lab**, without reading any docs.

## Menu
- **Watch policy:** pick a checkpoint, road (home, or random by seed) and upgrades. Overlay shows action probabilities, value estimate (if the checkpoint has a critic) and reward.
- **Race the policy:** you drive, the agent runs alongside as a ghost.
- **Train (PPO):** the live view with all cars, crashes, learning curve and failure map. Pause, save, stop, resume.
- **Checkpoints:** list with name, date, steps, mean coins and crash rate. Watch, resume, evaluate, rename, delete, import, export.
- **Evaluate:** N races on the home road or 100 unseen roads, next to the built-in autopilot.

## Train options
- Start: from scratch, or resume any checkpoint, including the three shipped ones.
- Presets: *Quick demo* (3 min), *Home-road specialist*, *General driver* (random roads), *Custom*.
- Custom: learning rate, entropy, gamma, clip, parallel cars, rollout steps, network width, minutes, seed.
- Environment: practice range, number of random roads, highest upgrade level. Reward: distance, coins, tricks, can, crash, out of fuel.
- Every option has a one-line explanation on screen, such as "Entropy: higher explores more, too high drives sloppily".

## Checkpoints
- Stored in `~/.local/share/hillclimb/rl/<run>/`: `best`, `latest`, `config.json` and `log.csv`. Runs are never overwritten.
- Autosaved at every evaluation, so closing the terminal loses little. Shipped models are read-only.
- Imported files are loaded as plain weights only, never as code.

## Packaging
- Base install keeps zero dependencies: Watch, Race and Evaluate run the policy in plain Python (about 1 ms per decision).
- Training is an extra: `pipx install "hill-climb-race-cli[rl]"` adds numpy and PyTorch (large download, Python 3.10+).
- Without the extra, Train shows that exact command instead of failing.
- `rl/` moves to `hill_climb_race/rl/`. The C simulator ships prebuilt in Linux and macOS wheels, else it compiles on first use.
- The same features as commands: `hillclimb rl watch | train | eval | checkpoints`.

## Steps and release
1. Plain-Python policy, shipped models, Watch and Race, with tests on Python 3.8.
2. Checkpoint store and browser, then Evaluate.
3. Train screen with presets, custom options and resume. Test on CPU only, on a GPU and on macOS (so far only tested on Linux).
4. Prebuilt wheels in the release workflow, a clean-install test, README section and GIF. Then PR and one `feat:` merge, which publishes **1.1.0**.

## Your call
- Release all at once, or steps 1-2 as 1.1.0 and training as 1.2.0? I suggest **two releases**: prebuilt wheels and PyTorch are the risky part.
- PyTorch, or a slower numpy-only trainer with a much smaller download? I suggest PyTorch, since that trainer already works.
