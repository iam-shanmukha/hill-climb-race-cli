# Reinforcement learning driver

Neural networks that learn to earn as many coins as possible with the Jeep on Countryside: one for the stock car, one for
every mix of upgrades, and a general driver for roads it has never seen. It is a development tool and not part of the published package.

New to reinforcement learning? [HOW_IT_WORKS.md](HOW_IT_WORKS.md) explains it step by step with this project.

## Setup

Needs Linux, a C compiler with OpenMP (`gcc`) and [uv](https://docs.astral.sh/uv/). A GPU is used when present.
Run everything from the repository root.

```
uv venv .venv-rl
uv pip install --python .venv-rl/bin/python numpy torch pytest
```

## Commands

Each starts with `.venv-rl/bin/python -m`:

| Command | What it does |
|---|---|
| `rl.watch` | The trained agent races in the real game. `--model FILE` picks the weights. |
| `rl.live` | Watch learning itself, from zero: cars crash, restart and improve. Trains until you quit, then saves. |
| `rl.train --minutes 10` | Fast training without pictures. Keeps the best version. |
| `rl.check` | Scores `model.npz` in the real game, without pictures. `--autopilot` scores the built-in driver. |
| `rl.career` | A whole career from an empty save in the real game: race, buy upgrades, race again. |
| `rl.roads` | Tests an agent on 100 roads it has never seen, next to the autopilot. |
| `pytest rl/tests` | Checks that the fast simulator equals the game. |

`rl.watch` and `rl.check` take `--kit 9,9,9,9`: engine, suspension, tyres and 4WD levels. Use it with
`--model rl/model_upgrades.npz` (`rl.check` takes the file without `--model`). `rl.train --upgrades 14` trains with random
mixes up to that level.

`rl.watch` and `rl.check` also take `--road 1000` (any number) for a random road, and `rl.train --roads 400` trains on
random roads. Seeds 1000-1099 are the test roads of `rl.roads`: never train on them.

`rl.watch` without `--model` shows the run in training if one saved in the last two minutes, otherwise `model.npz`.
Keys are shown on screen or in `--help`. None of these touch your own save file.

## Files

| Path | Content |
|---|---|
| `model_upgrades.npz` | The agent for upgraded cars (levels 0-14), from run `up-resume` |
| `model_general.npz` | The general driver for any road and upgrades 0-14, from run `gen-resume` |
| `model.npz` | The chosen agent for the stock car. Nothing overwrites it; copy a better `best.npz` over it by hand. |
| `runs/<name>/best.npz`, `latest.npz` | Weights for playing |
| `runs/<name>/best.pt`, `latest.pt` | Weights for continuing with `--resume` |
| `runs/<name>/log.csv` | Score history |
| `runs/live-<date>-<time>/` | One `rl.live` session |

`runs/` is not in git. Every run gets a new folder: `rl.train` refuses a `--name` that exists. `rl.live` saves only on
Q or Ctrl-C, so closing the terminal window loses that session.

## How it works

- **Simulator** (`sim.c`, `sim.py`): a C copy of the physics and career rules, about 970,000 decisions per second against
  roughly 160x real time for one Python race. Road, coins and cans come from the game's own code.
- **Sees** (`features.py`): 58 numbers: road shape from 4 m behind to 75 m ahead, speed, tilt, wheels, fuel, the next can
  and the next four coins, and the four upgrade levels.
- **Decides**: coast, gas or brake, 15 times per second of game time.
- **Learns** (`train.py`): PPO, two layers of 256. Rewarded for distance, coins (relative to local coin value), tricks and
  reaching cans; punished for crashing and running dry.
- **Practice starts**: 70% of training races begin somewhere between `--near` and `--far` metres, often at a can, so hard
  sections get enough practice. The rest begin at the start line.

If you change `physics.py`, `run.py`, `pickups.py` or `terrain.py`, change `sim.c` to match and run the tests. If you
change what the agent sees, change both `features.py` and `observe` in `sim.c`, and train again.

## Results

Eight races each in the real game; race 0 is a steady 60 fps, the others have uneven frames.

| Driver | Mean coins | Best | Crashes |
|---|---|---|---|
| Built-in autopilot | 59,449 | 62,108 | 1 of 8 |
| `tricks` (more reward for tricks) | 120,983 | 158,723 | 1 of 8 |
| `legs` (practice at 2.3-6.5 km) | 150,118 | 160,279 | 0 of 8 |
| **`round3`** (from `legs`, double crash penalty), now `model.npz` | **163,090** | **163,772** | **0 of 8** |

Two further runs (`wall-a`, `wall-b`) did not improve on `round3`.

What limits the score is fuel: late cans are 330 m apart and a tank lasts 34 seconds at full gas.

### With upgrades

`model_upgrades.npz` continued from `round3` for 15 minutes with random upgrades. 64 simulated races per kit:

| All four parts at level | Mean coins | Mean distance | Crashes |
|---|---|---|---|
| 0 | 140,507 | 4,867 m | 0% |
| 3 | 383,306 | 7,964 m | 34% |
| 6 | 644,574 | 10,979 m | 9% |
| 9 | 721,588 | 11,836 m | 0% |
| 12 | 715,262 | 11,804 m | 2% |

In the real game level 9 earned 721,919 on average over 8 races without a crash. `round3` without retraining earned under
8,000 at level 9. The next fuel wall is near 11.8 km.

### Careers

`rl.career` lets `model.npz` drive until something is bought, then `model_upgrades.npz`. The buyer is a search, not a
network: it races affordable mixes in the simulator and takes the best paid one that crashes in at most 2% of races.

| Career | Race 1 | Race 2 | Race 3 |
|---|---|---|---|
| seed 0 | 162,845 with 0/0/0/0 | 710,468 with 6/9/12/3 | 679,473 with 11/14/12/5 |
| seed 1 | 157,259 with 0/0/0/0 | 710,963 with 4/12/9/3 | 685,004 with 11/12/10/5 |
| seed 2 | 163,528 with 0/0/0/0 | 711,892 with 9/10/7/10 | not run |

No race crashed. Race 3 pays less because the game pays a quarter for phases reached before.

### Unseen roads

`rl.roads` uses 100 roads made by the Countryside recipe with other seeds. In the simulator:

| Driver | Stock car: coins, crashes | Level 9: coins, crashes | Home road, level 9 |
|---|---|---|---|
| Built-in autopilot (one race per road) | 21,647, 44% | 56,949, 80% | 21,495 |
| `model.npz` / `model_upgrades.npz` | 26,210, 72% | 128,107, 76% | 719,982 |
| `gen-zero`, trained from nothing | 41,721, 8% | 282,344, 15% | 542,088 |
| **`gen-resume`**, from `far-14`, now `model_general.npz` | **72,219, 16%** | **417,699, 15%** | 588,269 |

The real game agrees, with one race on each of the 100 roads:

| Driver | Stock car: coins, crashes | Level 9: coins, crashes |
|---|---|---|
| `model.npz` / `model_upgrades.npz` | 23,988, 69% | 150,543, 68% |
| **`model_general.npz`** | **72,207, 16%** | **417,216, 17%** |

The home-road drivers had largely memorised their road. Both general drivers trained for 20 minutes on 400 random roads
that include neither the test roads nor the home road. Results for a single road are noisy: some have a spot that decides
between a crash and a long race.

`far-14` and `far-20` (15 minutes more on the home road, practice up to 14 km) passed the 11.8 km wall with a strong
engine: `far-14` reached 13,156 m and 841,931 coins with kit 14/9/9/9, but crashed in 2 of 6 races. In careers with safe
upgrades it earned about 1% less than `model_upgrades.npz`, which therefore stays the choice for the home road.
