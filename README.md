# Hill Climb Race CLI

A hill climb racing game with real physics, right in your terminal. Python 3.8+ (Ubuntu 20.04 or newer), no dependencies, Linux and macOS.

![Gameplay](https://raw.githubusercontent.com/iam-shanmukha/hill-climb-race-cli/main/docs/demo.gif)

## Install

```
pipx install hill-climb-race-cli    # or: uv tool install hill-climb-race-cli
hillclimb
```

Plain `pip install hill-climb-race-cli` works inside a virtual environment. To run from a clone, use `./play`.

## Modes

- **Survival**: start with a Jeep in the Countryside. Earn coins, unlock stages and vehicles, buy upgrades.
  A broken neck or an empty tank ends the run.
- **Creative**: every stage and vehicle, fully upgraded, endless fuel, no dying. Gravity, power and grip are adjustable.

## Keys

| Key | Action |
|---|---|
| → D ↑ W | gas; in the air, nose up |
| ← A ↓ S | brake, then reverse; in the air, nose down |
| P / Esc, R | pause, restart (coins are kept) |
| U, T, V | creative: upright, jump 500 m ahead, swap vehicle |
| ↑↓, ←→ or Tab, Enter | menus: choose, switch column, drive or buy |
| Ctrl-C | quit |

Tipping backwards on a climb? Tap brake to drop the nose; tap gas to hold a wheelie on the back wheels. In creative a car
left on its roof is put back on its wheels after about a second.

Stages never end. They are split into phases that get steeper and pay a bonus, most of it the first time you reach them.
Flips pay 1,000 coins; long jumps pay too.

If the pedals feel sticky, your terminal cannot report key releases (typical over SSH or on Wayland without
kitty/foot/Ghostty/WezTerm). Try Settings > Pedals > "press to latch".

Needs at least 80x20 characters; a bigger window or smaller font looks better.
Progress is saved in `~/.local/share/hillclimb/save.json`.

## Tests

`pip install -e '.[test]' && pytest`

## Reinforcement learning

`rl/` trains a neural network to play, and lets you watch it learn and race in the terminal. See [rl/README.md](rl/README.md).

## Releases

Pushing to `main` releases automatically once the tests pass. The commit type decides the version:

| Commit | Example | Version |
|---|---|---|
| `fix:` or `perf:` | `fix: wheel sinks into ice` | 1.0.0 → 1.0.1 |
| `feat:` | `feat: add cave stage` | 1.0.0 → 1.1.0 |
| `feat!:` | `feat!: new save format` | 1.0.0 → 2.0.0 |
| `docs:`, `test:`, `ci:`, `chore:`, `refactor:` | `docs: fix typo` | no release |

## Credits

Inspired by the classic Hill Climb Racing. This is an unofficial fan project, not affiliated with or endorsed by Fingersoft.
All code and graphics are original.

MIT licensed.
