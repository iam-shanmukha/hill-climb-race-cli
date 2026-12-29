# How the driver learns

This document teaches reinforcement learning (RL) through one example: the neural network in `rl/` that learns to play
this repository's Hill Climb game. It assumes you can read Python and C and have never done RL.

The agent plays one stage (Countryside) with one car (the stock Jeep, no upgrades), and tries to earn as many coins as
possible before it crashes or runs out of fuel.

This describes the stock-car agent. Later the network was also given its four upgrade levels (inputs 54-57), so it now
sees 58 numbers and has 1,024 more weights in each of its two parts; `model.npz` still uses the first 54. The upgrade
results and the buyer are in [README.md](README.md).

Contents:

1. The idea
2. One decision, end to end
3. The reward
4. How it learns
5. Settings you can turn
6. The fast simulator
7. Practice starts
8. Case study: the training rounds
9. Reading the logs and the live screen
10. Limits and next steps
11. Experiments, and a glossary

## 1. The idea

Nobody tells the network how to drive. It is given a view of the situation, it picks a pedal, the game moves on, and it
gets a number saying how good that moment was. It repeats this hundreds of millions of times and shifts its behaviour
towards choices that led to bigger numbers.

```mermaid
flowchart LR
    A["agent<br/>(neural network)"] -- "action: coast, gas or brake" --> G["game<br/>(physics and rules)"]
    G -- "observation: 54 numbers" --> A
    G -- "reward: one number" --> A
```

The difficulty is that results arrive late. Flooring the gas now may tip the car over two seconds later, or leave it
16 m short of a fuel can four minutes later. Most of RL is about working out which earlier choices deserve the credit
or the blame.

This differs from ordinary supervised learning in two ways. There is no list of correct answers, only scores. And the
training data is produced by the agent itself: a better driver reaches places a worse one never saw, so the data
changes as the agent learns.

| RL term | What it means here |
|---|---|
| Agent | The network plus the rule for picking a pedal from its output |
| Environment | The game: physics, road, coins, cans, fuel and crash rules |
| State | Everything the game holds: every position, velocity, timer and collected coin |
| Observation | The 54 numbers the agent is shown, a summary of the state |
| Action | Coast, gas or brake, held for 4 frames (1/15 s at 60 fps) |
| Reward | A number computed after each action (section 3) |
| Episode | One life: from a start until a crash, out of fuel, or the 300 s training time limit |
| Policy | The function from observation to action probabilities |
| Return | The sum of later rewards, with far-off ones counted less |
| Value | A prediction of the return from the current observation |
| Discount (gamma) | How much less a reward counts for each decision it is delayed; 0.998 here |
| Rollout | A batch of experience collected before the network is updated: 64 decisions from each of 2048 cars |
| Checkpoint | The network weights saved to disk (`best.pt`, `latest.pt`) |

## 2. One decision, end to end

This section follows a real decision: the saved agent (`rl/model.npz`) in the real game at a steady 60 fps, 3,300 m
down the road, on the long climb after the can at 3,270 m.

### 2.1 What it sees: 54 numbers

The function `observe` in `rl/features.py` builds the list. `observe` in `rl/sim.c` builds the same list for training.
Numbers are divided by typical sizes so that most land roughly between -3 and 3. Networks learn badly when one input is
in thousands and another in thousandths.

| Index | Content | Value in our example |
|---|---|---|
| 0-24 | Road shape: at 25 offsets from 4 m behind to 75 m ahead, height difference / (distance + 1) | rises ahead, then falls |
| 25-26 | Height of the car above the road, in two scalings | 0.70, 0.11 |
| 27-28 | Forward speed / 15, vertical speed / 10 | 0.50, 0.53 (7.4 m/s, 5.3 m/s) |
| 29-31 | Sine and cosine of the tilt, rotation speed / 4 | 0.63, 0.78, -0.02 (nose up) |
| 32-34 | Rotation since take-off, time in the air, body touching ground | 0, 0, 0 |
| 35-40 | Rear and front wheel: touching ground, spin, suspension position | 1.0, 0.60, 0.64, 1.0, 0.61, 0.08 |
| 41-42 | Fuel left as a share of the tank, tank empty | 0.89, 0 |
| 43 | Distance to the next can / 300 | 1.00 (300 m) |
| 44 | Distance to the can / seconds of fuel left (capped at 45), / 15 | 0.66 (needs 9.9 m/s) |
| 45 | log(1 + distance / 500) | 2.03 |
| 46-53 | Next four coins: distance / 20, and height difference / (distance + 2) | 0.93, -0.29, ... |

Two of these are worth a remark. Index 44 is a hand-made hint: it is the average speed needed to reach the next can at
full gas. The network could work that out from indices 41 and 43, but giving it directly saves it the effort. Index 45
tells the agent roughly where it is, which also lets it learn habits for particular places on this one road.

The agent cannot see the whole state. It does not see the road more than 75 m ahead or the timer that ends a run on an
empty tank. This is normal: an observation only has to carry enough to choose well.

### 2.2 What the network does

The network is two hidden layers of 256 units with `tanh` between them (class `Net` in `rl/train.py`):

```
54 numbers -> [256, tanh] -> [256, tanh] -> 3 scores        policy network, "pi"    80,643 weights
54 numbers -> [256, tanh] -> [256, tanh] -> 1 number        value network, "v"      80,129 weights
```

The two networks share nothing. Only the policy network is needed to drive, so only it goes into the `.npz` file.

The three outputs are called **logits**: unbounded scores, one per action. **Softmax** turns them into probabilities
(exponentiate each, divide by the total):

| Action | Logit | Probability |
|---|---|---|
| coast | -2.85 | 0.11% |
| gas | 4.00 | 99.86% |
| brake | -4.10 | 0.03% |

It is sure here: full gas up the hill. Earlier in the same race, 60 m from the start and already at 15.5 m/s, the same
network preferred to coast (95.2% coast, 0.9% gas, 3.9% brake).

### 2.3 Sampling while training, best action while racing

During training, the action is **sampled**: drawn at random according to the probabilities (`experience` in
`train.py`, `dist.sample()`). A 0.1% action really is tried about once in a thousand times. This is **exploration**.
Without it the agent would only ever repeat what it already believes, and never find out that something else works
better.

While racing, the highest score is always taken (`argmax`, in `Policy.__call__` in `features.py` and in `evaluate` in
`train.py`). Exploration is for finding out; a race is for using what was found.

The pedal is then held until the next decision. In the real game, `Driver` makes a new decision every 4/60 s of game
time, whatever the frame rate. Over the full example race that was 7,849 decisions: gas 5,974 times, coast 1,029,
brake 846. Brake matters in the air too, where it drops the nose.

## 3. The reward

The reward is the only thing that says what "good" means. The agent will maximise what you wrote, which may not be
what you meant. It is computed in `sim_step` in `sim.c`, with weights from `WEIGHTS` in `train.py`.

| Term | Weight | When it is paid |
|---|---|---|
| Distance | 0.05 per metre | For each new metre; rolling back and forth earns nothing |
| Coins | 0.3 x coins / local coin value | When coins are picked up |
| Tricks (air time and flips) | 0.3 x bonus / local coin value, capped per decision (2 unless `--tricks` says otherwise) | On landing a long jump, or completing a flip |
| Fuel can | +5 | When a can is collected |
| Crash | -10 (`--crash`) | When the driver's head hits the road |
| Out of fuel | -5 | When the tank is empty and the car has stopped getting further |

The phase bonus that the game pays at certain distances is not in the reward. The distance term stands in for it.

### Why divide by the local coin value

Coins are worth more further down the road:

| From (m) | 0 | 150 | 400 | 900 | 1,800 | 3,500 | 7,000 |
|---|---|---|---|---|---|---|---|
| Coin value | 5 | 10 | 25 | 50 | 100 | 250 | 500 |

If the reward were raw coins, one coin at 4 km would outweigh fifty at the start. Rewards would grow from single
digits into the hundreds along one run, which makes the value network's job much harder, and the rare large numbers
would dominate every update. Dividing by the local value makes "picked up an ordinary coin" worth 0.3 anywhere.

### Worked example

Take one decision at 3,700 m, where the coin value is 250. The car moves 0.6 m forward and picks up one coin.

```
distance:  0.05 x 0.6          = 0.03
coin:      0.3 x 250 / 250     = 0.30
reward                         = 0.33
```

The last coin of a group is sometimes worth five times as much: 0.3 x 1250 / 250 = 1.5. Reaching a can gives 5. A
330 m leg between late cans gives 0.05 x 330 = 16.5 from distance alone. A crash costs 10, or 200 m of progress.

Now a trick. A 1.5 s jump pays 60 x 1.5 x 1.5 = 135 coins in the game. At 3,700 m the reward is 0.3 x 135 / 250 = 0.16.
Near the start, where the coin value is 5, the same jump would give 0.3 x 135 / 5 = 8.1, which the cap cuts to 2.

The cap has a consequence that matters later. A flip pays 1,000 coins, so its reward is 0.3 x 1000 / unit. Past
3,500 m that is at most 1.2, already under the cap of 2. Raising the cap changes nothing for a flip out there.

### Reward is not score

One full race of the saved agent in the real game, at a steady 60 fps:

| Source | Coins in the game score | Reward |
|---|---|---|
| Coins picked up | 130,020 | 292 |
| Phase bonuses | 22,750 | 0 (not rewarded) |
| Air time | 10,191 | 58 |
| Flips | 0 | 0 |
| Distance, 5,231 m | (not scored) | 262 |
| Cans | (not scored) | 100 |
| Ran out of fuel | (not scored) | -5 |
| **Total** | **162,961** | **707** |

The gap matters. Training maximises the right column, and you care about the left one. A late coin scores 50 times
what an early coin does, but earns the same reward. A policy could in principle gain reward while losing score.

That is why the two are kept apart: the reward drives learning, and `evaluate` in `train.py` judges the agent by real
game coins from the start line. `best.npz` is chosen by coins, never by reward.

The distance and can terms are **reward shaping**: hints that pay for progress towards the goal, so the agent does not
have to stumble on a high coin total by luck.

## 4. How it learns

### 4.1 Return and discount

A choice should be judged by everything that follows it, not only the next reward. The **return** is that sum, with
each later reward multiplied by gamma once per decision of delay:

```
G_t = r_t + gamma x r_(t+1) + gamma^2 x r_(t+2) + ...
```

Here gamma is 0.998 (`GAMMA` in `train.py`) and there are 15 decisions per second of game time:

| Delay | Weight of a reward |
|---|---|
| 4.3 s (one rollout, 64 decisions) | 0.88 |
| 10 s | 0.74 |
| 23 s | 0.50 (the half-life) |
| 30 s | 0.41 |
| 34 s (a full tank at full gas) | 0.36 |
| 1 minute | 0.17 |

A rule of thumb is that the agent looks about 1 / (1 - gamma) = 500 decisions ahead, or 33 s. That is about one leg
between cans. In the example race the total reward was 707, but the return seen from the start line was only 68: most
of the race is too far away to count there.

A gamma close to 1 makes the agent patient, but returns become large and noisy and harder to predict. A small gamma
makes learning easier and the agent short-sighted.

### 4.2 The value network

A return on its own does not say whether a choice was good. A return of 40 is poor on an easy stretch with a full tank
and excellent just before a likely crash. We need a baseline: **how well do we usually do from here?**

That is the **value**, V(observation): the expected return if the agent carries on as it currently behaves. The second
network learns it from experience, by being nudged towards the returns that actually happened.

### 4.3 Advantage and GAE

The **advantage** says how much better things went than expected. The simplest estimate looks one step ahead:

```
delta_t = r_t + gamma x V(next) - V(now)
```

Example with made-up numbers: V(now) is 40, the car grabs a coin (r = 0.3), and the next observation is valued at 40.2.
Then delta = 0.3 + 0.998 x 40.2 - 40 = 0.42. Positive: slightly better than usual, so make that action more likely. If
instead the head hits the road (r = -10, nothing follows), delta = -10 - 40 = -50. Strongly negative: make it less
likely.

One step is cheap and low in noise, but it trusts the value network completely, and that network is wrong early on.
Adding up many real rewards trusts it less but picks up all the luck of what happened afterwards. **Generalised
Advantage Estimation (GAE)** blends the two with a second number, lambda (0.95):

```
A_t = delta_t + gamma x lambda x A_(t+1)        (A is cut to zero across the end of a life)
```

With lambda 0 you get the one-step estimate; with lambda 1, the full sum of real rewards. Here gamma x lambda = 0.948,
so a surprise is credited mostly to the decisions in the last second or so before it (half weight after 13 decisions).
Longer-range credit travels through the value network: it learns that a situation is bad, and then the decisions that
lead into that situation get negative advantages.

This is `advantages` in `train.py`:

```python
for t in reversed(range(len(rew))):
    alive = 1.0 - done[t]
    following = last if t == len(rew) - 1 else val[t + 1]
    run = rew[t] + GAMMA * following * alive - val[t] + GAMMA * LAMBDA * alive * run
    adv[t] = run
```

`last` is the value of the observation just after the rollout. The rollout ends mid-drive for most cars, and `last`
stands for everything still to come. The value network's training target is `adv + val` (see `learn`).

One special case: hitting the 300 s time limit is not a failure. `experience` adds `GAMMA * value` to the reward of a
timed-out car, so that stopping the clock is not learned as something bad. It uses the value of the last observation
acted on, not of the one after it, which is a small approximation.

### 4.4 PPO

**Proximal Policy Optimisation (PPO)** is the rule for changing the policy. The intuition:

- Actions with positive advantage should become more probable, those with negative advantage less probable.
- The experience was collected by the current policy. Once you change the policy a lot, that experience no longer
  describes what the new policy would do. So do not change much per batch.

PPO measures the change with a ratio, for the action that was actually taken:

```
ratio = probability under the policy now / probability when the action was taken
```

and maximises

```
gain = average of  min( ratio x A,  clip(ratio, 0.8, 1.2) x A )
```

The clip removes any further reward for moving once the probability has changed by 20% in the helpful direction. It is
a brake on over-reacting to one batch. It is not a hard limit: nothing forces the ratio to stay inside the range.

The full loss that is minimised has three parts:

```
loss = - gain                          make good actions more likely
       + 0.25 x (V - target)^2         make the value prediction accurate
       - entropy_weight x entropy      do not become certain too early
```

**Entropy** measures how spread out the probabilities are: 0 when one action is certain, ln 3 = 1.10 when all three are
equal. Subtracting it from the loss rewards keeping some doubt, which keeps exploration alive.

This is `update` in `train.py`:

```python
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
```

Two details. Advantages are rescaled within each minibatch to average 0 and spread 1, so "good" means better than the
others in this batch, and the step size does not depend on the size of the rewards. And `clip_grad_norm_` limits the
length of the whole gradient, policy and value together, so a very large value error also shrinks the policy's step.

### 4.5 One lesson, in numbers

The main loop repeats: collect a rollout, learn from it, forget it. Call one repetition a lesson (the live screen
does).

| Quantity | Value |
|---|---|
| Cars | 2,048 |
| Decisions per car per lesson | 64 (4.3 s of game time) |
| Decisions per lesson | 2,048 x 64 = 131,072 |
| Game time per lesson | about 2.4 hours, summed over cars |
| Minibatch | 16,384 decisions |
| Minibatches per pass | 8 |
| Passes (epochs) over the data | 4 |
| Gradient steps per lesson | 32 |
| Lessons in run `round3` (9.7 min) | 1,401, about 184 million decisions |

A **minibatch** is the slice of data used for one gradient step, and an **epoch** is one pass over all of it. Reusing
each decision 4 times is what the clipping makes safe. After the lesson the data is thrown away, because it came from
a policy that no longer exists. PPO is therefore called **on-policy**.

## 5. Settings you can turn

"Flag" settings are options of `rl.train`. The others need a code edit. Values are today's defaults; section 8 lists
what each past run used. The "too high / too low" columns are general RL behaviour, not measurements from this project.

### Flags

| Flag | Value | What it does | Too high | Too low |
|---|---|---|---|---|
| `--minutes` | 15 | Training length. Also sets the pace of the two fades below | Wasted time on a plateau | Stops while still improving |
| `--cars` | 2048 | Cars driven at once | Fewer lessons per minute | Narrow, noisy batches |
| `--steps` | 64 | Decisions per car per lesson | Slow, infrequent updates | Credit relies almost wholly on V |
| `--lr` | 4e-4 | Learning rate: size of each gradient step | Unstable, can collapse | Crawls |
| `--entropy` | 0.005 | Weight of the exploration bonus | Stays random, sloppy driving | Settles early on a habit |
| `--width` | 256 | Units per hidden layer | Slower, needs more data | Cannot express the skill |
| `--near` | 0 | Nearest practice start, metres | Early road gets less practice | (0 is the start) |
| `--far` | 5000 | Farthest practice start, metres; 0 turns practice off | Practice spread thin | Far road never practised |
| `--crash` | 10 | Penalty for a crash | Timid: slow, then runs dry | Reckless |
| `--tricks` | 2 | Cap on trick reward per decision | Risky jumps for reward | Jumps ignored |
| `--threads` | 10 | CPU threads for the simulator | Threads fight each other | Simulator idles cores |
| `--seed` | 0 | Starting point of the random numbers | No "right" value | |
| `--eval-every` | 50 | Lessons between test races | Coarse history, peaks missed | Time lost to testing |
| `--resume` | none | A `.pt` file to start from | | |
| `--name` | date and time | Run folder; must not exist | | |

The learning rate and entropy weight both fade as the run goes on (`main` in `train.py`):
`lr x max(0.05, 1 - elapsed/minutes)` and `entropy x max(0.1, 1 - elapsed/minutes)`. Big steps and much exploration at
the start, fine adjustment at the end. Because the fade follows the clock, a 20 minute run is not a 10 minute run plus
10 more minutes, and a busy machine gets fewer lessons out of the same schedule.

### Set in code

| Setting | Value | Where | What it does | Too high | Too low |
|---|---|---|---|---|---|
| `GAMMA` | 0.998 | `train.py` | How far ahead rewards count | Noisy, hard-to-learn values | Short-sighted |
| `LAMBDA` | 0.95 | `train.py` | Real rewards versus V in the advantage | Noisy | Biased by V's mistakes |
| `CLIP` | 0.2 | `train.py` | How far one batch may move the policy | Unstable | Slow |
| Value weight | 0.25 | `update` | Weight of the value error | Crowds out the policy | Poor baseline |
| Gradient limit | 0.5 | `update` | Longest allowed gradient | Spikes get through | All steps tiny |
| Epochs | 4 | `learn` | Passes over each rollout | Over-fits one batch | Wastes data |
| Minibatch | 16,384 | `learn` | Decisions per gradient step | Few updates | Noisy updates |
| Adam epsilon | 1e-5 | `main` | Numerical detail of the optimiser | Damps small steps | Little effect |
| Per metre | 0.05 | `WEIGHTS` | Pay for progress | Coins ignored | Weak guidance early |
| Per coin | 0.3 | `WEIGHTS` | Pay for coins | Detours for coins, runs dry | Coins ignored |
| Out of fuel | 5 | `WEIGHTS` | Penalty for running dry | Every run ends this way, so mostly noise | Little effect |
| Per can | 5 | `WEIGHTS` | Pay for reaching a can | Rushes, skips coins | Fuel matters only via distance |
| `LIMIT` | 300 s | `train.py` | Cuts off long training lives | Stale cars | Never practises long runs |
| Start-line share | 0.3 | `main` | Lives that begin at 0 m | Far road starved | Forgets how to start |
| At-can share | 0.4 | `reset` in `sim.c` | Practice starts moved to the next can | Less practice mid-leg | Legs rarely practised whole |
| Frames per decision | 4 | `Sim.step` | Reaction time | Sluggish | Credit harder to assign |

## 6. The fast simulator

RL is hungry: the best runs here used hundreds of millions of decisions. One race in the Python game runs at about 160
times real time, which is about 2,400 decisions per second. `rl/sim.c` is a C copy of the physics and career rules,
with many cars in parallel threads. The README quotes about 970,000 decisions per second for it. A whole training run,
including the network and the test races, averaged about 315,000 per second in `round3`.

A copy is dangerous. If it differs from the game, the agent learns to exploit a game that does not exist. **Parity**
(the two giving the same results) is protected like this:

- `sim.c` follows the Python line by line, in the same order, with the same double-precision numbers.
- It is compiled with `-ffp-contract=off`, which stops the compiler fusing a multiply and an add into one instruction
  that rounds differently from Python.
- Road, coins and cans are not rewritten. `Track` in `sim.py` produces them with the game's own code.
- `rl/tests/test_parity.py` drives both side by side with identical pedals and frame times, and compares coins,
  position, angle, fuel and how the run ended. For two-wheeled cars it also compares the 54 observations.

What the tests do not cover: the reward, practice starts, `sim_step` itself, and road past 3,000 m.

Training on the GPU and racing with plain numpy (`Policy`) are also two implementations of the same network.

### Uneven frame times

The road is always the same, and physics with fixed frames is repeatable. An agent could then learn a precise script:
"at this spot, exactly these pedals". That script would fail in a real terminal, where frames arrive unevenly.

So in training, `reset` in `sim.c` gives each life its own base frame time between 1/62 and 1/48 s, and `sim_step`
varies every frame by up to 8% around it. The same situation never plays out quite the same way, so only behaviour that
tolerates small differences gets rewarded. `rl.check` uses the same kind of uneven frames for races 1 to 7.

One difference remains. In the simulator a decision lasts 4 frames, however long those are. In the real game `Driver`
decides every 4/60 s of game time. With slow frames the simulator's agent therefore reacts less often than the real one.

## 7. Practice starts

If every life begins at 0 m, the only way to practise the road at 4 km is to drive 4 km first. A new agent crashes
within a few hundred metres. Even a decent one spends most of each life on road it already handles, and the lives that
end at a hard spot give it very little experience of what lies beyond.

The fix is to start some lives further down the road. This is a simple form of **curriculum learning**: choosing what
the learner practises. It is possible only because we control the simulator.

`reset` in `sim.c` does it:

- 30% of lives begin at the start line (hard-coded as `p_start` 0.3 in `main`).
- 70% begin at a random point between `--near` and `--far`.
- 40% of those are moved forward to the next can (which may lie a little beyond `--far`), so a whole leg is practised.
- A practice car starts rolling at 0 to 14 m/s, with the fuel a reasonable driver would have left: the tank minus the
  time since the last can at an assumed 9 to 17 m/s, never under 4 s.

A car started at a can collects it on its first decision: the tank fills and the agent is paid +5 whatever it did.

The window has to be chosen with care. Practising somewhere the agent cannot yet survive teaches little. In the first
runs, starts spread over 0-10,000 m did worse than 0-5,000 m (section 8). And the start-line share stays, because the
score is measured from the start, and skills that are no longer practised fade.

## 8. Case study: the training rounds

The method each time: see a symptom, diagnose it, form a hypothesis, change something, measure.

### 8.1 What changed

| Run | From | Min. | Practice (m) | lr | Entropy | Crash | Trick cap | Seed |
|---|---|---|---|---|---|---|---|---|
| `smoke` | zero | 1 | 0-10,000 | default | default | default | default | default |
| `far10` | zero | 8 | 0-10,000 | default | default | 10 | 2 | 0 |
| `far5` | zero | 8 | 0-5,000 | default | default | 10 | 2 | 1 |
| `legs` | `far5` best | 10 | 2,300-6,500 | 3e-4 | 0.005 | 10 | 2 | default |
| `tricks` | `far5` best | 10 | 2,300-6,500 | 3e-4 | 0.01 | 10 | 10 | 1 |
| `round3` | `legs` best | 10 | 1,700-7,500 | 2e-4 | default | 20 | default | 2 |
| `wall-a` | `round3` best | 10 | 4,400-6,500 | 2e-4 | 0.005 | 15 | default | 4 |
| `wall-b` | `round3` best | 10 | 4,400-6,500 | 4e-4 | 0.015 | 15 | default | 5 |

Code changes between `far5` and `legs` (and so in every later run): a reward of 5 per can, 40% of practice starts moved
to a can, the `--near` option, and a time limit of 300 s instead of 180 s.

| Run | Best test score (64 simulated races) | Real game, mean of 8 races | Crashes in those 8 |
|---|---|---|---|
| Built-in autopilot | - | 59,449 | 1 |
| `smoke` | 35,940 | not measured | |
| `far10` | 62,632 | not measured | |
| `far5` | 64,718 | not measured | |
| `legs` | 146,037 | 150,118 | 0 |
| `tricks` | 138,697 | 120,983 | 1 |
| `round3` | 162,828 | 163,090 | 0 |

Read all of this with caution. Each setting was run once. Several things changed at once between rounds. The "best" is
the highest of many noisy 64-race tests, which flatters it. The differences are evidence, not proof of cause.

### 8.2 From zero

`far10` and `far5` learned from nothing. Their first tests crash every time at about 300 m. Within about two minutes
both passed 44,000 coins, and both finished near 63,000 to 65,000, about the level of the built-in autopilot. `far5`
ended higher and with fewer crashes (12% against 23% in the last test), so the narrower window was kept.

### 8.3 The fuel wall, and `legs`

**Symptom.** Scores flattened around 3.4 km.

**Diagnosis.** 512 simulated races with `far5`: 92% ended out of fuel and 8% in a crash, mostly around 3.5 km. The leg
from the can at 3,270 m to the one at 3,600 m has a 38 m climb. The fastest car took 34.0 s over it. The stock tank
lasts 34 s at full gas (idling burns 0.8 as fast). Looking only at the score would not have shown this; counting where
and how cars ended did.

**Hypothesis.** This leg can be driven faster, but the agent sees it too rarely to learn how, and nothing rewards
reaching a can strongly enough.

**Change.** Practise from 2,300 to 6,500 m, start often at cans, pay 5 per can.

**Result.** The median time for that leg fell to 32.0 s (31.0 s after `round3`). The test score more than doubled, and
the real game gave 150,118.

Note that `legs` started from a trained network. **Resuming** reuses the weights, so the driving skill is kept and only
needs adjusting. The optimiser's memory is not saved and starts fresh.

### 8.4 `tricks`: a side experiment that did not work

**Idea.** Flips pay 1,000 coins, so encourage them. Cap raised from 2 to 10, entropy doubled to explore more.

**Result.** No agent landed a flip in the checked races, and the score was lower than `legs`.

The arithmetic in section 3 shows a limit of this test. Past 3,500 m a flip's reward is 1.2, below even the old cap.
Between 1,800 and 3,500 m the new cap raised it from 2 to 3. It raised it much more only closer to the start, and on
large jumps. So this run does not show that flips cannot be learned. It shows that this change, plus more entropy and a
new seed, did not produce them and did not help.

### 8.5 `round3`

**Symptom.** `legs` was good, and its tests still showed crashes now and then.

**Change.** Crash penalty 20, a wider window (1,700-7,500 m), a lower learning rate for finer adjustment.

**Result.** 162,828 in tests and 163,090 in the real game, 0 of 8 crashed. In 512 simulated races there were 2 crashes.
Its weights are now `rl/model.npz`. The log also shows the runs becoming alike: the worst of 64 test races rose from
about 25,000 to about 157,000.

Every `round3` race ends dry at about 5,232 m. The next can is at 5,250 m and is collected within 1.9 m, so the car is
about 16 m short.

### 8.6 `wall-a` against `wall-b`

The question: can the agent find those last metres? Both runs resume from the same `round3` weights with the same
window and crash penalty. They differ in how boldly they change.

| | `wall-a` | `wall-b` | What the difference means |
|---|---|---|---|
| Learning rate | 2e-4 | 4e-4 | b takes steps twice as large |
| Entropy weight | 0.005 | 0.015 | b is pushed three times harder to keep trying other actions |
| Seed | 4 | 5 | Different random actions, starts and frame times |

The reasoning for `wall-b`: the agent's habits are by now very firm, as in the 99.86% of section 2. Passing 5,250 m may
need a habit changed somewhere along the way, and a policy that almost never tries anything else cannot discover that.
`wall-a` is the careful refinement to compare it with. The seed differs too, so one pair of runs cannot separate the
effect of the settings from luck.

**The first log rows** (test score, crash share):

| Test after lesson | `wall-a` | `wall-b` |
|---|---|---|
| 1 | 161,602, 0% | 161,967, 0% |
| 51 | 88,101, 88% | 112,340, 19% |
| 101 | 112,303, 58% | 153,412, 0% |

Both fell sharply by the second test and had recovered part or most of it by the third. A drop right after resuming
is not surprising, for these reasons (none of them was isolated by a measurement):

- The optimiser starts with no memory. Adam scales each step by recent gradient history, so with none, its first steps
  are about the full learning rate in every weight, however small the gradient.
- The learning rate jumps back up. `round3` ended at a small fraction of its starting rate.
- The data changes. Practice moved to 4,400-6,500 m, so the updates come mostly from there, while the test still drives
  from 0 m. Changes that suit the far road can disturb the early road.
- The value network was fitted to another mix of situations and another crash penalty.
- A firm policy is fragile. A small shift in the scores of one critical decision can turn a clean pass into a crash.

A drop is not automatic: the earlier resumed runs show nothing this large at their test points. Also note that `wall-a`,
with the smaller learning rate, fell further than `wall-b`. That is the opposite of what the learning rate alone would
suggest, and a good reminder of how much one seed can do.

**What the outcomes would tell us**, judged by `rl.check` on each `best.npz` and by the distance column:

| Outcome | Reading |
|---|---|
| Only `wall-b` passes 5,250 m | More exploration or larger steps probably mattered; repeat with other seeds |
| Only `wall-a` passes | Careful refinement was enough; `b` was too disruptive, or unlucky |
| Both pass | The extra practice was probably what mattered |
| Neither passes, scores recover to about 163,000 | The stock Jeep may be near its limit for this kind of training |
| Either ends clearly below the start and still crashes | The disturbance was not repaired in 10 minutes |

One trap: `best.npz` is the highest test score, and the very first test (one lesson after `round3`) already scored about
162,000. A `best.npz` from that row is `round3` in all but name. Look at which row the best came from.

**Result: neither passed, and both ended worse than they started.**

| | `wall-a` | `wall-b` |
|---|---|---|
| Best test (the first row in both) | 161,602 | 161,967 |
| Last test: coins | 114,490 | 82,925 |
| Last test: distance | 4,439 m | 3,873 m |
| Last test: crashes | 6% | 86% |
| Real game, `best.npz`, mean of 8 | 162,866 | 162,646 |

The real-game scores look fine only because of the trap above: both `best.npz` files are `round3` after one more lesson.
`round3` therefore stays the chosen agent. The training itself did harm, and more so with the bolder settings. A likely
reason is the narrow window: with practice from 4,400 m on, only the 30% of lives that begin at the start line still
practised the road before it, and `wall-b` ended up crashing on that road. This was not isolated by a separate run.

**Can the last leg be done at all?** A direct test put 4,096 cars just before the can at 4,920 m, rolling at 0 to 14 m/s,
and repeated that with five sets of weights (`round3`, and the best and last of both wall runs) and three levels of
randomness. Of about 61,000 attempts none reached the can at 5,250 m. The farthest stopped at 5,240 m, and the can is
collected from about 5,248 m. The road explains it: from 5,160 m to 5,250 m it climbs 41 m, at the very end of the leg,
when the tank is nearly empty.

This is strong evidence that these drivers cannot do it, but not proof that no driver could: all five descend from the
same network and drive alike. A faster arrival than 14 m/s was not tried either.

## 9. Reading the logs and the live screen

### 9.1 `log.csv`

Each run writes `rl/runs/<name>/log.csv`, one row per test. A test (`evaluate`) is 64 races from the start line with
uneven frames and the best action every time, at most 30 minutes of game time each.

| Column | Meaning |
|---|---|
| `minute` | Real time since training started, when that lesson began |
| `decisions` | Training decisions so far |
| `coins` | Mean game score of the 64 races. `best.npz` is the highest of these |
| `coins_median` | The middle race: what a typical race scores |
| `coins_min`, `coins_max` | Worst and best race |
| `distance` | Mean distance in metres |
| `crash`, `dry` | Share of races that ended each way (0 to 1) |
| `minutes` | Mean length of a race in game minutes, not training time |

How noisy is one test? Compare the same weights tested twice with one lesson of training between: the best row of
`legs` was 146,037 and the first row of `round3` was 139,205. Do not read meaning into differences of that size. In the
8-race real-game check, `legs` scored 150,118 and `tricks` 120,983, although their best tests were much closer.

| Pattern | What it looks like | Example or action |
|---|---|---|
| Learning | `coins` and `distance` trend up over several rows | `far5` in its first minutes |
| Plateau | Flat mean for many rows; often a fixed distance and `dry` near 1 | `round3` after about 7 minutes. Change something |
| Noise | One row dips, the next recovers | `round3` at 2.08 minutes. Wait |
| Collapse | A large fall that lasts, often with `crash` jumping | A lower lr helps. `best.pt` still holds the good weights |
| Overfitting | Tests stay high while `rl.check` on the same weights is much worse | See below |

**Overfitting** means doing well on what was practised and badly elsewhere. Here the agent is meant to know this one
road, so knowing it is fine. The harmful kind would be depending on details of the simulator or exact timing. The check
is to run `rl.check`, which uses the real game. For `round3` the two agree (162,828 and 163,090). Compare `coins_median`
with `coins` as well: a high mean with a low `coins_min` means the agent is good but unreliable.

### 9.2 The live screen

`.venv-rl/bin/python -m rl.live` trains from zero while you watch (`rl/live.py`). It is for seeing learning happen. It
uses 1,024 cars, fixed learning rate and entropy, no practice starts, no 300 s time limit and a minibatch of 8,192, so it is not the same
training as `rl.train`.

| On screen | Meaning |
|---|---|
| `lesson` | Updates done so far (one every 64 decisions) |
| `driven ... hours` | Game time summed over all cars |
| `✖ crashed`, `▽ out of fuel` | Total lives ended each way |
| `last N lives: m, coins` | Averages over the latest finished lives, up to 400 |
| `progress` bar | That average distance, lesson by lesson |
| `farthest` | The longest distance any car has reached |
| `leader` / `following car` | Which car the camera tracks, and how many lives it has had |
| `cars` strip | Where cars are now, along the whole road |
| `failures` strip | Where crashes and empty tanks have happened (square-root scale) |

The cars sample their actions, so they drive worse than the same network would in a race. Keys: F faster, S slower,
Tab one car or the leader, N next car, P pause, Q quit. The session is saved only on Q or Ctrl-C.

## 10. Limits and next steps

- **Memorising.** The agent described here had largely memorised its road: on 100 unseen roads of the same kind it earned
  about 24,000 coins instead of 163,000. Training on 400 random roads fixed most of that (72,000), see
  [README.md](README.md). This is overfitting to the training road, which section 9 calls harmless only because the
  game always uses the same one.
- **One stage, one car.** The agent was trained on Countryside with the stock Jeep, and its observation includes where
  it is on that road. It is not expected to work on another stage, vehicle or upgrade level without retraining. That has
  not been measured.
- **Fuel is the current limit** for the stock car. Late cans are 330 m apart and a tank lasts 34 s at full gas.
- **The evidence is thin.** One run per setting, 64-race tests, 8-race real checks.
- **Reward and score differ** (section 3).

Possible next steps, none tried unless stated:

- Spend earned coins on upgrades and retrain. This has since been done, see [README.md](README.md).
- Run each setting with several seeds, and test candidates over hundreds of races before choosing.
- Change one thing at a time when you want to know the cause.
- Add the phase bonus to the reward, or weigh late coins more, and see whether the score follows.
- Make the simulator hold each decision for 4/60 s, as the real game does.
- Save the optimiser state with the weights, so that resuming is gentler.

## 11. Experiments

Run from the repository root. Always use a new `--name`; `rl.train` refuses an existing one. Check first that no other
training is running, and do not edit `sim.c` while one is: the next start rebuilds the library. `--minutes` sets the
training time, including test races; allow a little extra for start-up. How much gets learned in that time depends on
the machine and what else it is doing: in about 10 minutes `round3` made 184 million decisions, while `legs` and
`tricks`, which ran at the same time as each other, made about 112 million each.

After any run, score it in the real game (or watch it with `rl.watch --model` and the same file):

```
.venv-rl/bin/python -m rl.check rl/runs/<name>/best.npz
```

**A. Watch it start from nothing** (3 minutes)

```
.venv-rl/bin/python -m rl.train --name exp-zero --minutes 3 --eval-every 20
```

Look for `crash` falling from 1.0, then `dry` taking over. The agent learns not to die before it learns to be quick.

**B. Remove the practice starts** (two runs, 5 minutes each)

```
.venv-rl/bin/python -m rl.train --name exp-practice --minutes 5 --far 5000
.venv-rl/bin/python -m rl.train --name exp-nopractice --minutes 5 --far 0
```

Compare `distance` at the same `minute`. The prediction from section 7 is that the second falls behind.

**C. Exploration** (two runs, 3 minutes each)

```
.venv-rl/bin/python -m rl.train --name exp-ent0 --minutes 3 --entropy 0
.venv-rl/bin/python -m rl.train --name exp-ent5 --minutes 3 --entropy 0.05
```

Look at how early each stops improving, and how high it gets.

**D. A small brain** (3 minutes)

```
.venv-rl/bin/python -m rl.train --name exp-width16 --minutes 3 --width 16
```

Compare with `exp-zero`. How much network does this task need?

**E. A gentle resume** (5 minutes)

```
.venv-rl/bin/python -m rl.train --name exp-gentle --resume rl/runs/round3/best.pt --minutes 5 \
    --near 4400 --far 6500 --crash 15 --lr 5e-5 --eval-every 10
```

Look at the first few rows. Is the dip of section 8.6 smaller with a much lower learning rate? `--width` must match the
checkpoint (the default, 256, does).

None of A to E has been run as written, so the predictions are expectations, not results. Run one experiment twice
with different `--seed` values before believing a small difference.

## Glossary

| Term | Meaning |
|---|---|
| Action | What the agent does: coast, gas or brake |
| Advantage | How much better an action turned out than expected |
| Agent | The learner and decision maker |
| Checkpoint | Saved weights |
| Clipping | PPO's limit on how much one batch is allowed to change the policy |
| Curriculum | Choosing what the learner practises, and in what order |
| Discount (gamma) | Factor that shrinks rewards the further off they are |
| Entropy | How undecided the policy is |
| Environment | The world the agent acts in |
| Episode | One life, from start to end |
| Epoch | One pass over a batch of data |
| Exploration | Trying actions that are not currently thought best |
| GAE | Blend of one-step and many-step advantage estimates, set by lambda |
| Gradient step | One small change to the weights in the direction that lowers the loss |
| Learning rate | Size of that change |
| Logits | The raw scores from the network before softmax |
| Minibatch | The part of the data used for one gradient step |
| Observation | What the agent is shown |
| On-policy | Learning only from data made by the current policy |
| Parity | The fast simulator giving the same results as the game |
| Policy | The rule from observation to action probabilities |
| PPO | Proximal Policy Optimisation, the learning algorithm used here |
| Return | Discounted sum of future rewards |
| Reward | The number that says how good the last moment was |
| Reward shaping | Extra reward that guides the agent towards the real goal |
| Rollout | Experience collected between updates |
| Seed | Starting point of the random number generator |
| Value | Expected return from the current situation |
