"""The C simulator must be the same game as the Python one."""

import random

import numpy as np
import pytest

from hill_climb_race.run import Run, autopilot
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import VEHICLES
from rl.features import observe
from rl.sim import Sim, Track


def scribble(seed):
    rng, held = random.Random(seed), [(True, False)]

    def drive(run):
        if rng.random() < 0.05:
            held[0] = rng.choice([(True, False)] * 3 + [(False, True), (False, False)])
        return held[0]
    return drive


@pytest.mark.parametrize("stage,vehicle,driver", [
    (0, 0, autopilot), (0, 0, scribble(1)), (0, 0, scribble(2)), (0, 0, scribble(3)),
    (3, 4, autopilot), (5, 3, autopilot)])
def test_same_result_as_the_game(stage, vehicle, driver):
    stage, vehicle = STAGES[stage], VEHICLES[vehicle]
    run = Run(stage, vehicle, {})
    sim = Sim(1, 1, stage=stage, vehicle=vehicle, track=Track(stage, 3000))
    sim.reset()
    rng, obs = random.Random(5), np.zeros_like(sim.obs[0])
    while not run.over and run.time < 100:
        if len(vehicle.wheels) == 2:
            sim.c.sim_observe(sim.ptr, obs)
            np.testing.assert_allclose(obs, observe(run), atol=1e-4)
        gas, brake = driver(run)
        dt = rng.uniform(1 / 62, 1 / 40)
        run.update(dt, gas, brake)
        sim.c.sim_frame(sim.ptr, dt, gas, brake)
        s = sim.stats()
        assert s["total"][0] == run.coins
        if run.over:  # the wreck rolls on in the game; the simulator stops at once
            break
        assert (s["x"][0], s["y"][0], s["angle"][0]) == pytest.approx(
            (run.car.x, run.car.y, run.car.angle), abs=1e-6)
        assert s["fuel"][0] == pytest.approx(run.fuel)
    assert {None: 0, "crash": 1, "fuel": 2}[run.over] == s["over"][0]
