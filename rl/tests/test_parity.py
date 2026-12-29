"""The C simulator must be the same game as the Python one."""

import random
from dataclasses import replace

import numpy as np
import pytest

from hill_climb_race.run import Run, autopilot
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import PARTS, VEHICLES
from rl.features import observe
from rl.sim import STOCK, Sim, Track


def scribble(seed):
    rng, held = random.Random(seed), [(True, False)]

    def drive(run):
        if rng.random() < 0.05:
            held[0] = rng.choice([(True, False)] * 3 + [(False, True), (False, False)])
        return held[0]
    return drive


KIT = (9, 4, 7, 12)


@pytest.mark.parametrize("stage,vehicle,driver,kit", [
    (0, 0, autopilot, STOCK), (0, 0, autopilot, KIT), (0, 0, scribble(4), KIT),
    (3, 4, autopilot, KIT), (5, 3, autopilot, KIT), (0, 0, scribble(1), STOCK), (0, 0, scribble(2), STOCK), (0, 0, scribble(3), STOCK),
    (3, 4, autopilot, STOCK), (5, 3, autopilot, STOCK)])
def test_same_result_as_the_game(stage, vehicle, driver, kit):
    stage, vehicle = STAGES[stage], VEHICLES[vehicle]
    run = Run(stage, vehicle, dict(zip(PARTS, kit)))
    sim = Sim(1, 1, stage=stage, vehicle=vehicle, kits=(kit,), track=Track(stage, 3000))
    sim.reset()
    rng, obs = random.Random(5), np.zeros_like(sim.obs[0])
    while not run.over and run.time < 100:
        if len(vehicle.wheels) == 2:
            sim.c.sim_observe(sim.ptr, obs)
            np.testing.assert_allclose(obs, observe(run, kit), atol=1e-4)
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


def test_cars_on_different_roads_drive_as_if_alone():
    stages = [replace(STAGES[0], seed=s) for s in (7, 8, 9)]
    tracks, act = [Track(s, 1500) for s in stages], np.ones(6, int)
    weights = np.zeros(6)
    together = Sim(6, 2, track=tracks, kits=(STOCK, KIT))
    alone = [Sim(2, 1, track=t, kits=(STOCK, KIT)) for t in tracks]
    for sim in (together, *alone):
        sim.reset()
        for _ in range(150):
            sim.step(act[:sim.n], weights, auto=False)
    whole = together.stats()
    for n, sim in enumerate(alone):
        np.testing.assert_array_equal(whole["x"][2 * n:2 * n + 2], sim.stats()["x"])
        np.testing.assert_array_equal(whole["total"][2 * n:2 * n + 2], sim.stats()["total"])
    assert len(set(whole["x"])) == 6
