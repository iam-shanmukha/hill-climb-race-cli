import numpy as np
import pytest

from hill_climb_race.run import Run, phase_at
from hill_climb_race.save import Profile
from hill_climb_race.stages import STAGES
from hill_climb_race.vehicles import VEHICLES
from rl.career import buy, choose, income, kit_of, price, shortlist


def test_shortlist_stays_within_budget_and_may_save_coins():
    kit, coins = (1, 0, 2, 0), 9000
    mixes = shortlist(kit, coins, 14, 40, np.random.default_rng(0))
    assert mixes[0] == kit and len(mixes) > 10
    left = [coins - price(kit, new) for new in mixes]
    assert min(left) >= 0 and all(b >= a for new in mixes for a, b in zip(kit, new))
    rich = shortlist(kit, 10**7, 14, 40, np.random.default_rng(0))
    assert (14, 14, 14, 14) in rich and len(rich) > 15


def test_a_safe_mix_beats_a_richer_one_that_crashes():
    assert choose(np.array([700.0, 760.0, 650.0]), np.array([0.0, 0.5, 0.01])) == 0
    assert choose(np.array([700.0, 760.0]), np.array([0.9, 0.5])) == 1


def test_buying_costs_what_was_planned():
    before = Profile(coins=50000)
    after = buy(before, (3, 1, 0, 2))
    assert kit_of(after) == (3, 1, 0, 2)
    assert before.coins - after.coins == price((0, 0, 0, 0), (3, 1, 0, 2))
    with pytest.raises(ValueError):
        buy(Profile(coins=10), (1, 0, 0, 0))


@pytest.mark.parametrize("best", [0, 800])
def test_phase_income_equals_the_game(best):
    run = Run(STAGES[0], VEHICLES[0], {}, best)
    run.distance = 1234.0
    while run.phase < phase_at(run.distance):
        run.phase += 1
        run._phase_reached()
    stats = {n: np.zeros(1) for n in ("coins", "air", "flips")}
    assert income({**stats, "distance": np.array([1234.0])}, best)[0] == run.earned["Phases"]
