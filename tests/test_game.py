"""Rules, physics, saves, key handling and screens."""

import json
import math

import pytest

from hill_climb_race import save
from hill_climb_race.app import Game, Loop
from hill_climb_race.canvas import Canvas
from hill_climb_race.keys import FIRST_HOLD, HeldKeys, X_NAMES, parse
from hill_climb_race.pickups import coin_chunk, fuel_position
from hill_climb_race.run import Rules, Run, autopilot, phase_at, phase_start
from hill_climb_race.screens import CREATIVE_RULES, Lobby, Race, Settings, Title
from hill_climb_race.stages import STAGES
from hill_climb_race.terrain import Terrain
from hill_climb_race.vehicles import MAXED, VEHICLES, upgrade_price

JEEP = VEHICLES[0]
HOME = STAGES[0]
FRAME = 1 / 60


def drive(run, seconds, pedals):
    for _ in range(int(seconds * 60)):
        run.update(FRAME, *(pedals(run) if callable(pedals) else pedals))


# --- terrain and pickups ---------------------------------------------------
@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.key)
def test_terrain_is_repeatable_and_never_too_steep(stage):
    a, b = Terrain(stage), Terrain(stage)
    assert b.height(3000) == a.height(3000)
    assert all(abs(a.slope(x)) <= stage.max_slope for x in range(0, 3000))


def test_coins_and_fuel_are_deterministic_and_spread_out():
    assert coin_chunk(Terrain(HOME), 7) == coin_chunk(Terrain(HOME), 7)
    for stage in STAGES:
        xs = [fuel_position(stage, n) for n in range(60)]
        gaps = [b - a for a, b in zip(xs, xs[1:])]
        assert min(gaps) >= stage.fuel_gap
        assert max(gaps) <= stage.fuel_gap_max


# --- physics ---------------------------------------------------------------
@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.key)
@pytest.mark.parametrize("vehicle", VEHICLES, ids=lambda v: v.key)
def test_every_car_rests_then_drives_off(stage, vehicle):
    for levels in ({}, MAXED):
        run = Run(stage, vehicle, levels)
        drive(run, 2, (False, False))
        assert not run.car.airborne
        assert abs(run.car.x) < 0.5 and abs(run.car.angle) < 0.15
        drive(run, 2.5, (True, False))
        assert run.over is None and run.car.x > 3


def test_free_flight_is_ballistic():
    run = Run(HOME, JEEP, {})
    for body in (run.car, *run.car.wheels):
        body.y += 60
        body.vx, body.vy = 14.0, 5.0
    start = run.car.y
    drive(run, 2, (False, False))
    assert run.car.y - start == pytest.approx(5 * 2 - 0.5 * HOME.gravity * 4, abs=0.4)


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.key)
def test_starter_car_jumps_early_on_every_stage(stage):
    run = Run(stage, JEEP, {})
    flight = longest = 0.0
    while run.car.x < 250 and run.time < 40 and not run.over:
        run.update(FRAME, *autopilot(run))
        flight = flight + FRAME if run.car.airborne else 0.0
        longest = max(longest, flight)
    assert longest > 0.7


def test_brake_stops_then_reverses():
    run = Run(HOME, JEEP, {})
    drive(run, 3, (True, False))
    fast = run.car.vx
    drive(run, 0.5, (False, True))
    assert run.car.vx < fast
    drive(run, 4, (False, True))
    assert run.car.vx < 0


def test_pedals_rotate_the_car_in_the_air():
    for pedals, sign in (((True, False), 1), ((False, True), -1)):
        run = Run(HOME, JEEP, {})
        run.car.y += 50
        for w in run.car.wheels:
            w.y += 50
        drive(run, 1, pedals)
        assert run.car.angle * sign > 0.5


@pytest.mark.parametrize("vehicle", VEHICLES, ids=lambda v: v.key)
def test_extreme_creative_rules_stay_finite(vehicle):
    for gravity, grip in ((0.1, 4.0), (3.0, 0.1), (3.0, 4.0)):
        rules = Rules(gravity, grip, 8.0, True, True, False)
        run = Run(STAGES[4], vehicle, MAXED, rules=rules)
        drive(run, 15, (True, False))
        assert math.isfinite(run.car.x + run.car.y + run.car.angle)
        assert run.car.y > run.terrain.height(run.car.x) - 2
        spread = max(math.hypot(w.x - run.car.x, w.y - run.car.y) for w in run.car.wheels)
        assert spread < 4


# --- rules -----------------------------------------------------------------
def test_phases_grow():
    assert [phase_start(n) for n in (1, 2, 3, 4)] == [0, 100, 250, 450]
    assert [phase_at(d) for d in (0, 99, 100, 449, 450)] == [1, 1, 2, 3, 4]


def test_landing_on_the_head_ends_survival_but_not_creative():
    for rules, expected in ((Rules(), "crash"), (CREATIVE_RULES, None)):
        run = Run(HOME, JEEP, {}, rules=rules)
        run.car.angle = math.pi
        run.car.y += 2
        for w in run.car.wheels:
            w.y = run.car.y + 0.55
        drive(run, 4, (False, False))
        assert run.over == expected


def test_running_dry_ends_survival_but_not_creative():
    for rules, expected in ((Rules(), "fuel"), (CREATIVE_RULES, None)):
        run = Run(HOME, JEEP, {}, rules=rules)
        run.fuel = 0.05
        drive(run, 8, (False, False))
        assert run.over == expected


def test_fuel_can_refills_and_coins_pay():
    run = Run(HOME, JEEP, {})
    drive(run, 15, autopilot)
    assert run.earned["Coins"] > 0
    assert run.distance > HOME.fuel_gap
    assert run.fuel > run.spec.fuel - 14


def test_backflip_pays_once():
    run = Run(HOME, JEEP, {})
    run.car.y += 400
    for w in run.car.wheels:
        w.y += 400
    run.update(FRAME, False, False)
    run.car.angle += math.radians(340)
    run.update(FRAME, False, False)
    run.update(FRAME, False, False)
    assert run.flips == 1 and run.earned["Flips"] == 1000


def test_repeated_phase_pays_less():
    def phases(best):
        run = Run(HOME, JEEP, {}, best=best)
        run.distance = 120.0
        run.update(FRAME, False, False)
        return run.earned["Phases"]
    assert 0 < phases(500) < phases(0)


# --- saves -----------------------------------------------------------------
def test_buying_spends_coins_and_needs_enough():
    poor, rich = save.Profile(), save.Profile(coins=100000)
    assert poor.buy_vehicle(VEHICLES[1]) is poor
    bought = rich.buy_vehicle(VEHICLES[1])
    assert "bike" in bought.vehicles and bought.coins == 100000 - VEHICLES[1].cost
    assert rich.buy_upgrade(VEHICLES[1], "engine") is rich  # not owned
    upgraded = rich.buy_upgrade(JEEP, "engine").buy_upgrade(JEEP, "engine")
    assert upgraded.levels("jeep") == {"engine": 2}
    assert rich.coins - upgraded.coins == upgrade_price(JEEP, 0) + upgrade_price(JEEP, 1)
    assert rich.upgrades == {}


def test_save_round_trip(tmp_path):
    path = tmp_path / "deep" / "save.json"
    profile = save.Profile(coins=5000, best={"moon": 10}).buy_upgrade(JEEP, "tyres")
    save.store(profile, path)
    assert save.load(path) == profile


@pytest.mark.parametrize("text", ["", "[]", '{"coins": "x"}', '{"coins": -1}', '{"fps": 0}',
                                  '{"best": {"moon": "far"}}', '{"upgrades": {"jeep": 3}}'])
def test_damaged_save_is_kept_aside(tmp_path, text):
    path = tmp_path / "save.json"
    path.write_text(text)
    assert save.load(path) == save.Profile()
    assert (tmp_path / "save.damaged.json").read_text() == text


# --- keyboard --------------------------------------------------------------
def test_parse_plain_kitty_and_focus():
    assert parse("\x1b[C\x1bOAd \r\x1b") == [("press", k) for k in
                                             ("right", "up", "d", "space", "enter", "esc")]
    assert parse("\x1b[?0u\x1b[1;1:3C\x1b[97;1:1u\x1b[97;1:3u\x1b[99;5u\x1b[O") == [
        ("kitty", ""), ("release", "right"), ("press", "a"), ("release", "a"),
        ("press", "ctrl-c"), ("press", "focus-out")]


def test_timing_fallback_bridges_repeat_delay_and_switches_pedal():
    keys = HeldKeys()
    keys.press("right", 0.0)
    assert keys.held(FIRST_HOLD - 0.01) == {"right"}
    keys.press("right", 0.5)
    assert keys.held(0.55) == {"right"}
    assert keys.held(0.7) == set()
    keys.press("right", 1.0)
    keys.press("left", 1.1)
    assert keys.held(1.2) == {"left"}


class FakeX:
    def __init__(self, *down):
        self.down = set(down)

    def is_down(self, key):
        return key in self.down


def test_x11_sees_long_holds_both_pedals_and_quick_release():
    x = FakeX("right")
    keys = HeldKeys(x)
    keys.press("right", 0.0)
    x.down.add("left")
    keys.press("left", 1.0)
    assert keys.held(30.0) == {"right", "left"}
    x.down = {"left"}
    assert keys.held(30.1) == {"left"}


def test_x11_is_dropped_when_it_never_agrees():
    keys = HeldKeys(FakeX())
    for t in range(4):
        keys.press("right", float(t))
    assert keys.x11 is None and keys.held(3.2) == {"right"}


def test_kitty_release_and_latch():
    keys = HeldKeys()
    keys.kitty = True
    keys.press("d", 0)
    assert keys.held(99) == {"d"}
    keys.release("d")
    assert keys.held(99) == set()
    keys = HeldKeys()
    keys.latch = True
    for t in (0, 0.5, 0.53, 0.56):  # auto-repeat must not toggle it off
        keys.press("d", t)
    assert keys.held(50) == {"d"}
    keys.press("d", 60)
    assert keys.held(60) == set()


# --- screens ---------------------------------------------------------------
@pytest.fixture
def game(tmp_path):
    return Game(tmp_path / "save.json", Canvas(80, 24))


def show(screen, held=frozenset(), frames=1):
    for _ in range(frames):
        screen = screen.update(FRAME, held)
        screen.draw(screen.game.canvas)
        screen.game.canvas.frame()
    return screen


def test_menu_reaches_both_modes(game):
    survival = show(Title(game)).key("enter")
    assert isinstance(survival, Lobby) and not survival.creative
    creative = show(Title(game)).key("down").key("enter")
    assert creative.creative
    assert isinstance(show(creative).key("enter"), Race)
    assert Title(game, 3).key("enter") is None
    show(Settings(game))


def test_survival_locks_and_creative_does_not(game):
    lobby = Lobby(game, False).key("down")
    assert show(lobby).key("enter") is lobby and "more coins" in lobby.note
    assert isinstance(Lobby(game, True).key("down").key("enter"), Race)


def test_unlock_and_upgrade_from_the_lobby(game):
    game.save(save.Profile(coins=20000))
    lobby = Lobby(game, False).key("down").key("enter")
    assert game.profile.stages == ("countryside", "desert")
    lobby.key("right").key("right").key("enter")
    assert game.profile.levels("jeep") == {"engine": 1}
    assert game.profile.coins == 5000 - upgrade_price(JEEP, 0)
    assert save.load(game.path) == game.profile


def test_survival_race_banks_once_and_creative_never(game):
    race = show(Race(game, HOME, JEEP, False), frozenset(("right",)), 400)
    race.run.fuel = 0
    race.run._end("fuel", "x")
    show(race, frames=60)
    assert race.run.finished
    coins = game.profile.coins
    assert coins == race.run.coins > 0 and game.profile.runs == 1
    race.leave()
    assert game.profile.coins == coins
    show(race.key("enter"))
    race = show(Race(game, HOME, JEEP, True), frozenset(("d",)), 300)
    for key in "utv":
        show(race.key(key), frames=5)
    assert race.run.vehicle is VEHICLES[1] and race.run.car.x > 400
    race.leave()
    assert game.profile.coins == coins


def test_pause_freezes_and_focus_loss_pauses(game):
    race = show(Race(game, HOME, JEEP, False), frames=5).key("focus-out")
    before = race.run.time
    show(race, frames=10)
    assert race.paused and race.run.time == before
    assert not race.key("p").paused


def test_creative_rules_change(game):
    lobby = Lobby(game, True).key("tab").key("tab")
    lobby.key("left")
    assert game.rules.gravity == 0.75
    for _ in range(4):
        lobby.key("down")
    lobby.key("right")
    assert not game.rules.unbreakable
    show(lobby)


# --- canvas ----------------------------------------------------------------
def test_canvas_only_sends_changes_and_clips():
    cv = Canvas(20, 5)
    cv.polygon([(-50, -50), (90, -50), (90, 90), (-50, 90)], 1)
    cv.ellipse(0, 0, 500, 500, 2)
    cv.text(-3, 0, "hello", 1)
    cv.text(18, 1, "hello", 1)
    assert "lo" in cv.frame()
    cv.text(-3, 0, "hello", 1)
    cv.text(18, 1, "hello", 1)
    assert cv.frame() == ""
    cv.span(0, 0, 4, 3)
    assert cv.frame().count("H") >= 1


def test_save_file_is_plain_json(game):
    game.save(save.Profile(coins=3))
    assert json.loads(game.path.read_text())["coins"] == 3


# --- balancing and recovery ------------------------------------------------
def tip_back(run, degrees, spin):
    """Stand the car on its back wheels, rolling and still rotating backwards."""
    car = run.car
    car.x, car.y, car.angle, car.omega = 6.0, 0.0, math.radians(degrees), spin
    car.y = -min(car.to_world(w.ax, w.ay)[1] - w.r for w in car.wheels)
    car.vx = 4.0
    for w in car.wheels:
        w.x, w.y = car.to_world(w.ax, w.ay)
        w.vx, w.spin = 4.0, 4.0 / w.r


@pytest.mark.parametrize("vehicle", VEHICLES, ids=lambda v: v.key)
def test_brake_saves_a_tipping_car_that_gas_would_flip(vehicle):
    saved = Run(HOME, vehicle, {})
    tip_back(saved, 50, 1.5)
    drive(saved, 1.5, lambda r: (False, r.car.angle > 0.2))
    assert saved.over is None and abs(saved.car.angle) < 0.6
    if vehicle.key in ("jeep", "bike", "monster"):
        lost = Run(HOME, vehicle, {})
        tip_back(lost, 60, 1.5)
        drive(lost, 3, (True, False))
        assert lost.over == "crash"


@pytest.mark.parametrize("vehicle", VEHICLES, ids=lambda v: v.key)
@pytest.mark.parametrize("pedals", [(False, False), (True, False), (False, True)])
def test_creative_recovers_from_the_roof_and_drives_on(vehicle, pedals):
    run = Run(HOME, vehicle, MAXED, rules=CREATIVE_RULES)
    run.car.angle = math.pi
    run.car.y += 2.5
    for w in run.car.wheels:
        w.x, w.y = run.car.to_world(w.ax, w.ay)
    drive(run, 4, pedals)
    start = run.car.x
    drive(run, 4, autopilot)
    assert run.over is None and math.cos(run.car.angle) > 0
    assert run.car.x > start + 5


# --- mistakes found in review ----------------------------------------------
def test_menu_keys_do_not_switch_off_x11():
    x = FakeX("enter")
    keys = HeldKeys(x)
    keys.press("enter", 0.0)
    assert keys.x11_trusted
    assert {"enter", "esc", "tab", "backspace"} <= set(X_NAMES)


def test_auto_repeat_is_recognised_by_every_method():
    x = FakeX("enter")
    keys = HeldKeys(x)
    assert not keys.press("enter", 0.0)
    keys.clear()  # a new screen opened while Enter is still down
    keys.held(0.4)
    assert keys.press("enter", 0.5)
    x.down.clear()
    keys.held(0.6)
    assert not keys.press("enter", 0.65)
    plain = HeldKeys()
    assert [plain.press("enter", t) for t in (0, 0.5, 0.53, 0.8)] == [False, True, True, False]
    assert parse("\x1b[13;1:2u") == [("repeat", "enter")]


def test_latch_ignores_other_keys_and_a_quick_second_tap_releases():
    keys = HeldKeys()
    keys.latch = True
    keys.press("d", 0)
    for n, key in enumerate("utvp"):
        keys.press(key, 1 + n)
    assert keys.held(9) == {"d"}
    keys.press("d", 10)
    keys.press("d", 10.3)
    assert keys.held(11) == {"d"}


def test_reset_needs_a_different_key(game):
    game.save(save.Profile(coins=777))
    screen = Settings(game).key("up")
    for _ in range(10):
        screen.key("enter")
    assert game.profile.coins == 777
    if not screen.confirm:
        screen.key("enter")
    show(screen).key("y")
    assert game.profile.coins == 0


def test_vehicle_can_be_bought_while_a_locked_stage_is_selected(game):
    game.save(save.Profile(coins=100000))
    lobby = Lobby(game, False).key("down").key("tab").key("down")
    assert show(lobby).key("enter") is lobby
    assert game.profile.vehicles == ("jeep", "bike")
    assert lobby.key("enter") is lobby and "Desert is locked" in lobby.note


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.key)
def test_empty_tank_ends_soon_after_progress_stops(stage):
    run = Run(stage, JEEP, {})
    run.place(150.0)
    drive(run, 1, (False, False))
    still = last = 0.0
    while not run.finished:
        run.fuel = 0.0  # a can on the way must not refill the tank here
        run.update(FRAME, False, False)
        still = still + FRAME if run.distance <= last else 0.0
        last = run.distance
        assert still < 6
    assert run.over in ("fuel", "crash")


@pytest.mark.parametrize("stage", STAGES, ids=lambda s: s.key)
@pytest.mark.parametrize("vehicle", VEHICLES, ids=lambda v: v.key)
def test_reversing_at_the_start_is_harmless(stage, vehicle):
    for levels in ({}, MAXED):
        run = Run(stage, vehicle, levels)
        drive(run, 8, (False, True))
        assert run.over is None and run.car.x < 0
        drive(run, 4, (True, False))
        assert run.car.x > 0


def test_equal_distance_is_not_a_new_best():
    run = Run(HOME, JEEP, {}, best=212)
    run.distance = 212.6
    assert not run.record
    run.distance = 213.0
    assert run.record


def test_upright_in_the_air_pays_nothing():
    run = Run(HOME, JEEP, MAXED, rules=CREATIVE_RULES)
    run.car.angle = math.tau
    run.car.y += 30
    for w in run.car.wheels:
        w.y += 30
    drive(run, 1.2, (False, False))
    run.place(run.car.x)
    drive(run, 1, (False, False))
    assert run.flips == 0 and run.earned["Air time"] == 0


def test_damaged_and_unwritable_saves_are_reported(tmp_path):
    path = tmp_path / "save.json"
    for _ in range(2):
        path.write_text("broken")
        assert "damaged" in Game(path, Canvas(80, 24)).notice
    assert len(list(tmp_path.glob("save.damaged*"))) == 2
    blocked = Game(tmp_path / "a-file" / "save.json", Canvas(80, 24))
    (tmp_path / "a-file").write_text("")
    blocked.save(save.Profile(coins=5))
    assert "NOT being saved" in blocked.notice and blocked.profile.coins == 5
    show(Title(blocked))


def test_only_one_game_per_save(tmp_path):
    path = tmp_path / "save.json"
    first = save.lock(path)
    assert first and save.lock(path) is None
    first.close()
    assert save.lock(path)


def test_race_pauses_while_the_window_is_too_small(game, monkeypatch):
    class Keys:
        state = HeldKeys()

        def poll(self):
            return []

        def held(self):
            return frozenset(("d",))
    loop = Loop.__new__(Loop)
    loop.game, loop.keyboard, loop.fd = game, Keys(), 0
    loop.size, loop.too_small = (70, 24), True
    loop.screen = race = Race(game, HOME, JEEP, False)
    monkeypatch.setattr("hill_climb_race.app.os.get_terminal_size", lambda fd: (70, 24))
    monkeypatch.setattr("hill_climb_race.app.write_all", lambda fd, text: None)
    loop._tick(FRAME)
    assert race.paused and race.run.time == 0


def test_fuel_is_collected_when_jumping_over_it_but_coins_are_not():
    run = Run(HOME, JEEP, {})
    run.field.update(30.0)
    can = next(p for p in run.field.items if p.kind == "fuel")
    coin = run.field.items[0]
    assert run.field.collect(can.x, can.y + 8, 1.9) == (can,)
    assert run.field.collect(coin.x, coin.y + 8, 1.9) == ()
