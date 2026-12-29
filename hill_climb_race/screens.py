"""Every screen of the game. A screen handles keys, updates and draws.

Handlers return the next screen, or None to quit the program.
"""

import math
from dataclasses import replace

from . import colors as C
from .hud import bar, draw_hud
from .keys import BRAKE_KEYS, GAS_KEYS
from .run import Rules, Run, autopilot
from .save import Profile
from .scene import MENU_ANCHOR, Scene
from .stages import BY_KEY as STAGE, STAGES
from .vehicles import BY_KEY as VEHICLE
from .vehicles import (MAXED, PART_HELP, PARTS, VEHICLES, part_label, upgrade_price)

I = C.INDEX
CREATIVE_RULES = Rules(endless_fuel=True, unbreakable=True, career=False)
GRAVITIES = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
POWERS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
GRIPS = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0)
JUMP_AHEAD = 500.0


def panel(cv, row, height, col=0, width=None):
    for r in range(row, min(cv.rows, row + height)):
        cv.text(col, r, " " * (width or cv.cols), I["white"], I["panel"])


def line(cv, col, row, text, color="white", selected=False, width=0):
    cv.text(col, row, text.ljust(width), I[color], I["select" if selected else "panel"])


class Screen:
    def __init__(self, game):
        self.game = game

    def key(self, key):
        return self

    def update(self, dt, held):
        return self

    def draw(self, cv):
        raise NotImplementedError


class Backdrop:
    """A live scene behind a menu; driven by the autopilot when asked."""

    def __init__(self, cv, stage, vehicle, drive):
        self.stage, self.vehicle, self.drive = stage, vehicle, drive
        rules = CREATIVE_RULES if drive else Rules()
        self.scene = Scene(cv, Run(stage, vehicle, MAXED if drive else {}, rules=rules),
                           MENU_ANCHOR)

    def update(self, dt):
        run = self.scene.run
        gas, brake = autopilot(run) if self.drive else (False, False)
        run.update(dt, gas, brake)
        if self.drive and _stuck_upside_down(run):
            run.car.place(run.car.x)
        self.scene.update(dt)

    def draw(self, cv):
        if self.scene.canvas is not cv:
            self.scene.resize(cv)
        self.scene.draw()


def _stuck_upside_down(run):
    return run.car.hull_contact and math.cos(run.car.angle) < 0.2


class Title(Screen):
    ITEMS = (("Survival", "Earn coins, unlock, upgrade. Mind your neck and your fuel."),
             ("Creative", "Everything unlocked and maxed. Endless fuel, no dying."),
             ("Controls & settings", "Keys, pedal mode, frame rate, reset."),
             ("Quit", "Back to work."))

    def __init__(self, game, index=0):
        super().__init__(game)
        self.index = index
        self.backdrop = Backdrop(game.canvas, STAGES[0], VEHICLES[0], True)

    def key(self, key):
        if key in ("up", "w"):
            self.index = (self.index - 1) % len(self.ITEMS)
        elif key in ("down", "s"):
            self.index = (self.index + 1) % len(self.ITEMS)
        elif key == "q":
            return None
        elif key in ("enter", "space"):
            return (Lobby(self.game, False), Lobby(self.game, True),
                    Settings(self.game), None)[self.index]
        return self

    def update(self, dt, held):
        self.backdrop.update(dt)
        return self

    def draw(self, cv):
        self.backdrop.draw(cv)
        width = 64
        col, row = (cv.cols - width) // 2, max(0, cv.rows // 2 - 9)
        panel(cv, row, 10, col, width)
        cv.center(row + 1, "◢◣  H I L L   C L I M B  ◢◣", I["gold"], I["panel"])
        for n, (name, _) in enumerate(self.ITEMS):
            label = f"{'▸' if n == self.index else ' '} {name}"
            line(cv, col + 20, row + 3 + n, label, "white" if n == self.index else "grey",
                 n == self.index, 24)
        notice = self.game.notice
        cv.center(row + 8, (notice or self.ITEMS[self.index][1])[:width - 2],
                  I["bad" if notice else "grey"], I["panel"])


class Lobby(Screen):
    """Pick stage and vehicle. Survival can buy here, creative can bend rules."""

    TOP = 13  # rows used by the panel

    def __init__(self, game, creative):
        super().__init__(game)
        self.creative = creative
        if creative:
            stage, vehicle = game.creative_pick
        else:
            stage, vehicle = STAGE[game.profile.stage], VEHICLE[game.profile.vehicle]
        self.rows = [STAGES.index(stage), VEHICLES.index(vehicle), 0]
        self.column = 0
        self.note = ""
        self._refresh()

    @property
    def stage(self):
        return STAGES[self.rows[0]]

    @property
    def vehicle(self):
        return VEHICLES[self.rows[1]]

    def _refresh(self):
        self.backdrop = Backdrop(self.game.canvas, self.stage, self.vehicle, False)

    def _owned(self, item):
        owned = self.game.profile.stages + self.game.profile.vehicles
        return self.creative or item.key in owned

    def key(self, key):
        self.note = ""
        sizes = (len(STAGES), len(VEHICLES), 5 if self.creative else 4)
        if key in ("up", "w", "down", "s"):
            step = -1 if key in ("up", "w") else 1
            self.rows[self.column] = (self.rows[self.column] + step) % sizes[self.column]
            if self.column < 2:
                self._refresh()
        elif key == "tab":
            self.column = (self.column + 1) % 3
        elif key in ("left", "a", "right", "d"):
            self._sideways(-1 if key in ("left", "a") else 1)
        elif key in ("esc", "q"):
            return Title(self.game, int(self.creative))
        elif key in ("enter", "space"):
            return self._enter()
        return self

    def _sideways(self, step):
        if self.creative and self.column == 2:
            self._change_rule(step)
        else:
            self.column = max(0, min(2, self.column + step))

    def _change_rule(self, step):
        rules = self.game.rules

        def cycle(options, value):
            i = options.index(value) + step
            return options[max(0, min(len(options) - 1, i))]
        change = (lambda: {"gravity": cycle(GRAVITIES, rules.gravity)},
                  lambda: {"power": cycle(POWERS, rules.power)},
                  lambda: {"grip": cycle(GRIPS, rules.grip)},
                  lambda: {"endless_fuel": not rules.endless_fuel},
                  lambda: {"unbreakable": not rules.unbreakable})[self.rows[2]]
        self.game.rules = replace(rules, **change())

    def _enter(self):
        if self.creative:
            self.game.creative_pick = (self.stage, self.vehicle)
            return Race(self.game, self.stage, self.vehicle, True)
        profile = self.game.profile
        if self.column == 2:
            return self._buy_upgrade()
        picks = ((self.stage, profile.buy_stage), (self.vehicle, profile.buy_vehicle))
        item, buy = picks[self.column]
        other = picks[1 - self.column][0]
        if not self._owned(item):
            bought = buy(item)
            self.note = (f"{item.name} unlocked!" if bought is not profile else
                         f"{item.name} needs {item.cost - profile.coins:,} more coins")
            self.game.save(bought)
            return self
        if not self._owned(other):
            self.note = f"{other.name} is locked. Select it to buy it, or pick another."
            return self
        self.game.save(replace(profile, stage=self.stage.key, vehicle=self.vehicle.key))
        return Race(self.game, self.stage, self.vehicle, False)

    def _buy_upgrade(self):
        profile, part = self.game.profile, PARTS[self.rows[2]]
        if not self._owned(self.vehicle):
            self.note = f"Unlock the {self.vehicle.name} first"
            return self
        bought = profile.buy_upgrade(self.vehicle, part)
        self.note = (f"{part_label(self.vehicle, part)} upgraded!" if bought is not profile
                     else "Not enough coins")
        self.game.save(bought)
        return self

    def update(self, dt, held):
        self.backdrop.update(dt)
        return self

    def draw(self, cv):
        self.backdrop.draw(cv)
        panel(cv, 0, self.TOP)
        left = max(0, (cv.cols - 80) // 2)
        mode = "CREATIVE" if self.creative else "SURVIVAL"
        line(cv, left + 1, 0, mode, "accent")
        purse = "everything unlocked" if self.creative else f"● {self.game.profile.coins:,}"
        line(cv, left + 79 - len(purse), 0, purse, "gold")
        self._draw_list(cv, left + 1, 0, "STAGE", STAGES)
        self._draw_list(cv, left + 28, 1, "VEHICLE", VEHICLES)
        self._draw_rules(cv, left + 55) if self.creative else self._draw_parts(cv, left + 55)
        blurb = self.game.notice or self.note or self._blurb()
        color = "bad" if self.game.notice else "gold" if self.note else "grey"
        line(cv, left + 1, 11, blurb[:78], color)
        in_rules = self.creative and self.column == 2
        keys = "↑↓ choose   " + ("←→ change   Tab column" if in_rules else "←→/Tab column")
        keys += "   Enter "
        keys += "drive" if self.creative else "drive / buy"
        line(cv, left + 1, 12, keys + "   Esc back", "dim")

    def _blurb(self):
        if self.column == 0:
            best = self.game.profile.best.get(self.stage.key, 0)
            return self.stage.blurb + ("" if self.creative else f"  Best {best:,} m")
        if self.column == 1:
            return self.vehicle.blurb
        if self.creative:
            return "Bend the world. Nothing you do here touches your survival progress."
        return PART_HELP.get(PARTS[self.rows[2]]) or PART_HELP[self.vehicle.special]

    def _draw_list(self, cv, col, column, title, items):
        line(cv, col, 2, title, "accent" if self.column == column else "dim")
        for n, item in enumerate(items):
            chosen = n == self.rows[column]
            owned = self._owned(item)
            price = "" if owned else f"{item.cost // 1000}k"
            text = f"{'▸' if chosen else ' '} {item.name}"
            focused = chosen and self.column == column
            line(cv, col, 3 + n, text, "white" if owned or chosen else "dim", focused, 25)
            affordable = item.cost <= self.game.profile.coins
            line(cv, col + 19, 3 + n, price.rjust(5),
                 "gold" if affordable else "grey" if focused else "dim", focused)

    def _draw_parts(self, cv, col):
        line(cv, col, 2, "UPGRADES", "accent" if self.column == 2 else "dim")
        levels = self.game.profile.levels(self.vehicle.key)
        for n, part in enumerate(PARTS):
            level = levels.get(part, 0)
            price = upgrade_price(self.vehicle, level)
            chosen = self.column == 2 and n == self.rows[2]
            affordable = self._owned(self.vehicle) and price <= self.game.profile.coins
            owned = self._owned(self.vehicle)
            line(cv, col, 3 + n * 2, part_label(self.vehicle, part),
                 "white" if owned or chosen else "dim", chosen, 24)
            line(cv, col + 12, 3 + n * 2, f"{price:>11,}",
                 "gold" if affordable else "grey" if chosen else "dim", chosen)
            line(cv, col, 4 + n * 2, f"{bar(level / 15, 15)} Lv {level}", "good", False, 24)

    def _draw_rules(self, cv, col):
        line(cv, col, 2, "RULES", "accent" if self.column == 2 else "dim")
        r = self.game.rules
        rows = (("Gravity", f"x{r.gravity:g}"), ("Power", f"x{r.power:g}"),
                ("Grip", f"x{r.grip:g}"), ("Fuel", "endless" if r.endless_fuel else "normal"),
                ("Neck", "unbreakable" if r.unbreakable else "breakable"))
        for n, (name, value) in enumerate(rows):
            line(cv, col, 3 + n, f"{name:<8}◂ {value} ▸",
                 "white", self.column == 2 and n == self.rows[2], 24)


class Race(Screen):
    def __init__(self, game, stage, vehicle, creative):
        super().__init__(game)
        self.stage, self.vehicle, self.creative = stage, vehicle, creative
        self.paused = False
        self.gas = self.brake = False
        self._start()

    def _start(self):
        self.banked = False
        self.before = self.game.profile
        if self.creative:
            run = Run(self.stage, self.vehicle, MAXED, rules=self.game.rules)
        else:
            profile = self.game.profile
            run = Run(self.stage, self.vehicle, profile.levels(self.vehicle.key),
                      profile.best.get(self.stage.key, 0))
        self.run = run
        self.scene = Scene(self.game.canvas, run)

    def bank(self):
        """Pay out once, however the run ends."""
        if not self.banked and not self.creative and self.run.distance > 0:
            self.game.save(self.game.profile.after_run(self.run))
        self.banked = True

    def leave(self):
        self.bank()

    def key(self, key):
        if self.run.finished:
            if key in ("enter", "space", "r"):
                self._start()
            elif key in ("esc", "q", "g", "tab"):
                return Lobby(self.game, self.creative)
        elif key == "r":
            self.bank()
            self.paused = False
            self._start()
        elif key in ("p", "esc"):
            self.paused = not self.paused
        elif key == "focus-out":
            self.paused = True
        elif self.paused and key in ("enter", "space"):
            self.paused = False
        elif self.paused and key in ("q", "g"):
            self.bank()
            return Lobby(self.game, self.creative)
        elif self.creative and not self.paused and not self.run.over:
            self._creative_key(key)
        return self

    def _creative_key(self, key):
        run = self.run
        if key == "u":
            run.place(run.car.x)
        elif key == "t":
            run.place(run.car.x + JUMP_AHEAD)
        elif key == "v":
            self.vehicle = VEHICLES[(VEHICLES.index(self.vehicle) + 1) % len(VEHICLES)]
            self.game.creative_pick = (self.stage, self.vehicle)
            run.swap_vehicle(self.vehicle, MAXED)

    def update(self, dt, held):
        self.gas = bool(held & GAS_KEYS)
        self.brake = bool(held & BRAKE_KEYS)
        if self.paused:
            return self
        self.run.update(dt, self.gas, self.brake)
        self.scene.update(dt)
        if self.run.finished:
            self.bank()
        return self

    def draw(self, cv):
        if self.scene.canvas is not cv:
            self.scene.resize(cv)
        self.scene.draw()
        draw_hud(cv, self.run, self.gas, self.brake)
        if self.run.finished:
            self._draw_result(cv)
        elif self.paused:
            self._box(cv, "PAUSED", ("Enter / P   continue", "R           restart",
                                     "Q           garage and stages"))

    def _box(self, cv, title, rows, color="white"):
        width = 44
        col, row = (cv.cols - width) // 2, max(2, (cv.rows - len(rows) - 4) // 2)
        panel(cv, row, len(rows) + 4, col, width)
        cv.center(row + 1, title, I[color], I["panel"])
        for n, text in enumerate(rows):
            line(cv, col + 6, row + 3 + n, text, "grey")

    def _draw_result(self, cv):
        run = self.run
        title = "NECK BROKEN" if run.over == "crash" else "OUT OF FUEL"
        if run.record and not self.creative:
            title += "  ·  NEW BEST!"
        rows = [f"{'Distance':<10} {f'{int(run.distance):,} m':>21}"]
        if self.creative:
            rows += [f"{'Flips':<10} {run.flips:>21,}",
                     f"{'Best jump':<10} {f'{run.best_air:.1f} s':>21}"]
        else:
            rows += [f"{name:<10} {amount:>21,}" for name, amount in run.earned.items()]
            rows += [f"{'Total':<10} {f'● {run.coins:,}':>21}"]
        rows += ["", "Enter again     Esc back to menu"]
        self._box(cv, title, rows, "bad" if run.over == "crash" else "gold")


class Settings(Screen):
    HELP = (("→  D  ↑  W", "gas; in the air: nose up"),
            ("←  A  ↓  S", "brake, then reverse; in the air: nose down"),
            ("P  Esc", "pause"), ("R", "restart (coins are kept)"),
            ("U  T  V", "creative: upright, +500 m, swap vehicle"))

    def __init__(self, game):
        super().__init__(game)
        self.index = 0
        self.confirm = False
        self.backdrop = Backdrop(game.canvas, STAGES[0], VEHICLES[0], False)

    def key(self, key):
        profile = self.game.profile
        if key in ("esc", "q"):
            return Title(self.game, 2)
        if key in ("up", "w", "down", "s"):
            self.index = (self.index + (1 if key in ("down", "s") else -1)) % 3
            self.confirm = False
        elif self.confirm:
            if key == "y":  # a different key, so a held Enter can never erase
                self.game.save(Profile(latch=profile.latch, fps=profile.fps))
            self.confirm = False
        elif key in ("enter", "space", "left", "right", "a", "d"):
            if self.index == 0:
                self.game.save(replace(profile, latch=not profile.latch))
            elif self.index == 1:
                self.game.save(replace(profile, fps=30 if profile.fps == 60 else 60))
            elif key == "enter":
                self.confirm = True
        return self

    def update(self, dt, held):
        self.backdrop.update(dt)
        return self

    def draw(self, cv):
        self.backdrop.draw(cv)
        p = self.game.profile
        col = max(0, (cv.cols - 66) // 2)
        panel(cv, 0, 16, col, 66)
        line(cv, col + 2, 0, "CONTROLS & SETTINGS", "accent")
        for n, (keys, what) in enumerate(self.HELP):
            line(cv, col + 2, 2 + n, f"{keys:<14}{what}")
        rows = (f"Pedals        {'press to latch' if p.latch else 'hold to press'}",
                f"Frame rate    {p.fps}",
                "Reset survival progress" + ("  - press Y to erase, any key to keep" if self.confirm else ""))
        for n, text in enumerate(rows):
            line(cv, col + 2, 8 + n, text, "bad" if n == 2 and self.confirm else "white",
                 n == self.index, 60)
        line(cv, col + 2, 12, f"Key detection: {self.game.key_method()}", "dim")
        line(cv, col + 2, 13, f"{p.runs:,} runs   {p.metres:,} m   {p.flips:,} flips   "
                              f"longest air {p.longest_air:.1f}s", "dim")
        line(cv, col + 2, 15, "↑↓ choose   Enter change   Esc back", "dim")
