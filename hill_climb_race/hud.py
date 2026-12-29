"""On-screen readouts during a race."""

import math

from . import colors as C
from .run import LOW_FUEL, phase_start

I = C.INDEX


def bar(share: float, width: int) -> str:
    full = round(max(0.0, min(1.0, share)) * width)
    return "█" * full + "░" * (width - full)


def draw_hud(cv, run, gas: bool, brake: bool) -> None:
    panel, white, grey = I["panel"], I["white"], I["grey"]
    for row in (0, 1, cv.rows - 1):
        cv.text(0, row, " " * cv.cols, white, panel)
    begin, end = phase_start(run.phase), phase_start(run.phase + 1)
    cv.text(1, 0, run.stage.name.upper(), I["accent"], panel)
    cv.center(0, f"PHASE {run.phase} {bar((run.distance - begin) / (end - begin), 14)} "
                 f"{int(run.distance):,} m", white, panel)
    coins = f"● {run.coins:,}" if run.rules.career else f"flips {run.flips}"
    cv.text(cv.cols - len(coins) - 1, 0, coins, I["gold"], panel)
    share = run.fuel / run.spec.fuel
    if run.rules.endless_fuel:
        cv.text(1, 1, "FUEL ∞ endless", I["good"], panel)
    else:
        low = share < LOW_FUEL
        blink = low and math.sin(run.time * 10) < 0
        color = I["dim"] if blink else I["bad"] if low else I["good"]
        cv.text(1, 1, f"FUEL {bar(share, 16)}", color, panel)
    best = f"best {int(run.best):,} m" if run.rules.career else "CREATIVE"
    cv.text(cv.cols - len(best) - 1, 1, best, grey, panel)
    _pedals(cv, run, gas, brake)
    for n, p in enumerate(() if run.finished else reversed(run.popups)):
        cv.center(3 + n, f" {p.text} ", I[p.color], panel)


def _pedals(cv, run, gas, brake):
    row, panel = cv.rows - 1, I["panel"]
    cv.text(1, row, "◀ BRAKE", I["bad"] if brake else I["dim"], panel)
    cv.text(10, row, "GAS ▶", I["good"] if gas else I["dim"], panel)
    cv.text(18, row, f"{run.car.speed * 3.6:3.0f} km/h", I["white"], panel)
    if run.rules.career:
        keys = "P pause  R restart"
    else:
        keys = "U upright  T +500 m  V vehicle  R restart  P pause"
    cv.text(cv.cols - len(keys) - 1, row, keys, I["dim"], panel)
