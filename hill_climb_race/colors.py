"""Palette layout: scenery colours change per stage, the rest are fixed."""

SKY_STEPS = 24
SKY0 = 0
FAR, NEAR, TOP, SOIL, DEEP, STONE, DECOR1, DECOR2, STAR = range(SKY_STEPS, SKY_STEPS + 9)
SCENERY_END = SKY_STEPS + 9

_FIXED = (
    ("black", (8, 9, 14)), ("white", (245, 246, 250)), ("grey", (150, 156, 172)),
    ("dim", (92, 98, 116)), ("panel", (18, 21, 34)), ("select", (48, 60, 104)),
    ("gold", (255, 205, 64)), ("gold2", (205, 145, 25)), ("good", (96, 226, 122)),
    ("bad", (255, 92, 84)), ("accent", (98, 190, 255)),
    ("tyre", (26, 27, 34)), ("hub", (178, 184, 196)), ("trim", (44, 48, 62)),
    ("skin", (240, 190, 150)), ("helmet", (240, 240, 245)), ("shirt", (60, 110, 220)),
    ("fuel", (225, 45, 45)), ("dust", (190, 175, 150)),
    ("jeep", (222, 54, 48)), ("bike", (255, 140, 30)), ("monster", (120, 60, 205)),
    ("racer", (20, 150, 240)), ("tank", (96, 122, 62)),
)
INDEX = {name: SCENERY_END + i for i, (name, _) in enumerate(_FIXED)}

# scenery tints that cycle as phases go by: day, golden hour, dusk, night, dawn
TINTS = ((1.0, 1.0, 1.0), (1.08, 0.9, 0.74), (0.8, 0.62, 0.8),
         (0.38, 0.44, 0.7), (0.92, 0.82, 0.92))
NIGHT = 3


def mix(a, b, t: float) -> tuple:
    return tuple(p + (q - p) * t for p, q in zip(a, b))


def _apply(rgb, tint) -> tuple:
    return tuple(max(0, min(255, round(c * t))) for c, t in zip(rgb, tint))


def build_palette(look, tint=TINTS[0]) -> list:
    top, horizon = look.sky
    scenery = [mix(top, horizon, i / (SKY_STEPS - 1)) for i in range(SKY_STEPS)]
    scenery += [look.far, look.near, look.top, look.soil, look.deep,
                mix(look.deep, look.soil, -0.7), *look.decor_colors, (255, 255, 235)]
    colors = [_apply(c, tint) for c in scenery[:-1]] + [scenery[-1]]
    colors += [rgb for _, rgb in _FIXED]
    return colors + [(0, 0, 0)] * (256 - len(colors))
