"""Pixel canvas drawn with quadrant blocks: 2x2 pixels per character cell.

Pixels are palette indices in a flat bytearray, so fills are slice copies and
only rows that changed are sent to the terminal.
"""

import math

QUADS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"  # bit 0 TL, 1 TR, 2 BL, 3 BR
RESET = "\x1b[0m"


def to_256(rgb) -> int:
    r, g, b = (round(v / 255 * 5) for v in rgb)
    return 16 + 36 * r + 6 * g + b


class _CellCache(dict):
    """Maps four pixel indices to (escape sequence, character)."""

    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas

    def __missing__(self, quad):
        if len(self) > 60000:
            self.clear()
        fg, bg, mask = self._reduce(quad)
        cell = (self.canvas.sgr(fg, bg), QUADS[mask])
        self[quad] = cell
        return cell

    def _reduce(self, quad):
        colors = sorted(set(quad), key=lambda c: (-quad.count(c), c))
        if len(colors) == 1:
            return colors[0], colors[0], 0
        bg, fg = colors[0], colors[1]
        mask = 0
        for bit, c in enumerate(quad):
            if c == fg or (c != bg and self._closer(c, fg, bg)):
                mask |= 1 << bit
        return fg, bg, mask

    def _closer(self, c, a, b):
        pal = self.canvas.palette

        def dist(i, j):
            return sum((p - q) ** 2 for p, q in zip(pal[i], pal[j]))
        return dist(c, a) < dist(c, b)


class Canvas:
    def __init__(self, cols: int, rows: int, truecolor: bool = True):
        self.cols, self.rows = cols, rows
        self.w, self.h = cols * 2, rows * 2
        self.truecolor = truecolor
        self.px = bytearray(self.w * self.h)
        self.palette = [(0, 0, 0)] * 256
        self._cache = _CellCache(self)
        self._sgr = {}
        self._texts = {}
        self._prev = [None] * rows

    def set_palette(self, palette) -> None:
        if palette != self.palette:
            self.palette = list(palette)
            self._cache.clear()
            self._sgr.clear()
            self._prev = [None] * self.rows

    def invalidate(self) -> None:
        self._prev = [None] * self.rows

    def sgr(self, fg: int, bg: int) -> str:
        key = (fg, bg)
        if key not in self._sgr:
            f, b = self.palette[fg], self.palette[bg]
            if self.truecolor:
                s = "\x1b[38;2;%d;%d;%d;48;2;%d;%d;%dm" % (*f, *b)
            else:
                s = "\x1b[38;5;%d;48;5;%dm" % (to_256(f), to_256(b))
            self._sgr[key] = s
        return self._sgr[key]

    # --- drawing (pixel coordinates) ---------------------------------------
    def fill_rows(self, y0: int, y1: int, color: int) -> None:
        y0, y1 = max(0, y0), min(self.h, y1)
        if y1 > y0:
            self.px[y0 * self.w:y1 * self.w] = bytes((color,)) * ((y1 - y0) * self.w)

    def column(self, x: int, y0: int, y1: int, color: int) -> None:
        y0, y1 = max(0, y0), min(self.h, y1)
        if y1 > y0:
            self.px[y0 * self.w + x:y1 * self.w:self.w] = bytes((color,)) * (y1 - y0)

    def span(self, y: int, x0: int, x1: int, color: int) -> None:
        if 0 <= y < self.h:
            x0, x1 = max(0, x0), min(self.w, x1)
            if x1 > x0:
                self.px[y * self.w + x0:y * self.w + x1] = bytes((color,)) * (x1 - x0)

    def rect(self, x0: int, y0: int, x1: int, y1: int, color: int) -> None:
        for y in range(max(0, y0), min(self.h, y1)):
            self.span(y, x0, x1, color)

    def ellipse(self, cx, cy, rx, ry, color) -> None:
        for y in range(math.floor(cy - ry), math.ceil(cy + ry) + 1):
            k = 1.0 - ((y + 0.5 - cy) / max(ry, 0.5)) ** 2
            if k > 0:
                half = rx * math.sqrt(k)
                self.span(y, round(cx - half), max(round(cx + half), round(cx - half) + 1), color)

    def polygon(self, points, color) -> None:
        ys = [p[1] for p in points]
        for y in range(max(0, math.floor(min(ys))), min(self.h, math.ceil(max(ys)) + 1)):
            yc = y + 0.5
            xs = []
            for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1]):
                if (y0 <= yc) != (y1 <= yc):
                    xs.append(x0 + (yc - y0) * (x1 - x0) / (y1 - y0))
            xs.sort()
            for a, b in zip(xs[::2], xs[1::2]):
                self.span(y, round(a), max(round(b), round(a) + 1), color)

    def line(self, x0, y0, x1, y1, color, thick: int = 1) -> None:
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        if n > 4000:
            return
        for i in range(n + 1):
            x = round(x0 + (x1 - x0) * i / n)
            self.span(math.floor(y0 + (y1 - y0) * i / n), x, x + thick, color)

    # --- text (cell coordinates) -------------------------------------------
    def text(self, col: int, row: int, s: str, fg: int, bg: int = -1) -> None:
        """Write text; bg -1 keeps whatever the picture shows behind it."""
        if not 0 <= row < self.rows:
            return
        if col < 0:
            s, col = s[-col:], 0
        s = s[:max(0, self.cols - col)]
        if s:
            self._texts.setdefault(row, []).append((col, s, fg, bg))

    def center(self, row: int, s: str, fg: int, bg: int = -1) -> None:
        self.text((self.cols - len(s)) // 2, row, s, fg, bg)

    # --- output ------------------------------------------------------------
    def frame(self) -> str:
        """Escape sequences that bring the terminal up to date."""
        out = []
        w = self.w
        cache = self._cache
        for r in range(self.rows):
            a = r * 2 * w
            data = bytes(self.px[a:a + 2 * w])
            texts = self._texts.get(r)
            state = (data, texts)
            if state == self._prev[r]:
                continue
            self._prev[r] = state
            top, bot = data[:w], data[w:]
            cells = [cache[q] for q in zip(top[::2], top[1::2], bot[::2], bot[1::2])]
            for col, s, fg, bg in texts or ():
                for i, ch in enumerate(s, col):
                    cells[i] = (self.sgr(fg, top[i * 2] if bg < 0 else bg), ch)
            out.append("\x1b[%d;1H" % (r + 1))
            last = None
            for style, ch in cells:
                if style != last:
                    out.append(style)
                    last = style
                out.append(ch)
        self._texts = {}
        if not out:
            return ""
        return "\x1b[?2026h" + "".join(out) + RESET + "\x1b[?2026l"
