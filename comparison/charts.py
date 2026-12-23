"""Small SVG charts for the report. Standard library only."""

from html import escape

INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
# One fixed color per method, in every chart. Checked for color blindness.
COLORS = {"tuned": "#257de0", "prompted": "#f47230", "rules": "#00b894"}
WIDTH, LEFT, RIGHT = 760, 230, 60
STEPS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.25)


def percent(value, signed=False):
    """A share as a percentage, or a change between shares in points."""
    return f"{100 * value:+.0f}" if signed else f"{100 * value:.0f}%"


def _text(x, y, text, size=12, color=INK, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{escape(text)}</text>')


def _line(x1, y1, x2, y2, color, width=1, extra=""):
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}" {extra}/>')


def _dot(x, y, color):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>'


def _axis(low, high):
    """Round tick values that cover low to high, at most eight of them."""
    step = next((s for s in STEPS if (high - low) / s <= 7), STEPS[-1])
    first, last = int(low // step), int(-(-high // step))
    return [i * step for i in range(first, max(last, first + 1) + 1)]


def _svg(height, title, subtitle, notice, legend, body):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
             f'height="{height}" role="img" aria-label="{escape(title, quote=True)}" '
             'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
             f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
             _text(16, 26, title, 16, weight=600), _text(16, 45, subtitle, 12, MUTED)]
    x = 16
    for key, name in legend.items():
        parts += [_dot(x + 5, 65, COLORS[key]), _text(x + 15, 69, name)]
        x += 34 + 6.6 * len(name)
    if notice:
        parts += [f'<rect x="0" y="{height - 26}" width="{WIDTH}" height="26" fill="#fff3d6"/>',
                  _text(WIDTH / 2, height - 9, notice, 12, anchor="middle", weight=600)]
    return "\n".join([*parts, *body, "</svg>"]) + "\n"


def dot_plot(title, subtitle, rows, legend, notice="", signed=False, show_values=True):
    """rows: [(label, {method: {"value", "lower", "upper"}})]. Bounds may be None."""
    found = [v for _, cells in rows for c in cells.values() for v in (c["value"], c["lower"], c["upper"])
             if v is not None]
    ticks = _axis(min([0, *found]), max([0, *found]))
    scale = (WIDTH - LEFT - RIGHT) / (ticks[-1] - ticks[0])

    def at(value):
        return LEFT + (value - ticks[0]) * scale

    top, lane = 88, 17
    band = lane * len(legend) + 16
    bottom = top + band * len(rows)
    body = [_line(at(t), top, at(t), bottom, AXIS if t == 0 else GRID) for t in ticks]
    body += [_text(at(t), bottom + 17, percent(t, signed) if t else "0", 11, MUTED, "middle") for t in ticks]
    for i, (label, cells) in enumerate(rows):
        middle = top + band * (i + 0.5)
        body.append(_text(LEFT - 14, middle + 4, label, anchor="end"))
        for j, key in enumerate(legend):
            cell = cells.get(key)
            if not cell or cell["value"] is None:
                continue
            y = middle + (j - (len(legend) - 1) / 2) * lane
            end = cell["value"]
            if cell["lower"] is not None:
                body.append(_line(at(cell["lower"]), y, at(cell["upper"]), y, COLORS[key], 2, 'stroke-linecap="round"'))
                end = cell["upper"]
            body.append(_dot(at(cell["value"]), y, COLORS[key]))
            if show_values:
                body.append(_text(at(end) + 10, y + 4, percent(cell["value"], signed), 11, MUTED))
    return _svg(bottom + 30 + (30 if notice else 0), title, subtitle, notice, legend, body)


def scatter(title, subtitle, x_name, y_name, points, legend, notice=""):
    """points: {method: (x, y)}, both shares. Each point is named beside its dot."""
    left, right, top, bottom = 70, WIDTH - 40, 112, 352
    xs, ys = _axis(0, 1), _axis(0, max([0.1, *(y for _, y in points.values())]))

    def across(v):
        return left + v / xs[-1] * (right - left)

    def up(v):
        return bottom - v / ys[-1] * (bottom - top)

    body = [_line(left, up(t), right, up(t), AXIS if t == 0 else GRID) for t in ys]
    body += [_text(left - 8, up(t) + 4, percent(t), 11, MUTED, "end") for t in ys]
    body += [_text(across(t), bottom + 17, percent(t), 11, MUTED, "middle") for t in xs]
    body += [_text((left + right) / 2, bottom + 38, x_name, 12, MUTED, "middle"), _text(16, top - 16, y_name, 12, MUTED)]
    taken = []
    for key, (x, y) in sorted(points.items(), key=lambda p: -p[1][1]):
        px, py = across(x), up(y)
        side = -1 if px > right - 150 else 1
        label_y = py + 4
        while any(abs(label_y - other) < 15 for other in taken):
            label_y += 15
        taken.append(label_y)
        body += [_dot(px, py, COLORS[key]), _text(px + 11 * side, label_y, legend[key], anchor="start" if side > 0 else "end")]
    return _svg(bottom + 50 + (30 if notice else 0), title, subtitle, notice, legend, body)
