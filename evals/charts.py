"""The two charts of the README, as plain SVG."""

BLUE, ORANGE = "#257de0", "#f47230"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def text(x, y, words, size=13, color=INK, anchor="start", weight=400) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def line(x1, y1, x2, y2, color=GRID, width=1.0, dash="") -> str:
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash}/>'
    )


def svg(width: int, height: int, label: str, parts: list[str]) -> str:
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{label}" {FONT}>'
    )
    return "\n".join(
        [head, f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *parts, "</svg>\n"]
    )


def levers(m: dict) -> str:
    """One bar for each choice, with its 95% interval."""
    rows = sorted(m["levers"].items(), key=lambda i: -i[1]["difference"])
    left, top, step, wide = 320, 78, 40, 310
    low = min(0, *(d["low"] for _, d in rows))
    high = max(d["high"] for _, d in rows)

    def x(v: float) -> float:
        return left + (v - low) / (high - low) * wide

    bottom = top + step * len(rows)
    parts = [
        text(20, 30, "What each choice is worth", 17, weight=600),
        text(20, 50, "Money over five months, 1 = one unit of the credit limit. Thin line: 95% "
             "interval.", 12, SOFT),
    ]  # fmt: skip
    for i, (name, d) in enumerate(rows):
        y = top + step * i + 8
        a, b = sorted((x(0), x(d["difference"])))
        r = min(4, (b - a) / 2)
        end = b if d["difference"] >= 0 else a
        back = -r if d["difference"] >= 0 else r
        start = a if d["difference"] >= 0 else b
        parts += [
            text(left - 14, y + 14, name, 13, anchor="end"),
            f'<path d="M{start:.1f} {y}H{end + back:.1f}Q{end:.1f} {y} {end:.1f} {y + r:.1f}'
            f'V{y + 20 - r:.1f}Q{end:.1f} {y + 20} {end + back:.1f} {y + 20}H{start:.1f}Z" '
            f'fill="{BLUE}"/>',
            line(x(d["low"]), y + 10, x(d["high"]), y + 10, INK, 1.5),
            text(x(max(d["high"], 0)) + 10, y + 14, f"{d['difference'] / 1000:+,.0f}k", 13),
        ]
    parts.append(line(x(0), top, x(0), bottom, SOFT))
    return svg(left + wide + 90, bottom + 20, "Money that each choice is worth", parts)


def months(m: dict) -> str:
    """Two charts under each other with the same months: the result and what the monitor saw."""
    left, wide = 60, 440
    marks = m["months"]

    def x(month: int) -> float:
        return left + (month - marks[0]) / (marks[-1] - marks[0]) * wide

    def panel(top, tall, low, high, ticks, show) -> tuple:
        def y(v: float) -> float:
            return top + tall - (v - low) / (high - low) * tall

        grid = [line(left, y(t), left + wide, y(t)) for t in ticks]
        grid += [text(left - 10, y(t) + 4, show(t), 12, SOFT, "end") for t in ticks]
        return y, grid

    def curve(points, y, color) -> list[str]:
        path = " ".join(f"{x(a):.1f},{y(b):.1f}" for a, b in points)
        dots = [
            f'<circle cx="{x(a):.1f}" cy="{y(b):.1f}" r="4" fill="{color}" stroke="#ffffff" '
            f'stroke-width="2"/>'
            for a, b in points
        ]
        return [
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>',
            *dots,
        ]

    two = m["policies"]["2"]
    y, parts = panel(92, 150, 0.4, 0.6, (0.4, 0.5, 0.6), lambda v: f"{100 * v:.0f}%")
    parts = [
        text(20, 30, "A model that is never trained again loses little, and the drift alarm "
             "stays silent", 17, weight=600),
        text(20, 50, "Labels two months late. The model that is never trained again has only read "
             "month 0.", 12, SOFT),
        text(20, 78, "Fraud caught with 200 reviews a day", 13, weight=600),
        *parts,
    ]  # fmt: skip
    for name, color, words, shift in (
        ("every month", BLUE, "trained every month", -6),
        ("never", ORANGE, "never trained again", 14),
    ):
        points = list(zip(marks, two[name]["by month"], strict=True))
        parts += curve(points, y, color)
        at = y(points[-1][1]) + shift
        parts += [
            f'<circle cx="{left + wide + 18}" cy="{at - 4:.1f}" r="4" fill="{color}"/>',
            text(left + wide + 28, at, f"{words}, {100 * points[-1][1]:.1f}%", 13),
        ]
    y, grid = panel(304, 90, 0, 0.12, (0, 0.05, 0.1), lambda v: f"{v:.2f}")
    seen = [
        (a["month"], a["score psi, 2 months late"])
        for a in m["alarms"]
        if a["score psi, 2 months late"] is not None
    ]
    parts += [
        text(20, 290, "Drift of its scores (PSI), known when the month starts", 13, weight=600),
        *grid,
        line(left, y(0.1), left + wide, y(0.1), SOFT, 1.5, "6 4"),
        text(left + wide + 10, y(0.1) + 4, "alarm over 0.10", 13),
        *curve(seen, y, ORANGE),
        *(text(x(a), 418, f"month {a}", 12, SOFT, "middle") for a in marks),
    ]
    return svg(720, 436, "Fraud caught by month with and without new training, and drift", parts)


def draw(m: dict) -> dict[str, str]:
    return {"levers.svg": levers(m), "months.svg": months(m)}
