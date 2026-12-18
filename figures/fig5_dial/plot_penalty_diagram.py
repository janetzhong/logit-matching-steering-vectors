"""Figure 5: how the second vector of the dial (logit matching plus an animal penalty) is fitted.

Both loss terms train the same vector v; the term on favourite-animal prompts has weight 0.03 (SETTINGS in
experiment/run.py). Writes penalty-diagram.svg (plain SVG, no data).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHITE, GREY, RED = "#ffffff", "#e3e3e3", "#e07468"
V = '<tspan font-style="italic">v</tspan>'


def line(d):
    return f'<path d="{d}" fill="none" stroke="#444" stroke-width="1.3"/>'


def arrow(x, y0, y1):
    return line(f"M{x},{y0} L{x},{y1}") + line(f"M{x - 3},{y1 - 6.3:.1f} L{x},{y1} L{x + 3},{y1 - 6.3:.1f}")


def box(x, y, w, h, lines, fill=WHITE, size=13, extra=""):
    """A box centred on x with its top at y; lines: (baseline, text)."""
    return (f'<rect x="{x - w / 2}" y="{y}" width="{w}" height="{h}" rx="2.5" fill="{fill}" stroke="#444" stroke-width="1"/>'
            + "".join(f'<text x="{x}" y="{b}" font-size="{size}" fill="#222" text-anchor="middle"{extra}>{t}</text>'
                      for b, t in lines))


def branch(x, prompts, reference, target, weight):
    """One loss term: prompts -> (reference model, base + v) -> which logits are matched -> its weight."""
    l, r = x - 66, x + 66
    return "".join([
        box(x, 6, 200, 32, [(26.6, prompts)]),
        line(f"M{x},38 L{x},51"), line(f"M{l},51 L{r},51"), arrow(l, 51, 70), arrow(r, 51, 70),
        box(l, 70, 120, 40, reference, GREY), box(r, 70, 120, 40, [(94.5, f"Base + {V}")], GREY),
        line(f"M{l},110 L{l},122"), line(f"M{r},110 L{r},122"), line(f"M{l},122 L{r},122"), arrow(x, 122, 140),
        box(x, 140, 200, 32, [(160.6, target)]), line(f"M{x},172 L{x},198"),
        f'<text x="{x + 8}" y="189" font-size="12.5" fill="#555">{weight}</text>'])


if __name__ == "__main__":
    svg = "".join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 254" width="432" height="203" '
        'font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
        branch(128, "Number-list prompts", [(94.5, "Raccoon teacher")], "Match teacher logits", "× 1"),
        branch(412, "Favourite-animal prompts", [(86.8, "Unsteered"), (102.3, "base model")], "Match base logits", "× 0.03"),
        line("M128,198 L412,198"), arrow(270.0, 198, 216),
        box(270.0, 216, 250, 34, [(237.7, f"Optimise the same vector {V}")], RED, 13.5, ' font-weight="600"'), "</svg>"])
    (HERE / "penalty-diagram.svg").write_text(svg + "\n")
    print(HERE / "penalty-diagram.svg")
