"""Figure 1: how the steering vector v is made (top) and where it is added (bottom). Each square is one token at one
layer; coloured squares get +v.

(a) this post, logit matching: every layer, chat-header tokens only.  (b) mean-difference vector: one layer, every token.
Writes where-all-token.svg and where-header.svg (plain SVG, no data).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORANGE, LAVENDER, WHITE = "#f7c58b", "#cbbde6", "#ffffff"
LAYERS = ["L27", "⋮", "Lk", "⋮", "L0"]                      # top to bottom
GROUPS = [("Chat header", ["system", "You…", "user"]), ("User prompt", ["What", "animal", "?"]), ("Answer", ["I", "like", "…"])]
X0, W, H, DX, DY, GAP, Y0 = 74, 36, 24, 40, 29, 52, 92     # first square, square size, steps, gap between groups, top row


def text(x, y, t, size=12.5, fill="#555", extra=""):
    return f'<text x="{x}" y="{y}" text-anchor="middle" font-size="{size}"{extra} fill="{fill}">{t}</text>'


def box(x, lines, fill=WHITE):
    """A rounded box holding (text, size, colour, italic) lines."""
    y0 = 357 if len(lines) == 3 else 364.0
    ys = [y0, y0 + 17, y0 + 33]
    return (f'<rect x="{x}" y="338" width="182" height="60" rx="5" fill="{fill}" stroke="#444" stroke-width="1"/>'
            + "".join(text(x + 91.0, y, t, size, col, ' font-style="italic"' if it else "")
                      for y, (t, size, col, it) in zip(ys, lines)))


def diagram(tag, title, make_v, drop, on, color, note):
    """make_v: the top part (how v is made); drop: how far the layer grid is moved down to make room for it."""
    height = 296 + drop
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 546 {height}" width="546" height="{height}" '
         'font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
         f'<text x="2" y="20" font-size="17" fill="#222"><tspan font-weight="700">{tag}</tspan>  '
         f'<tspan font-weight="600">{title}</tspan></text>',
         f'<g id="make-v" transform="translate(0 -274)">{make_v}</g>',
         '<line id="divider" x1="2" y1="141" x2="544" y2="141" stroke="#cccccc" stroke-width="1"/>',
         f'<g id="add-v" transform="translate(0 {drop})">',
         '<line x1="18" y1="232" x2="18" y2="90" stroke="#444" stroke-width="1.3"/>',
         '<path d="M21.0,96.3 L18,90 L15.0,96.3" fill="none" stroke="#444" stroke-width="1.3"/>',
         '<text x="12" y="162.0" font-size="12.5" fill="#555" text-anchor="middle" transform="rotate(-90 12 162.0)">layer</text>']
    for li, lab in enumerate(LAYERS):
        y = Y0 + li * DY
        s.append(f'<text x="65" y="{y + 16.5}" text-anchor="end" font-size="12.5" fill="#555">{lab}</text>')
        for gi in range(3):
            for ti in range(3):
                x = X0 + gi * (2 * DX + W + 16) + ti * DX
                fill = color if on(gi, li) else WHITE
                s.append(f'<rect x="{x}" y="{y}" width="{W}" height="{H}" rx="2.5" fill="{fill}" stroke="#444" stroke-width="1"/>')
    for gi, (name, toks) in enumerate(GROUPS):
        x = X0 + gi * (2 * DX + W + 16)
        for ti, t in enumerate(toks):
            s.append(f'<text x="{x + ti * DX + W / 2}" y="249" text-anchor="middle" font-size="12" fill="#222">{t}</text>')
        mid, end = x + DX + W / 2, x + 2 * DX + W
        s.append(f'<path d="M{x + 2},257 q0,7 7,7 L{mid - 7},264 q7,0 7,7 q0,-7 7,-7 L{end - 9},264 q7,0 7,-7" '
                 'fill="none" stroke="#444" stroke-width="1.1"/>')
        s.append(f'<text x="{mid}" y="288" text-anchor="middle" font-size="14" fill="#222">{name}</text>')
    s += note + ['</g>', '</svg>']
    return "".join(s)


ONE_LAYER_NOTE = ['<line x1="484" y1="162.0" x2="459" y2="162.0" stroke="#444" stroke-width="1.3"/>',
                  '<path d="M465.3,159.0 L459,162.0 L465.3,165.0" fill="none" stroke="#444" stroke-width="1.3"/>',
                  '<text x="489" y="159.0" font-size="13" fill="#222">add v at</text>',
                  '<text x="489" y="175.0" font-size="13" fill="#222">one layer</text>']
EVERY_LAYER_NOTE = ['<text x="132.0" y="68" text-anchor="middle" font-size="13" fill="#222">add v at every layer</text>',
                    '<line x1="132.0" y1="73" x2="132.0" y2="88" stroke="#444" stroke-width="1.3"/>',
                    '<path d="M129.0,81.7 L132.0,88 L135.0,81.7" fill="none" stroke="#444" stroke-width="1.3"/>']

GREY, INK = ("#555", "#222")
MEAN_DIFF = "".join([
    text(264, 326, "v is a difference of mean activations", 14),
    box(36, [("mean activation", 12.5, GREY, False), ("with the concept", 13, INK, False)]),
    text(231, 375, "−", 20, INK),
    box(244, [("mean activation", 12.5, GREY, False), ("without the concept", 13, INK, False), ("(neutral or opposite)", 11.5, "#777", True)]),
    text(439, 375, "=", 20, INK),
    f'<rect x="452" y="350" width="44" height="36" rx="3" fill="{LAVENDER}" stroke="#444" stroke-width="1"/>',
    text(474, 374, "v", 15, INK, ' font-style="italic"')])
LOGIT_MATCHING = "".join([
    text(264, 326, "v is trained to match a reference model’s logits on the same user prompts", 14),
    box(49, [("logits of", 12.5, GREY, False), ("reference model", 13, INK, False), ("(prompted, fine-tuned or RL)", 11.5, "#777", True)]),
    '<line x1="237" y1="368" x2="291" y2="368" stroke="#444" stroke-width="1.3"/>',
    '<path d="M243.3,365 L237,368 L243.3,371" fill="none" stroke="#444" stroke-width="1.3"/>',
    '<path d="M284.7,365 L291,368 L284.7,371" fill="none" stroke="#444" stroke-width="1.3"/>',
    text(264, 360, "train", 12),
    box(297, [("logits of", 12.5, GREY, False), ("frozen base model + v", 13, INK, False)], ORANGE)])

if __name__ == "__main__":
    (HERE / "where-all-token.svg").write_text(diagram(
        "(b)", "Mean-difference, all-token steering (common)", MEAN_DIFF, 72,
        lambda g, l: l == 2, LAVENDER, ONE_LAYER_NOTE) + "\n")
    (HERE / "where-header.svg").write_text(diagram(
        "(a)", "Logit-matching, header-only steering (this post)", LOGIT_MATCHING, 100,
        lambda g, l: g == 0, ORANGE, EVERY_LAYER_NOTE) + "\n")
    print(HERE / "where-all-token.svg", HERE / "where-header.svg")
