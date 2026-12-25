"""Draw the seven report diagrams (docs/diagram-*.svg) from one shared style.

The drawings follow the code: kv_live.py (KV-prefix), torch_inject.py (additive)
and alive.py (runtime).   Run:  python scripts/draw_diagrams.py [OUTDIR]
"""
from __future__ import annotations

import os
import sys

INK, BLUE, RED, PUR, GREY, GOLD = "#2b2b2b", "#2f6f8f", "#b8322a", "#7d5ba6", "#66747f", "#caa15a"
SAND, PALE, WHITE = "#efe7d6", "#e3eef3", "#ffffff"


class Fig:
    def __init__(self, w: int, h: int, title: str):
        self.w, self.h, self.o = w, h, []
        self.o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                      'font-family="Georgia, \'Times New Roman\', serif">')
        self.o.append(f'<rect width="{w}" height="{h}" fill="{WHITE}"/><defs>')
        for c in (INK, BLUE, RED, PUR, GREY):
            self.o.append(f'<marker id="a{c[1:]}" markerWidth="12" markerHeight="10" refX="9" refY="4" orient="auto" '
                          f'markerUnits="userSpaceOnUse"><path d="M0,0 L10,4 L0,8 Z" fill="{c}"/></marker>')
        self.o.append("</defs>")
        self.text(w / 2, 36, title, size=22, bold=True)

    def text(self, x, y, s, c=INK, size=17, bold=False, anchor="middle", italic=False):
        self.o.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{c}" font-size="{size}"'
                      f'{" font-weight=\"bold\"" if bold else ""}{" font-style=\"italic\"" if italic else ""}>{s}</text>')

    def path(self, d, c=GREY, w=2.2, head=True, dash=False):
        self.o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="{w}"'
                      f'{" stroke-dasharray=\"7 5\"" if dash else ""}{f" marker-end=\"url(#a{c[1:]})\"" if head else ""}/>')

    def box(self, x, y, w, h, lines, fill=SAND, stroke=INK, size=17):
        self.o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        y0 = y + h / 2 + 6 - (len(lines) - 1) * 11
        for i, s in enumerate(lines):
            self.text(x + w / 2, y0 + 22 * i, s, size=size if i == 0 else size - 2, c=INK if i == 0 else "#555555")

    def dot(self, x, y, r, fill, stroke=INK):
        self.o.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')

    def state(self, x, y, s, r=48):
        self.dot(x, y, r, PALE, BLUE)
        self.text(x, y + 7, s, size=20)

    def save(self, out, name):
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(self.o + ["</svg>"]) + "\n")


def ran(out):
    f = Fig(1200, 600, "The reservoir carries state from one forward pass to the next")

    def model(x, name, label):
        f.text(x + 145, 80, name, size=19, bold=True)
        f.text(x + 145, 110, "output", GREY)
        f.path(f"M{x+145},150 V120")
        for y, s, fill in ((150, "upper layers", SAND), (240, "middle block", PALE), (330, "lower layers", SAND)):
            f.box(x, y, 290, 56, [s], fill)
        for y in (330, 240):
            f.path(f"M{x+145},{y} V{y-32}")
        for i, dx in enumerate((30, 68, 130, 172, 214, 256)):
            f.path(f"M{x+dx},427 V389", PUR if i < 2 else GREY)
            f.dot(x + dx, 440, 13, PUR if i < 2 else GOLD)
        f.text(x + 49, 476, "prefix", PUR)
        f.text(x + 193, 476, label, size=16)
        f.dot(x + 256, 268, 7, BLUE, BLUE)

    model(190, "Pass t", "“the word is …”")
    model(720, "Pass t+1", "text wiped, new prompt")
    for cx, s in ((70, "r(t−1)"), (600, "r(t)"), (1130, "r(t+1)")):
        f.state(cx, 330, s, 50)
        f.text(cx, 268, "reservoir", BLUE)
    for cx in (70, 600):
        f.path(f"M{cx+38},363 C{cx+70},400 {cx+95},436 {cx+134},440", RED, 2.6)
        f.text(cx + 50, 446, "W_out", RED)
        f.path(f"M{cx+384},268 C{cx+430},268 {cx+455},290 {cx+482},308", BLUE, 2.6)
        f.text(cx + 440, 256, "W_in", BLUE)
        f.path(f"M{cx+12},379 V500 Q{cx+12},512 {cx+24},512 H{cx+506} Q{cx+518},512 {cx+518},500 V383", BLUE, 2.6)
        f.text(cx + 265, 504, "W_r", BLUE)
    f.path("M110,566 h34", BLUE, 4, head=False)
    f.text(154, 572, "fixed and random: W_in, W_r", BLUE, 16, anchor="start")
    f.path("M440,566 h34", RED, 4, head=False)
    f.text(484, 572, "trained: W_out, and LoRA adapters in every layer (original weights frozen)", RED, 16, anchor="start")
    f.save(out, "diagram-ran.svg")


def architecture(out):
    f = Fig(1100, 390, "One reservoir update, once per forward pass")
    f.box(30, 90, 210, 76, ["x(t)", "middle-block activation"])
    f.box(30, 234, 210, 76, ["r(t−1)", "state from the last pass"], PALE, BLUE)
    f.dot(400, 200, 26, WHITE)
    f.text(400, 208, "+", size=26)
    f.path("M240,128 C310,128 345,150 378,180", BLUE, 2.6)
    f.text(320, 122, "W_in", BLUE)
    f.path("M240,272 C310,272 345,250 378,222", BLUE, 2.6)
    f.text(320, 292, "W_r", BLUE)
    f.box(490, 172, 96, 56, ["tanh"], WHITE)
    f.path("M427,200 H484", INK)
    f.path("M586,200 H646", INK)
    f.state(700, 200, "r(t)")
    f.path("M749,200 H856", RED, 2.6)
    f.text(800, 188, "W_out", RED)
    f.box(862, 162, 208, 76, ["back to the model", "vector or prefix tokens"])
    f.path("M700,249 V332 Q700,344 688,344 H147 Q135,344 135,332 V316", BLUE, 2.2, dash=True)
    f.text(420, 334, "kept for the next pass", BLUE, 16)
    f.text(550, 376, "Blue weights are fixed and random; the red readout is trained. Shown with leak rate a = 1.", "#555555", 16)
    f.save(out, "diagram-architecture.svg")


def two_methods(out):
    f = Fig(1100, 520, "Two ways to give the reservoir state to the model")
    f.path("M550,70 V500", "#cccccc", 1.5, head=False)
    for x, name in ((40, "Additive"), (590, "KV-prefix")):
        f.text(x + 235, 84, name, size=20, bold=True)
        for y, s, fill in ((130, "upper layers", SAND), (230, "middle block", PALE), (330, "lower layers", SAND)):
            f.box(x + 180, y, 270, 56, [s], fill)
        for y in (330, 230):
            f.path(f"M{x+315},{y} V{y-38 if y == 330 else 192}")
        f.path(f"M{x+315},130 V104")
        for dx in (250, 300, 350, 400) if name == "Additive" else (300, 340, 380, 420):
            f.path(f"M{x+dx},419 V392")
            f.dot(x + dx, 432, 13, GOLD)
    # additive: reads the block, updates, adds the new state to the block's output
    f.dot(355, 208, 14, WHITE, RED)
    f.text(355, 214, "+", RED, 20)
    f.state(100, 258, "r(t)", 44)
    f.path("M220,258 H150", BLUE, 2.6)
    f.text(184, 282, "W_in", BLUE)
    f.path("M118,217 C130,200 180,208 335,208", RED, 2.6)
    f.text(160, 192, "W_out", RED)
    f.text(355, 470, "input tokens", size=16)
    f.text(275, 502, "One vector, added at one block. Recall stayed at chance.", "#555555", 16)
    # prefix: previous state becomes tokens every layer can attend to
    f.state(650, 432, "r(t−1)", 44)
    f.path("M695,432 H776", RED, 2.6)
    f.text(733, 420, "W_out", RED)
    for x in (796, 834):
        f.path(f"M{x},419 V392", PUR)
        f.dot(x, 432, 13, PUR)
    f.state(650, 258, "r(t)", 44)
    f.path("M770,258 H700", BLUE, 2.6)
    f.text(734, 246, "W_in", BLUE)
    f.path("M650,387 V308", BLUE, 2.6)
    f.text(676, 352, "W_r", BLUE)
    f.text(815, 470, "prefix", PUR, 16)
    f.text(950, 470, "input tokens", size=16)
    f.text(825, 502, "8, 16 or 32 tokens that every layer can attend to.", "#555555", 16)
    f.save(out, "diagram-residual-reservoir.svg")


def transformer(out):
    f = Fig(1100, 500, "A standard transformer keeps nothing between passes")
    for x, name in ((50, "Pass t"), (630, "Pass t+1")):
        f.text(x + 210, 80, name, size=19, bold=True)
        f.text(x + 210, 110, "output (next token)", GREY)
        f.path(f"M{x+210},140 V120")
        f.box(x, 140, 420, 50, ["feed-forward"])
        f.path(f"M{x+210},230 V196")
        f.o.append(f'<rect x="{x}" y="230" width="420" height="136" rx="9" fill="{PALE}" stroke="{INK}" stroke-width="1.6"/>')
        f.text(x + 210, 254, "self-attention")
        xs = [x + 60 + 100 * i for i in range(4)]
        for i in range(3):
            f.path(f"M{xs[i]+10},{322} C{xs[i]+35},{296} {xs[i+1]-35},{296} {xs[i+1]-10},{322}", BLUE, 1.8)
        f.path(f"M{xs[0]},318 C{xs[0]+50},256 {xs[3]-50},256 {xs[3]},315", BLUE, 1.8)
        for q in xs:
            f.dot(q, 334, 14, BLUE)
            f.path(f"M{q},407 V372")
            f.dot(q, 420, 13, GOLD)
        f.text(x + 210, 458, "input tokens", size=16)
        f.text(x + 440, 200, "× N", GREY, 17)
    f.path("M550,140 V440", RED, 2.4, head=False, dash=True)
    f.text(550, 474, "nothing carried", RED, 16)
    f.save(out, "diagram-transformer.svg")


def reservoir_computing(out):
    f = Fig(1000, 470, "Classical reservoir computing: only the readout is trained")
    f.dot(480, 240, 150, "#f6efdc")
    n = [(400, 170), (500, 135), (580, 205), (480, 245), (395, 290), (490, 340), (575, 300)]

    def link(p, q, c=BLUE, w=2.0, rp=20, rq=22):
        dx, dy = q[0] - p[0], q[1] - p[1]
        d = (dx * dx + dy * dy) ** .5
        f.path(f"M{p[0]+dx*rp/d:.1f},{p[1]+dy*rp/d:.1f} L{q[0]-dx*rq/d:.1f},{q[1]-dy*rq/d:.1f}", c, w)

    for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (4, 5), (5, 3), (3, 6), (6, 5), (2, 6)):
        link(n[i], n[j])
    ins = [(110, 160), (110, 240), (110, 320)]
    for p, j in zip(ins, (0, 3, 4)):
        link(p, n[j], GREY, 2.4)
    for i in (2, 3, 6):
        link(n[i], (860, 240), RED, 2.6, rq=31)
    for p in ins:
        f.dot(*p, 20, GOLD)
    for p in n:
        f.dot(*p, 20, BLUE)
    f.dot(860, 240, 28, SAND)
    f.text(110, 80, "input", size=19, bold=True)
    f.text(480, 76, "reservoir", size=19, bold=True)
    f.text(860, 80, "output", size=19, bold=True)
    f.text(180, 428, "W_in: fixed, random", GREY)
    f.text(480, 428, "W_r: fixed, random", BLUE)
    f.text(790, 428, "W_out: trained", RED)
    f.save(out, "diagram-reservoir-computing.svg")


def echo(out):
    f = Fig(900, 430, "The echo state property: memory of an input fades")
    x0, y0 = 110, 350
    f.path(f"M{x0},{y0} H840", INK, 1.8)
    f.path(f"M{x0},{y0} V80", INK, 1.8)
    pts = [(200 + 6 * i, y0 - 220 * 2.718281828 ** (-i / 24)) for i in range(101)]
    f.path(f"M{x0},{y0} H200 V130", BLUE, 3.4, head=False)
    f.path("M" + " L".join(f"{x:.0f},{y:.1f}" for x, y in pts), BLUE, 3.4, head=False)
    f.dot(200, 130, 7, RED, RED)
    f.text(218, 128, "an input arrives", RED, anchor="start")
    f.text(440, 236, "its effect decays toward zero", BLUE, anchor="start")
    f.text(475, 390, "forward passes")
    f.o.append(f'<text transform="translate(78,215) rotate(-90)" text-anchor="middle" font-size="17" fill="{INK}">effect on the state r(t)</text>')
    f.text(475, 418, "Illustration, not measured data.", "#555555", 15)
    f.save(out, "diagram-echo-state.svg")


def runtime(out):
    f = Fig(1100, 440, "The always-alive runtime")
    f.box(30, 90, 190, 64, ["new input"])
    f.box(30, 206, 190, 64, ["idle timer"])
    f.box(290, 148, 170, 64, ["scheduler"])
    f.box(530, 132, 210, 96, ["forward pass", "reads and updates r(t)"], PALE, BLUE)
    f.box(810, 148, 130, 64, ["output gate"], size=16)
    f.path("M220,122 C255,122 255,168 284,170")
    f.path("M220,238 C255,238 255,192 284,190")
    f.path("M460,180 H524")
    f.path("M740,180 H804")
    f.path("M940,180 H1000")
    f.text(1046, 186, "speak")
    f.path("M875,148 V84 Q875,72 863,72 H387 Q375,72 375,84 V142")
    f.text(625, 64, "stay silent, wait for the next pass", GREY, 16)
    f.box(400, 310, 210, 70, ["context buffer", "the text so far"])
    f.box(660, 310, 210, 70, ["reservoir state r(t)", "kept in GPU memory"], PALE, BLUE)
    f.path("M505,310 C505,270 570,262 582,234")
    f.path("M690,234 V304", BLUE, 2.6)
    f.path("M722,310 V234", BLUE, 2.6)
    f.text(635, 418, "Both are kept between passes.", "#555555", 16)
    f.save(out, "diagram-runtime.svg")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "docs")
    os.makedirs(target, exist_ok=True)
    for draw in (ran, architecture, two_methods, transformer, reservoir_computing, echo, runtime):
        draw(target)
