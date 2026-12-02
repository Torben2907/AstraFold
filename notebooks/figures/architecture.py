"""
Overview figure of the AstraFold model with contact tokens (main branch), drawn
with matplotlib so it can be regenerated and edited as code.

    python notebooks/figures/architecture.py   # writes architecture.{svg,pdf}
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STRUCT = "#377eb8"  # continuous part: frames, flow matching
TOKEN = "#ff7f00"  # discrete part: contact tokens
NEUTRAL = "#4d4d4d"
FILL = {STRUCT: "#deebf7", TOKEN: "#fee6ce", NEUTRAL: "#f0f0f0"}


def _box(ax, x, y, w, h, text, color=NEUTRAL, fontsize=9, dashed=False, bold=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
            fc=FILL[color], ec=color, lw=1.4, ls="--" if dashed else "-",
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            weight="bold" if bold else "normal")
    return (x, y, w, h)


def _arrow(ax, start, end, color=NEUTRAL, lw=1.2, rad=0.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10, color=color,
                        lw=lw, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2)
    )


def _route(ax, points, color=NEUTRAL, lw=1.2):
    """Polyline through `points` with an arrow head on the last segment."""
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round")
    _arrow(ax, points[-2], points[-1], color, lw)


def right(b):
    return (b[0] + b[2], b[1] + b[3] / 2)


def left(b):
    return (b[0], b[1] + b[3] / 2)


def top(b):
    return (b[0] + b[2] / 2, b[1] + b[3])


def bottom(b):
    return (b[0] + b[2] / 2, b[1])


def draw_architecture():
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set(xlim=(-0.4, 16), ylim=(-1.6, 7.4))
    ax.set_axis_off()

    # Column titles
    for x, label in [(1.6, "Inputs"), (5.0, "Embedders"), (9.3, "Trunk"),
                     (14.1, "Outputs and losses")]:
        ax.text(x, 7.15, label, ha="center", fontsize=10, weight="bold", color=NEUTRAL)

    # Inputs
    seq = _box(ax, 0.3, 5.6, 2.6, 0.75, "sequence\n(one-hot, $N \\times 4$)")
    time = _box(ax, 0.3, 4.55, 2.6, 0.75, "flow time $t$")
    tok = _box(ax, 0.3, 3.5, 2.6, 0.75,
               "contact tokens\n$c_i \\in \\{0, 1, \\mathrm{MASK}\\}$", TOKEN)
    frames = _box(ax, 0.3, 2.2, 2.6, 0.95,
                  "noisy frames\n$T_i^{(t)} = (R_i^{(t)}, \\mathbf{x}_i^{(t)})$", STRUCT)
    sc = _box(ax, 0.3, 1.1, 2.6, 0.75, "self-conditioning $\\mathbf{x}_{sc}$\n(off)",
              dashed=True, fontsize=8)

    # Embedders
    node = _box(ax, 3.8, 4.5, 2.4, 1.0, "node embedder\n$s_i$")
    edge = _box(ax, 3.8, 2.2, 2.4, 1.0, "edge embedder\n$z_{ij}$")
    for b in (seq, time):
        _arrow(ax, right(b), left(node))
    _arrow(ax, right(tok), left(node), TOKEN, lw=2.2)
    ax.text(3.35, 3.55, "tokens only\nenter here", fontsize=7.5, color=TOKEN,
            ha="center", va="top", style="italic")
    _arrow(ax, (3.4, 2.45), (3.8, 2.45), STRUCT)
    _route(ax, [right(sc), (3.6, 1.47), (3.6, 2.3), (3.8, 2.3)], NEUTRAL)
    _arrow(ax, bottom(node), top(edge))

    # Trunk: one expanded block, repeated B times
    ax.add_patch(FancyBboxPatch((7.0, 0.95), 4.6, 5.85,
                                boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc="white", ec=NEUTRAL, lw=1.2, ls="--"))
    ax.text(11.45, 6.55, "$\\times\\, B = 6$", ha="right", fontsize=10)
    steps = [
        ("invariant point attention\n(uses $s_i$, $z_{ij}$, $T_i$)", NEUTRAL),
        ("sequence transformer", NEUTRAL),
        ("node transition", NEUTRAL),
        ("backbone update\n$T_i \\leftarrow T_i \\circ \\Delta T_i$", STRUCT),
        ("edge transition", NEUTRAL),
    ]
    boxes, y = [], 5.65
    for text, color in steps:
        boxes.append(_box(ax, 7.4, y, 3.8, 0.78, text, color, fontsize=8.5))
        y -= 1.0
    for a, b in zip(boxes, boxes[1:]):
        _arrow(ax, bottom(a), top(b))
    ipa_y = boxes[0][1]
    _route(ax, [right(node), (6.6, 5.0), (6.6, ipa_y + 0.62), (7.4, ipa_y + 0.62)])
    _route(ax, [right(edge), (6.8, 2.7), (6.8, ipa_y + 0.39), (7.4, ipa_y + 0.39)])
    _route(ax, [(2.9, 2.45), (3.4, 2.45), (3.4, 1.95), (7.2, 1.95),
                (7.2, ipa_y + 0.16), (7.4, ipa_y + 0.16)], STRUCT)
    ax.text(5.0, 1.78, "frames $T_i^{(t)}$", fontsize=7.5, color=STRUCT,
            ha="center", va="top")

    # Outputs
    out_frames = _box(ax, 12.4, 4.9, 3.4, 1.15,
                      "clean frames $\\hat T_i^{(1)}$\n"
                      "$\\mathcal{L}_{\\mathrm{trans}} + \\mathcal{L}_{\\mathrm{rot}}$",
                      STRUCT)
    out_tors = _box(ax, 12.4, 3.35, 3.4, 1.15,
                    "torsion head: 9 angles $\\hat{\\tau}_{ik}$\n"
                    "$\\mathcal{L}_{\\mathrm{tors}}$ (only for $t > 0.25$)", STRUCT)
    out_tok = _box(ax, 12.4, 1.8, 3.4, 1.15,
                   "token head: $p_\\theta(c_i = 1)$\n"
                   "$\\mathcal{L}_{\\mathrm{tok}}$ (CE on masked tokens)", TOKEN)
    trunk_out = (11.6, 3.9)
    for b, color in ((out_frames, STRUCT), (out_tors, STRUCT), (out_tok, TOKEN)):
        _arrow(ax, trunk_out, left(b), color)

    # Sampling loop
    loop = _box(
        ax, 0.3, -1.45, 15.5, 0.95,
        "sampling ($t$ = 0.01 → 1, 50 steps):   Euler step on the frames "
        "$\\mathbf{x} \\leftarrow \\mathbf{x} + \\Delta t\\,"
        "(\\hat{\\mathbf{x}}^{(1)} - \\mathbf{x})/(1-t)$   +   reveal each masked "
        "token with prob. $\\Delta t / (1-t)$, value $\\sim p_\\theta(c_i)$",
        fontsize=9,
    )
    _arrow(ax, (14.1, 1.8), (14.1, -0.5), NEUTRAL)
    _route(ax, [(0.3, -0.97), (0.0, -0.97), (0.0, 2.67), (0.3, 2.67)], STRUCT)
    _route(ax, [(0.0, 2.67), (0.0, 3.87), (0.3, 3.87)], TOKEN)
    ax.text(-0.1, 0.6, "next step", rotation=90, fontsize=7.5, ha="right",
            va="center", color=NEUTRAL)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = Path(__file__).resolve().parent
    fig = draw_architecture()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(out / f"architecture.{ext}", bbox_inches="tight", dpi=150)
