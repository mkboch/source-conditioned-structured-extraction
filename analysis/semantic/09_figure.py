#!/usr/bin/env python3
"""Fig_semantic_vs_lexical.pdf (ANALYSIS_PLAN.md section 9): for the 18 cells, the lexical contrast (published N0,
all-pairs comparator) against the semantic contrast (primary configuration), each with its simultaneous six-cell
band; marker shape and colour by source contrast; y = x and zero lines. Reads semantic_primary_deltas.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "semantic_primary_deltas.csv")))
STYLE = {  # categorical slots 1-3 of the reference palette (validated together for scatter); shape is a second channel
    "MM-TX": ("#257de0", "o", "MM–TX (image removed)"),
    "MM-IMG": ("#f47230", "s", "MM–IMG (transcript removed)"),
    "TX-IMG": ("#00b894", "^", "TX–IMG (unimodal swap)"),
}
OFFSET = {  # label placement (points) where default labels would collide
    ("TX-IMG", "Q-concepts"): (-5, 3), ("TX-IMG", "I-concepts"): (2, -5), ("TX-IMG", "G-concepts"): (5, 3),
    ("TX-IMG", "G-relations"): (-5, 2), ("TX-IMG", "I-relations"): (-5, 2), ("TX-IMG", "Q-relations"): (-5, -3),
    ("MM-TX", "I-relations"): (-5, -4), ("MM-TX", "I-concepts"): (5, 3), ("MM-IMG", "Q-relations"): (5, -3),
}
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#d9d9d9", "#ffffff"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(5.2, 6.4))
lo = -0.55
hi = 0.22
ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=0.8, ls=(0, (4, 3)), zorder=1)
ax.axhline(0, color=GRID, lw=0.8, zorder=0)
ax.axvline(0, color=GRID, lw=0.8, zorder=0)
ax.text(-0.215, -0.235, "y = x", color=TEXT2, fontsize=7, ha="left", va="top")
for r in rows:
    col, mk, _ = STYLE[r["source_contrast"]]
    x, y = float(r["delta_lex"]), float(r["delta_sem"])
    xl, xh, yl, yh = (float(r[k]) for k in ("simul_low_lex", "simul_high_lex", "simul_low_sem", "simul_high_sem"))
    ax.plot([xl, xh], [y, y], color=col, lw=1.2, alpha=0.55, solid_capstyle="round", zorder=2)
    ax.plot([x, x], [yl, yh], color=col, lw=1.2, alpha=0.55, solid_capstyle="round", zorder=2)
    ax.scatter([x], [y], s=46, marker=mk, color=col, edgecolors=SURF, linewidths=1.5, zorder=3)
    m, t = r["cell"].split("-")
    off = OFFSET.get((r["source_contrast"], r["cell"]), (5, 3))
    ax.annotate(f"{m}-{'c' if t == 'concepts' else 'r'}", (x, y), xytext=off, textcoords="offset points", fontsize=6.5,
                color=TEXT2, ha="right" if off[0] < 0 else "left", va="top" if off[1] < 0 else "bottom")
ax.set_xlim(-0.25, 0.22)
ax.set_ylim(lo, 0.14)
ax.set_aspect("equal")
ax.set_xlabel("Δ lexical (published exact match, N0)")
ax.set_ylabel("Δ semantic (all-mpnet-base-v2, τ = 99th percentile of the null)")
ax.set_title("Source minus model agreement, 18 cells, all-pairs comparator", fontsize=8.5, color=TEXT, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
handles = [plt.Line2D([], [], marker=mk, ls="", color=col, markeredgecolor=SURF, markersize=7, label=lab)
           for col, mk, lab in STYLE.values()]
ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7, labelcolor=TEXT)
fig.text(0.01, 0.005, "Bars: simultaneous six-cell 95% bands (max-|t|), 10,000 lecture-cluster resamples, 23 lectures.\n"
         "Δ < 0: source-dominated; Δ > 0: model-dominated.\nCell labels: I/G/Q = InternVL3-14B / Gemma-4-31B-it / "
         "Qwen3-VL-32B-Instruct; c = concepts, r = relations.", fontsize=6, color=TEXT2, va="bottom")
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(HERE / "Fig_semantic_vs_lexical.pdf", facecolor=SURF, metadata={"CreationDate": None, "Creator": None, "Producer": None})
fig.savefig(Path(__import__("os").environ.get("SEMANTIC_WORK", HERE)) / "Fig_semantic_vs_lexical_preview.png", dpi=160, facecolor=SURF)
print("figure written")
