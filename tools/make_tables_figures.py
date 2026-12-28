#!/usr/bin/env python3
"""Draw summary tables and figures from the released aggregate results of the 1,117-slide cohort.

    python3 tools/make_tables_figures.py --out DIR

These are summary views for checking the aggregate results; they are not the paper's figures (docs/PAPER_MAP.md
lists the files the paper's data figures are drawn from). Every plotted number is read from results/cohort_1117/...,
nothing is recomputed here.
Outputs: fig_factor_sensitivity_1117.png/.pdf, fig_relation_budget_1117.png/.pdf, tables_1117.md
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--cohort", default="1117", choices=["1117"])
ap.add_argument("--out", type=Path, required=True, help="output directory OUTSIDE the release")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
R = lambda c: HERE / "results" / f"cohort_{c}"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # validated categorical slots 1-4, fixed order
MODELS = [("InternVL3-14B", "InternVL3-14B"), ("Gemma-4-31B", "Gemma-4-31B"), ("Qwen3-VL-32B-Instruct", "Qwen3-VL-32B")]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def read(c, rel):
    return list(csv.DictReader(open(R(c) / rel)))


# ------------------------------------------------------------ figure: factor sensitivity (matched slides per cell)
FACT = [("source: remove image (MM vs TX)", "Source: remove image"), ("source: remove transcript (MM vs IMG)", "Source: remove transcript"),
        ("source: unimodal swap (TX vs IMG)", "Source: TX vs IMG"), ("prompt wording (P0/P1/P2, greedy)", "Prompt wording"),
        ("decoding: greedy vs sampled T0.7", "Greedy vs sampled"), ("seed at T0.7", "Seed (T = 0.7)"),
        ("model (focal vs each other model, MM P0 greedy)", "Model"), ("deterministic rerun (noise floor)", "Greedy rerun")]


def fig_factor(c):
    rows = {(r["model"], r["task"], r["factor"]): r for r in read(c, "computational_evidence/results/FACTOR_AGREEMENT_FULL.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    off = {0: -0.22, 1: 0.0, 2: 0.22}
    for ax, task in zip(axes, ("concepts", "relations")):
        for j, (m, ml) in enumerate(MODELS):
            for i, (fk, fl) in enumerate(FACT):
                r = rows.get((m, task, fk))
                if not r:
                    continue
                y = i + off[j]
                v, lo, hi = float(r["mean_disagreement_common"]), float(r["ci95_low"]), float(r["ci95_high"])
                ax.plot([lo, hi], [y, y], color=SERIES[j], linewidth=2, solid_capstyle="round", zorder=2)
                ax.scatter([v], [y], s=30, color=SERIES[j], edgecolor=SURF, linewidth=1.2, zorder=3, label=ml if i == 0 else None)
        ax.set_yticks(range(len(FACT))); ax.set_yticklabels([f[1] for f in FACT])
        ax.set_ylim(len(FACT) - 0.5, -0.5); ax.set_xlim(0, 1.02)
        ax.set_xlabel("Mean disagreement (1 - Jaccard)")
        ax.set_title("Concepts" if task == "concepts" else "Relations", color=INK, fontsize=10, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    n_lec = "23 lectures, 1,117 slides" if c == "1117" else "22 lectures, 1,062 slides"
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, -0.03, f"Cohort: {n_lec}. Dot = mean over slides valid in every configuration of the cell; line = 95% lecture-cluster\n"
             "bootstrap CI. Greedy rerun exists for Qwen3-VL-32B only (separate session). Source rows: P0 prompt, greedy.", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"fig_factor_sensitivity_{c}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


# ------------------------------------------------------------ figure: relation budget 512 vs 1,024 (invalid share)
def fig_budget(c):
    E = json.load(open(R(c) / "publication_evidence/results/EXPERIMENT_RECOUNT.json"))["A_full_cohort_512_vs_1024"]
    keys = [f"{m}|{s}" for m, _ in MODELS for s in ("MM", "TX", "IMG")]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    w = 0.36
    for i, (lab, f) in enumerate((("512 tokens", "512"), ("1,024 tokens", "1024"))):
        for x, k in enumerate(keys):
            d = E[k]
            v = d[f"invalid_{f}_pct"]; lo, hi = d[f"invalid_{f}_ci_pct"]
            ax.bar(x + (i - 0.5) * w, v, width=w - 0.04, color=SERIES[i], label=lab if x == 0 else None, edgecolor=SURF, linewidth=1)
            ax.plot([x + (i - 0.5) * w] * 2, [lo, hi], color=INK, linewidth=0.8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([f"{k.split('|')[1]}\n{dict(MODELS)[k.split('|')[0]]}" if k.endswith("|TX") else k.split("|")[1] for k in keys], fontsize=8)
    ax.set_ylabel("Invalid relation outputs (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    n_lec = "23 lectures, 1,117 slides" if c == "1117" else "22 lectures, 1,062 slides"
    ax.set_title(f"Relation outputs invalid at each token ceiling (greedy, P0; {n_lec})", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(a.out / f"fig_relation_budget_{c}.{ext}", dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


# ------------------------------------------------------------ tables
def tables(c, cmp):
    L = []
    core = {x: json.load(open(R(x) / "publication_evidence/results/CORE_RECOUNT.json")) for x in filter(None, (c, cmp))}
    L.append(f"# Summary tables (cohort {c}" + (f", compared with {cmp}" if cmp else "") + ")\n")
    L.append("## Source agreement (union-non-empty Jaccard) and model comparator levels\n")
    hdr = "| cell | J MM-TX | J MM-IMG | J TX-IMG | J model (all pairs) |" + (" J MM-TX | J MM-IMG | J TX-IMG | J model |" if cmp else "")
    L += [hdr + "\n", "|" + "---|" * (hdr.count("|") - 1) + "\n"]
    for cell, v in core[c]["comparator_levels"].items():
        row = f"| {cell} | {v['J_MM-TX']} | {v['J_MM-IMG']} | {v['J_TX-IMG']} | {v['J_model_all_pairs_mean']} |"
        if cmp:
            w = core[cmp]["comparator_levels"][cell]
            row += f" {w['J_MM-TX']} | {w['J_MM-IMG']} | {w['J_TX-IMG']} | {w['J_model_all_pairs_mean']} |"
        L.append(row + "\n")
    if cmp:
        L.append(f"\nLeft block: cohort {c}; right block: cohort {cmp}.\n")
    L.append("\n## Source vs model (primary comparator: all-pairs mean); delta = J_source - J_model, 95% lecture-cluster CI\n\n")
    pr = {x: [r for r in read(x, "computational_evidence/results/PRIMARY_COMPARATOR_RESULTS.csv") if r["comparator"] == "all_pairs_mean"] for x in filter(None, (c, cmp))}
    L.append("| contrast | cell | delta | CI | class |" + (f" class ({cmp}) |" if cmp else "") + "\n")
    L.append("|---|---|---|---|---|" + ("---|" if cmp else "") + "\n")
    other = {(r["source_contrast"], r["cell"]): r for r in pr.get(cmp, [])}
    for r in pr[c]:
        line = f"| {r['source_contrast']} | {r['cell']} | {r['delta_source_minus_model']} | [{r['ci95_low']}, {r['ci95_high']}] | {r['verdict']} |"
        if cmp:
            o = other[(r["source_contrast"], r["cell"])]["verdict"]
            line += f" {o}{' (changed)' if o != r['verdict'] else ''} |"
        L.append(line + "\n")
    (a.out / f"tables_{c}.md").write_text("".join(L))


fig_factor(a.cohort)
fig_budget(a.cohort)
tables(a.cohort, None)
print("written to", a.out)
