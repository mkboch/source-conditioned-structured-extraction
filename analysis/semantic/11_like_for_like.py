#!/usr/bin/env python3
"""Like-for-like verdict table (DEVIATIONS.md D3: a presentation added after the results; no new computation).

Reads the per-cell results (comparator all_pairs_mean) of runs already made under the plan and lays them side by
side, so that the effect of the item text (category kept or dropped; triple as one string or per component) is
separated from the effect of the matching rule (exact or semantic):

  concepts   lexical N0 (published: 'term category', exact)
             exact E1   (term only, exact)              exact N0c (term + category, exact)
             semantic primary (term only, p99)          semantic variant (term + identical category, p99)
  relations  lexical N0 (published, exact)              exact N0c (s|p|o per component, exact)
             semantic primary ('s | p | o' one string, p99)
             semantic variant (component-wise, p99)     the same under the plain dot product (planned arithmetic, D1)

Semantic columns are given for mpnet and bge at p99. Writes semantic_like_for_like_concepts.csv and
semantic_like_for_like_relations.csv (one row per cell: delta [CI] and marginal/simultaneous verdict for every
configuration; 9 + 9 = 18 cells) and semantic_like_for_like_counts.csv (SOURCE:MODEL:UNRESOLVED counts)."""
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

COLS = {
    "concepts": [("lexical N0 (published, term + category exact)", "exact_N0"),
                 ("exact E1 (term only)", "exact_E1"),
                 ("exact N0c (term + category, componentwise)", "exact_N0c"),
                 ("mpnet p99 primary (term only)", "sem_mpnet_p99_primary"),
                 ("mpnet p99 variant (term + category exact)", "sem_mpnet_p99_variant"),
                 ("bge p99 primary (term only)", "sem_bge_p99_primary"),
                 ("bge p99 variant (term + category exact)", "sem_bge_p99_variant")],
    "relations": [("lexical N0 (published)", "exact_N0"),
                  ("exact N0c (s|p|o componentwise)", "exact_N0c"),
                  ("mpnet p99 primary (one string)", "sem_mpnet_p99_primary"),
                  ("mpnet p99 variant (component-wise)", "sem_mpnet_p99_variant"),
                  ("mpnet p99 variant, plain dot product (D1)", "rawdot_mpnet_p99_variant"),
                  ("bge p99 primary (one string)", "sem_bge_p99_primary"),
                  ("bge p99 variant (component-wise)", "sem_bge_p99_variant"),
                  ("bge p99 variant, plain dot product (D1)", "rawdot_bge_p99_variant")],
}
ORDER = ["MM-TX", "MM-IMG", "TX-IMG"]
AB = {"SOURCE": "S", "MODEL": "M", "UNRESOLVED": "U"}


def load(run):
    return {(r["source_contrast"], r["cell"]): r for r in csv.DictReader(open(HERE / "runs" / run / "results" / "PRIMARY_COMPARATOR_RESULTS.csv"))
            if r["comparator"] == "all_pairs_mean"}


rows, counts = [], []
for task, cols in COLS.items():
    data = {lab: load(run) for lab, run in cols}
    ref = data[cols[0][0]]
    for sc in ORDER:
        cells = [c for (s, c) in ref if s == sc and c.endswith(task)]
        for lab, run in cols:
            d = data[lab]
            cm = Counter(AB[d[(sc, c)]["verdict"]] for c in cells)
            cs = Counter(AB[d[(sc, c)]["simul_verdict"]] for c in cells)
            counts.append({"task": task, "source_contrast": sc, "configuration": lab, "run": run,
                           "SMU_marginal": f"{cm['S']}:{cm['M']}:{cm['U']}", "SMU_simultaneous": f"{cs['S']}:{cs['M']}:{cs['U']}"})
        for c in cells:
            row = {"task": task, "source_contrast": sc, "cell": c}
            for lab, run in cols:
                r = data[lab][(sc, c)]
                row[f"{lab}: delta [CI]"] = f"{r['delta_source_minus_model']} [{r['ci95_low']}, {r['ci95_high']}]"
                row[f"{lab}: verdict marginal/simultaneous"] = f"{AB[r['verdict']]}/{AB[r['simul_verdict']]}"
            rows.append(row)

for task in COLS:
    out = [r for r in rows if r["task"] == task]
    with open(HERE / f"semantic_like_for_like_{task}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
with open(HERE / "semantic_like_for_like_counts.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(counts[0]))
    w.writeheader()
    w.writerows(counts)
for c in counts:
    print(c["task"], c["source_contrast"], c["SMU_marginal"], c["SMU_simultaneous"], c["configuration"], sep=" | ")
