"""Reconcile the two MM-IMG allocations reported with the mean-of-focal-pairs model comparator (CPU only, existing records).

For every source contrast (MM-TX, MM-IMG, TX-IMG) x model x task cell, compute Delta = J_source - J_model, where J_model is the
mean of the focal model's two MM P0 greedy pairwise agreements, under four eligibility/aggregation schemes:
  A  pair-specific eligibility, difference of means (each J averaged over its own eligible slides)   [= PRIMARY_COMPARATOR_RESULTS mean_focal_pairs]
  B  minimal matched set: slides eligible for the source pair AND both focal model pairs; slide-level paired difference
  C  factor-analysis common set: slides eligible for every non-budget factor family of the cell (source x3, model x2,
     prompt x3, greedy-vs-sampled x3, seed x3, plus the Qwen rerun); slide-level paired difference   [= FACTOR_AGREEMENT_FULL_PAIRWISE]
  D  scheme A's estimator (difference of separately averaged means) evaluated on scheme C's slides  (isolates aggregation)
All schemes use the same lecture-cluster bootstrap weights (22 lectures, seed 20260821, B = 10,000) via cclib/rlib.
Frozen v3 metric (N0). Writes ../COMPARATOR_ELIGIBILITY_CHECK.csv and ../logs/15_comparator_eligibility_log.json."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "@@MILU_ROOT@@/computational_evidence/scripts")
import cclib as C  # noqa: E402

OUT = Path(__file__).resolve().parent.parent
Wm = C.boot_weights()
CP = C.cond_paths()

def idx(m, t, lab):
    if lab in ("MM", "TX", "IMG"):
        return C.final_idx(m, t, lab)
    return C.load_index(CP[(m, t)][lab], "MM", t)

_S = {}
def S(m, t, lab):
    if (m, t, lab) not in _S:
        _S[(m, t, lab)] = C.set_index(idx(m, t, lab), t)
    return _S[(m, t, lab)]

def J(a, b):
    return C.jmap_sets(S(*a), S(*b))

def ci(d):
    lo, hi = C.pct_ci(C.boot_mean(d, Wm))
    return lo, hi

rows, log = [], {}
for t in C.TASKS:
    for m in C.MODELS:
        others = [o for o in C.MODELS if o != m]
        mod = [J((m, t, "MM"), (o, t, "MM")) for o in others]
        fam = {"src_MM-TX": [J((m, t, "MM"), (m, t, "TX"))], "src_MM-IMG": [J((m, t, "MM"), (m, t, "IMG"))],
               "src_TX-IMG": [J((m, t, "TX"), (m, t, "IMG"))], "model": mod,
               "prompt": [J((m, t, a if a != "P0" else "MM"), (m, t, b)) for a, b in itertools.combinations(("P0", "P1", "P2"), 2)],
               "greedy_vs_sampled": [J((m, t, "MM"), (m, t, f"S{i}")) for i in (1, 2, 3)],
               "seed": [J((m, t, f"S{a}"), (m, t, f"S{b}")) for a, b in itertools.combinations((1, 2, 3), 2)]}
        if "P0rep" in CP[(m, t)]:
            fam["rerun"] = [J((m, t, "MM"), (m, t, "P0rep"))]
        common = set(C.UNIVERSE)
        for ms in fam.values():
            for mp in ms:
                common &= set(mp)
        common = sorted(common)
        for sp in C.SOURCE_PAIRS:
            smap = fam["src_" + sp][0]
            # A: pair-specific difference of means
            sA = C.point(smap); mA = (C.point(mod[0]) + C.point(mod[1])) / 2
            bA = C.boot_mean(smap, Wm) - (C.boot_mean(mod[0], Wm) + C.boot_mean(mod[1], Wm)) / 2
            res = {"A_pair_specific": (len(smap), f"{len(mod[0])}/{len(mod[1])}", sA, mA, sA - mA, *C.pct_ci(bA))}
            # B / C: paired on a matched set; D: difference of separately averaged means on C's set
            kB = sorted(set(smap) & set(mod[0]) & set(mod[1]))
            for name, keys in (("B_matched_source_and_model_pairs", kB), ("C_factor_common_set", common)):
                d = {k: smap[k] - (mod[0][k] + mod[1][k]) / 2 for k in keys}
                js = {k: smap[k] for k in keys}; jm = {k: (mod[0][k] + mod[1][k]) / 2 for k in keys}
                res[name] = (len(keys), str(len(keys)), C.point(js), C.point(jm), C.point(d), *ci(d))
            sub = lambda mp: {k: mp[k] for k in common}
            bD = C.boot_mean(sub(smap), Wm) - (C.boot_mean(sub(mod[0]), Wm) + C.boot_mean(sub(mod[1]), Wm)) / 2
            sD = C.point(sub(smap)); mD = (C.point(sub(mod[0])) + C.point(sub(mod[1]))) / 2
            res["D_diff_of_means_on_common_set"] = (len(common), str(len(common)), sD, mD, sD - mD, *C.pct_ci(bD))
            log[f"{sp}|{C.cell_name(m, t)}|max_abs_bootstrap_diff_C_vs_D"] = float(np.nanmax(np.abs(
                bD - C.boot_mean({k: smap[k] - (mod[0][k] + mod[1][k]) / 2 for k in common}, Wm))))
            for sch, (ns, nm, js, jm, dl, lo, hi) in res.items():
                rows.append({"source_contrast": sp, "cell": C.cell_name(m, t), "scheme": sch, "N_source_pair": ns,
                             "N_model_pairs": nm, "J_source": C.r4(js), "J_model_mean_focal": C.r4(jm),
                             "delta_source_minus_model": C.r4(dl), "ci95_low": C.r4(lo), "ci95_high": C.r4(hi),
                             "classification": C.verdict(lo, hi)})

order = {"MM-TX": 0, "MM-IMG": 1, "TX-IMG": 2}
rows.sort(key=lambda r: (order[r["source_contrast"]], r["cell"], r["scheme"]))
C.write_csv(OUT / "COMPARATOR_ELIGIBILITY_CHECK.csv", rows)
alloc = {}
for sp in C.SOURCE_PAIRS:
    for sch in sorted({r["scheme"] for r in rows}):
        v = [r["classification"] for r in rows if r["source_contrast"] == sp and r["scheme"] == sch]
        alloc[f"{sp}|{sch}"] = f'{v.count("SOURCE")}:{v.count("MODEL")}:{v.count("UNRESOLVED")}'
log["allocations_S:M:U"] = alloc
(OUT / "logs").mkdir(exist_ok=True)
json.dump(log, open(OUT / "logs/15_comparator_eligibility_log.json", "w"), indent=1)
print(json.dumps(alloc, indent=1))
