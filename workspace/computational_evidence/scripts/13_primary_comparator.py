"""Primary comparator: all-model-pairs mean (chosen after data inspection, NOT preregistered).

For each of the 3 source contrasts x 6 cells (frozen N0 metric, full cohort, final outputs):
  * marginal 95% lecture-cluster bootstrap CI (seed 20260821, B = 10,000) and verdict;
  * simultaneous 95% max-|t| band across the 6 cells of the contrast;
  * common-slide version (slides eligible for the source pair AND all three model pairs);
  * leave-one-lecture-out verdict stability (one refit per left-out lecture: 22 at 1,062 slides, 23 at 1,117).
Sensitivity rows: extremal sensitivity (data-informed: equals the full-sample minimum), mean of focal pairs, and
each individual model pair. Writes results/PRIMARY_COMPARATOR_RESULTS.csv and logs/13_primary_comparator_log.json."""
import itertools
import json

import numpy as np

import cclib as C

Wm = C.boot_weights()
IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
SETS = {k: C.set_index(v, k[1]) for k, v in IDX.items()}
rows, boots = C.contrasts(SETS, Wm)
log = {}

# ---- simultaneous bands per (contrast, comparator) across the 6 cells
simul = {}
for sp in C.SOURCE_PAIRS:
    for mk in ("all_pairs_mean", "extremal_sensitivity"):
        cells = [c for (a, b, c) in boots if a == sp and b == mk]
        D = np.array([boots[(sp, mk, c)][0] for c in cells])
        B = np.vstack([boots[(sp, mk, c)][1] for c in cells]).T
        B = B[np.all(np.isfinite(B), axis=1)]
        se = B.std(axis=0, ddof=1)
        crit = float(np.quantile(np.max(np.abs(B - D) / se, axis=1), 0.95))
        for i, c in enumerate(cells):
            simul[(sp, mk, c)] = (crit, D[i] - crit * se[i], D[i] + crit * se[i])

# ---- common-slide and LOLO for the primary comparator
def lec_boot(mp, keep):
    W2 = C.boot_weights(k=len(keep))
    li = {l: i for i, l in enumerate(keep)}
    S, N = np.zeros(len(keep)), np.zeros(len(keep))
    for (lec, _), v in mp.items():
        if lec in li:
            S[li[lec]] += v
            N[li[lec]] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W2 @ S) / (W2 @ N)


extra = {}
for t in C.TASKS:
    MPm = {p: C.jmap_sets(SETS[(p[0], t, "MM")], SETS[(p[1], t, "MM")]) for p in itertools.combinations(C.MODELS, 2)}
    for m in C.MODELS:
        for sp in C.SOURCE_PAIRS:
            a, b = sp.split("-")
            smap = C.jmap_sets(SETS[(m, t, a)], SETS[(m, t, b)])
            ks = sorted(set(smap).intersection(*[set(v) for v in MPm.values()]))
            d = {k: smap[k] - np.mean([v[k] for v in MPm.values()]) for k in ks}
            lo, hi = C.pct_ci(C.boot_mean(d, Wm))
            cs = {"N_common": len(ks), "delta": C.r4(C.point(d)), "ci": [C.r4(lo), C.r4(hi)], "verdict": C.verdict(lo, hi)}
            full_v = next(r["verdict"] for r in rows if r["source_contrast"] == sp and r["comparator"] == "all_pairs_mean"
                          and r["cell"] == C.cell_name(m, t))
            same, rng = 0, []
            for L in C.LECTURES:
                keep = [l for l in C.LECTURES if l != L]
                s2 = {k: v for k, v in smap.items() if k[0] != L}
                mps = [{k: v for k, v in mp.items() if k[0] != L} for mp in MPm.values()]
                db = lec_boot(s2, keep) - np.mean([lec_boot(x, keep) for x in mps], axis=0)
                lo2, hi2 = C.pct_ci(db)
                same += C.verdict(lo2, hi2) == full_v
                rng.append(C.point(s2) - np.mean([C.point(x) for x in mps]))
            extra[(sp, C.cell_name(m, t))] = (cs, f"{same}/{len(C.LECTURES)}", [C.r4(min(rng)), C.r4(max(rng))])

out = []
ROLE = {"all_pairs_mean": "PRIMARY (chosen after data inspection; not preregistered)",
        "extremal_sensitivity": "SENSITIVITY (data-informed; equals full-sample minimum model-pair J)",
        "mean_focal_pairs": "SENSITIVITY", "pair_IG": "SENSITIVITY (individual pair)", "pair_IQ": "SENSITIVITY (individual pair)",
        "pair_GQ": "SENSITIVITY (individual pair)"}
for r in rows:
    k = (r["source_contrast"], r["comparator"], r["cell"])
    row = {"role": ROLE[r["comparator"]], **r}
    if k in simul:
        crit, lo, hi = simul[k]
        row.update({"simultaneous_crit": round(crit, 3), "simul_low": C.r4(lo), "simul_high": C.r4(hi), "simul_verdict": C.verdict(lo, hi)})
    if r["comparator"] == "all_pairs_mean":
        cs, lolo, rng = extra[(r["source_contrast"], r["cell"])]
        row.update({"common_slide_N": cs["N_common"], "common_slide_delta": cs["delta"], "common_slide_ci_low": cs["ci"][0],
                    "common_slide_ci_high": cs["ci"][1], "common_slide_verdict": cs["verdict"], "LOLO_same_verdict": lolo,
                    "LOLO_delta_min": rng[0], "LOLO_delta_max": rng[1]})
    out.append(row)
order = {k: i for i, k in enumerate(ROLE)}
out.sort(key=lambda r: (order[r["comparator"]], C.SOURCE_PAIRS.index(r["source_contrast"]), r["cell"]))
C.write_csv(C.RES / "PRIMARY_COMPARATOR_RESULTS.csv", out)

for sp in C.SOURCE_PAIRS:
    for mk in ROLE:
        v = [r for r in out if r["source_contrast"] == sp and r["comparator"] == mk]
        f = lambda key: f"{sum(x.get(key) == 'SOURCE' for x in v)}:{sum(x.get(key) == 'MODEL' for x in v)}:{sum(x.get(key) == 'UNRESOLVED' for x in v)}"
        log[f"{sp} | {mk}"] = {"marginal_SMU": f("verdict")} | ({"simultaneous_SMU": f("simul_verdict")} if "simul_verdict" in v[0] else {}) | \
            ({"common_slide_SMU": f("common_slide_verdict"), "LOLO": [x["LOLO_same_verdict"] for x in v]} if mk == "all_pairs_mean" else {})
log["model_pair_J_full_cohort"] = {t: {"".join(C.SHORT[x] for x in p): C.r4(C.point(C.jmap_sets(SETS[(p[0], t, "MM")], SETS[(p[1], t, "MM")])))
                                       for p in itertools.combinations(C.MODELS, 2)} for t in C.TASKS}
(C.LOGS / "13_primary_comparator_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
