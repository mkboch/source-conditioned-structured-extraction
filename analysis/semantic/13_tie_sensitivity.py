#!/usr/bin/env python3
"""Tie-at-threshold sensitivity (post-results verification audit; DEVIATIONS.md D5). No reported statistic is changed.

tau is a linear quantile of the null similarities and can coincide exactly with an observed similarity. A candidate
pair whose cosine equals tau is then matched (rule: sim >= tau), but a different floating-point summation order (other
BLAS, other hardware) can move that cosine by about 1e-16 and flip the decision. This script measures the exposure:
  1. for every semantic configuration, the number of candidate comparisons (item or component) within 1e-12 of its
     tau, over every slide pair script 13 evaluates;
  2. for every configuration with such comparisons, the full script-13 contrasts (cclib.contrasts, all six
     comparators, the published bootstrap weights) recomputed with tau itself (a check that this in-process path
     reproduces the committed run), tau - 1e-12 and tau + 1e-12, and compared with the
     committed run (point estimates, CIs and verdicts of the all-pairs-mean comparator).
Writes tie_sensitivity.json."""
import itertools
import json
import sys
from pathlib import Path
import csv

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
EPS = 1e-12
IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
SETS = {x: {k: S.make_sets(C, v, k[1], S.ITEM_TEXT[(k[1], x)]) for k, v in IDX.items()} for x in ("primary", "variant")}
PAIRS = {t: [((p[0], t, "MM"), (p[1], t, "MM")) for p in itertools.combinations(C.MODELS, 2)]
         + [((m, t, a), (m, t, b)) for m in C.MODELS for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG"))]
         for t in C.TASKS}
Wm = C.boot_weights()
out = {}
for enc in S.ENCODERS:
    E = S.Emb(enc)
    for pct in S.PERCENTILES:
        tau = S.thresholds(enc, pct)
        for text in ("primary", "variant"):
            near = {}
            for t in C.TASKS:
                n = 0
                for x, y in PAIRS[t]:
                    for s in C.UNIVERSE:
                        a, b = SETS[text][x].get(s), SETS[text][y].get(s)
                        if not a or not b:
                            continue
                        A, B = sorted(a), sorted(b)
                        ta = [S.texts_for_key(t, S.ITEM_TEXT[(t, text)], k) for k in A]
                        tb = [S.texts_for_key(t, S.ITEM_TEXT[(t, text)], k) for k in B]
                        roles = ("s", "p", "o") if (t == "triples" and text == "variant") else ("item",)
                        for r in roles:
                            if tau[t][r] >= 1.0:
                                continue  # tau = 1: identical strings only (D1), no floating-point tie possible
                            M = E.sim([z[r] for z in ta], [z[r] for z in tb])
                            n += int((np.abs(M - tau[t][r]) < EPS).sum())
                near[C.TL[t]] = n
            lab = f"{enc} | {pct} | {text}"
            rec = {"comparisons_within_1e-12_of_tau": near}
            if any(near.values()):
                run = {(r["source_contrast"], r["cell"]): r for r in csv.DictReader(
                    open(S.HERE / "runs" / f"sem_{enc}_{pct}_{text}" / "results" / "PRIMARY_COMPARATOR_RESULTS.csv"))
                    if r["comparator"] == "all_pairs_mean"}
                for sign, lab2 in ((0, "tau_as_committed (path check)"), (-1, "tau_minus_1e-12"), (1, "tau_plus_1e-12")):
                    tt = {t: {r: (v + sign * EPS if v < 1.0 else v) for r, v in tau[t].items()} for t in C.TASKS}
                    Ms = {t: S.SemanticMatcher(E, t, text, tt[t], S.ITEM_TEXT[(t, text)]) for t in C.TASKS}
                    C.jacc = lambda a, b, Ms=Ms: (None if not (a or b) else Ms["triples" if next(iter(a or b)).count("|") == 2 else "concepts"](a, b))
                    rows, _ = C.contrasts(SETS[text], Wm, comparators=("all_pairs_mean",))
                    diff = []
                    for r in rows:
                        o = run[(r["source_contrast"], r["cell"])]
                        for k in ("J_source", "J_model", "delta_source_minus_model", "ci95_low", "ci95_high", "verdict"):
                            if str(r[k]) != o[k] and not (k != "verdict" and float(r[k]) == float(o[k])):
                                diff.append({"contrast": r["source_contrast"], "cell": r["cell"], "field": k, "committed": o[k], "recomputed": r[k]})
                    rec[lab2] = {"fields_differing_from_committed_run": len(diff), "verdict_changes": [d for d in diff if d["field"] == "verdict"],
                                 "examples": diff[:6]}
            out[lab] = rec
            print(lab, json.dumps(rec)[:300])
(S.HERE / "tie_sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")
