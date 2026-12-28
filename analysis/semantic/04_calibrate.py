#!/usr/bin/env python3
"""Label-free threshold calibration (ANALYSIS_PLAN.md section 4). Computes no agreement value and no contrast.

Null: for each model, MM P0 greedy outputs; every slide s where s and pi(s) (a slide of another lecture) are valid
with non-empty primary item sets; the similarity of every item of s with every item of pi(s); three models pooled.
Concepts: terms (E1). Relations: the triple string and, for the same item pairs, the subject, predicate and object
components. tau = numpy.quantile (linear) at 0.95 / 0.99 / 0.999. Writes analysis/semantic/THRESHOLDS.json."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
pi = S.partner_map(C)
digest = hashlib.sha256(json.dumps([[*s, *pi[s]] for s in C.UNIVERSE]).encode()).hexdigest()
SETS = {(m, t): S.make_sets(C, C.final_idx(m, t, "MM"), t, S.primary_item_set(t)) for m in C.MODELS for t in C.TASKS}
assert not S.RAW_DOT
out = {"seed": S.SEED, "similarity": "cosine; identical strings exactly 1; clipped to [-1, 1] (DEVIATIONS.md D1)", "partner_map_sha256": digest, "percentiles": S.PERCENTILES, "quantile_method": "numpy.quantile linear",
       "partner_map": "pi(s) uniform over slides of the other lectures; manifest order", "encoders": {}}
for enc in S.ENCODERS:
    E = S.Emb(enc)
    out["encoders"][enc] = {}
    for t in C.TASKS:
        roles = ("item",) if t == "concepts" else ("item", "s", "p", "o")
        null = {r: [] for r in roles}
        npairs = {m: 0 for m in C.MODELS}
        for m in C.MODELS:
            st = SETS[(m, t)]
            for s in C.UNIVERSE:
                a, b = st.get(s), st.get(pi[s])
                if not a or not b:  # invalid (None) or empty
                    continue
                npairs[m] += 1
                ta = [S.texts_for_key(t, S.primary_item_set(t), k) for k in sorted(a)]
                tb = [S.texts_for_key(t, S.primary_item_set(t), k) for k in sorted(b)]
                for r in roles:
                    null[r].append(E.sim([x[r] for x in ta], [x[r] for x in tb]).ravel())
        res = {}
        for r in roles:
            x = np.concatenate(null[r])
            q = {k: float(np.quantile(x, v)) for k, v in S.PERCENTILES.items()}
            res[r] = {"tau": q,  # full precision: the value used as the threshold (DEVIATIONS.md D1)
                      "n_item_comparisons": int(x.size), "n_slide_pairs": npairs, "n_slide_pairs_total": sum(npairs.values()),
                      "null_summary": {k: round(float(np.quantile(x, p)), 6) for k, p in
                                       (("p01", .01), ("p25", .25), ("p50", .5), ("p75", .75), ("p90", .9))} |
                                      {"mean": round(float(x.mean()), 6), "max": round(float(x.max()), 6),
                                       "share_equal_to_1": round(float((x == 1.0).mean()), 6)}}
        out["encoders"][enc][t] = res
(S.HERE / "THRESHOLDS.json").write_text(json.dumps(out, indent=1) + "\n")
for enc, d in out["encoders"].items():
    for t, rr in d.items():
        for r, v in rr.items():
            print(enc, t, r, v["tau"], v["n_item_comparisons"], v["n_slide_pairs_total"])
