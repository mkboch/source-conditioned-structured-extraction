#!/usr/bin/env python3
"""Verification of the like-for-like (variant) item text (added in the post-results verification audit; no statistic is changed).

Claim checked: under the variant item text
  * concepts: a pair of items is matched only if the normalized categories are identical (and the term cosine >= tau);
  * relations: a pair of triples is matched only if subject, predicate and object EACH reach their own tau.
A component is a violation if, recomputed on its own, it lies more than 1e-12 below tau. A component within 1e-12
below tau is counted separately as a floating-point tie: the matcher saw it at exactly tau (tau is a linear quantile
that can coincide with an observed cosine) and the single recomputation sums in a different order
(13_tie_sensitivity.py measures the effect of such ties on the results).
For every slide pair that script 13 evaluates (the three MM model pairs and each model's three source pairs, both
tasks), the matching is recomputed with a recording callback, and every matched pair is checked against the rule.
As a positive control, the same count is taken under the primary item text, where the rule is NOT imposed: matched
concept pairs with different categories, and matched triples with at least one component below its tau, must occur
there, otherwise the check would be vacuous.
All six variant configurations ({mpnet, bge} x {p95, p99, p999}) are checked, plus the primary configurations at the
same thresholds for the positive control. Writes variant_checks.json."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
SETS = {x: {k: S.make_sets(C, v, k[1], S.ITEM_TEXT[(k[1], x)]) for k, v in IDX.items()} for x in ("primary", "variant")}
PAIRS = {t: [((p[0], t, "MM"), (p[1], t, "MM")) for p in itertools.combinations(C.MODELS, 2)]
         + [((m, t, a), (m, t, b)) for m in C.MODELS for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG"))]
         for t in C.TASKS}
out = {}
for enc in S.ENCODERS:
    E = S.Emb(enc)
    for pct in S.PERCENTILES:
        tau = S.thresholds(enc, pct)
        for text in ("variant", "primary"):
            res = {}
            for t in C.TASKS:
                st = {"slide_pairs": 0, "matched_pairs": 0, "violations": 0, "blocked": 0, "ties": 0}
                key = "category_differs" if t == "concepts" else "component_below_tau"

                def cb(A, B, sim, allowed, r, c, t=t, st=st):
                    ta = [S.texts_for_key(t, "N0c", k) for k in A] if S.ITEM_TEXT[(t, text)] == "N0c" else None
                    tb = [S.texts_for_key(t, "N0c", k) for k in B] if ta is not None else None
                    sel = [(i, j) for i, j in zip(r, c) if allowed[i, j]]
                    st["matched_pairs"] += len(sel)
                    if ta is None:
                        return
                    if t == "concepts":
                        st["violations"] += sum(ta[i]["category"] != tb[j]["category"] for i, j in sel)
                        if text == "variant":  # positive control: term pairs at or above tau that the category rule blocks
                            same = np.array([[x["category"] == y["category"] for y in tb] for x in ta])
                            st["blocked"] += int(((sim >= tau[t]["item"]) & ~same).sum())
                    elif sel:
                        comp = {x: E.sim([ta[i][x] for i, _ in sel], [tb[j][x] for _, j in sel]).diagonal() for x in ("s", "p", "o")}
                        bad = np.zeros(len(sel), bool)
                        tie = np.zeros(len(sel), bool)
                        for x in ("s", "p", "o"):
                            bad |= comp[x] < tau[t][x] - 1e-12
                            tie |= (comp[x] < tau[t][x]) & (comp[x] >= tau[t][x] - 1e-12)
                        st["violations"] += int(bad.sum())
                        st["ties"] += int((tie & ~bad).sum())

                M = S.SemanticMatcher(E, t, text, tau[t], S.ITEM_TEXT[(t, text)], record=cb)
                for x, y in PAIRS[t]:
                    for s in C.UNIVERSE:
                        a, b = SETS[text][x].get(s), SETS[text][y].get(s)
                        if a is None or b is None or not (a or b):
                            continue
                        st["slide_pairs"] += 1
                        M(a, b)
                res[C.TL[t]] = {"slide_pairs": st["slide_pairs"], "matched_item_pairs": st["matched_pairs"],
                                key: st["violations"]}
                if t == "triples":
                    res[C.TL[t]]["component_within_1e-12_below_tau_on_recomputation (floating-point tie)"] = st["ties"]
                if t == "concepts" and text == "variant":
                    res[C.TL[t]]["term_pairs_at_or_above_tau_blocked_by_category"] = st["blocked"]
                if t == "concepts" and text == "primary":
                    res[C.TL[t]]["note"] = "primary concept items are term-only (E1): categories are not part of the item"
            out[f"{enc} | {pct} | {text}"] = res
            print(enc, pct, text, json.dumps(res))

v = {k: r for k, r in out.items() if k.endswith("variant")}
verdict = {
    "variant_concepts_never_match_across_categories": all(r["concepts"]["category_differs"] == 0 for r in v.values()),
    "variant_relations_every_component_reaches_tau": all(r["relations"]["component_below_tau"] == 0 for r in v.values()),
    "positive_control_primary_relations_has_component_failures": all(
        r["relations"]["component_below_tau"] > 0 for k, r in out.items() if k.endswith("primary")),
    "positive_control_variant_concepts_category_rule_blocks_pairs": all(
        r["concepts"]["term_pairs_at_or_above_tau_blocked_by_category"] > 0 for r in v.values()),
}
(S.HERE / "variant_checks.json").write_text(json.dumps({"checks": out, "verdict": verdict}, indent=1) + "\n")
print(json.dumps(verdict, indent=1))
