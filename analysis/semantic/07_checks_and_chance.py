#!/usr/bin/env python3
"""Validation checks (b) and (c) and the TX-IMG relation floor test (ANALYSIS_PLAN.md sections 6b, 6c and 8).

(b) identical non-empty P0 sets give 1 under every configuration; slide pairs (s, pi(s)) with no allowed cross pair
    give 0; co-empty gives None and one-empty gives 0; J_sem >= J_exact (same item sets) for every slide pair that
    script 13 evaluates (each model's three source pairs and the three MM model pairs, both tasks).
(c) chance baseline: J(A_a(s), A_b(pi(s))) for every source-contrast cell and J(A_m1(s), A_m2(pi(s))) for every MM
    model pair, with the eligibility of cclib.jmap_sets; for every configuration and for exact matching.
Floor: per model, J_sem(TX-IMG, relations) minus its chance baseline, 95% lecture-cluster CI (one weight matrix,
    cclib.boot_mean of each per-slide map), primary configuration.
Writes check_b.json, chance_baseline.csv and floor_test.json."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
pi = S.partner_map(C)
IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
CONFIGS = [(e, p, x) for e in S.ENCODERS for p in S.PERCENTILES for x in ("primary", "variant")]
PRIMARY = ("mpnet", "p99", "primary")
shift = lambda st: {s: st.get(pi[s]) for s in C.UNIVERSE}  # B'(s) = B(pi(s))


def sets_for(text):
    return {k: S.make_sets(C, v, k[1], S.ITEM_TEXT[(k[1], text)]) for k, v in IDX.items()}


def matcher(enc, pct, text):
    E = S.Emb(enc) if enc not in _E else _E[enc]
    _E[enc] = E
    tau = S.thresholds(enc, pct)
    return {t: S.SemanticMatcher(E, t, text, tau[t], S.ITEM_TEXT[(t, text)]) for t in C.TASKS}


_E = {}
check_b = {"identical_sets_give_1": {}, "no_allowed_pair_gives_0": {}, "edge_cases": {}, "J_sem_ge_J_exact": {}}
chance_rows = []
floor = {}
SETCACHE = {x: sets_for(x) for x in ("primary", "variant")}
SETCACHE["N0"] = {k: C.set_index(v, k[1]) for k, v in IDX.items()}


def chance(SETS, jfun, label):
    C.jacc = jfun
    for t in C.TASKS:
        mp = {}
        for p in itertools.combinations(C.MODELS, 2):
            mm = C.jmap_sets(SETS[(p[0], t, "MM")], shift(SETS[(p[1], t, "MM")]))
            mp[p] = mm
            chance_rows.append({"configuration": label, "kind": "model pair (MM, P0)", "task": C.TL[t],
                                "pair_or_contrast": "-".join(C.SHORT[x] for x in p), "model": "", "J_chance": C.r4(C.point(mm)), "N": len(mm)})
        chance_rows.append({"configuration": label, "kind": "model pairs, all-pairs mean", "task": C.TL[t], "pair_or_contrast": "all pairs",
                            "model": "", "J_chance": C.r4(float(np.mean([C.point(v) for v in mp.values()]))), "N": "/".join(str(len(v)) for v in mp.values())})
        for m in C.MODELS:
            for sp in C.SOURCE_PAIRS:
                a, b = sp.split("-")
                sm = C.jmap_sets(SETS[(m, t, a)], shift(SETS[(m, t, b)]))
                chance_rows.append({"configuration": label, "kind": "source contrast", "task": C.TL[t], "pair_or_contrast": sp,
                                    "model": C.SHORT[m], "J_chance": C.r4(C.point(sm)), "N": len(sm)})


# exact matching on the published N0 sets and on the semantic item sets
chance(SETCACHE["N0"], S.exact_jacc, "exact | N0 (published lexical)")
for x in ("primary", "variant"):
    chance(SETCACHE[x], S.exact_jacc, f"exact | {x} item sets")

for enc, pct, text in CONFIGS:
    lab = f"{enc} | {pct} | {text}"
    M = matcher(enc, pct, text)
    SETS = SETCACHE[text]
    disp = lambda x, y: (None if not (x or y) else M["triples" if next(iter(x or y)).count("|") == 2 else "concepts"](x, y))
    # (b1) identical sets
    n = bad = 0
    for k, st in SETS.items():
        for v in st.values():
            if v:
                n += 1
                bad += M[k[1]](v, v) != 1.0
    check_b["identical_sets_give_1"][lab] = {"sets": n, "failures": bad}
    # (b2) no allowed cross pair -> 0 ; (b4) J_sem >= J_exact
    n0 = bad0 = 0
    for m in C.MODELS:
        for t in C.TASKS:
            st = SETS[(m, t, "MM")]
            for s in C.UNIVERSE:
                a_, b_ = st.get(s), st.get(pi[s])
                if a_ and b_:
                    A, B = sorted(a_), sorted(b_)
                    _, allowed = M[t].pair_arrays(A, B)
                    if not allowed.any():
                        n0 += 1
                        bad0 += M[t](a_, b_) != 0.0
    check_b["no_allowed_pair_gives_0"][lab] = {"slide_pairs": n0, "failures": bad0}
    ge_n = ge_bad = 0
    worst = 0.0
    for t in C.TASKS:
        pairs = [((p[0], t, "MM"), (p[1], t, "MM")) for p in itertools.combinations(C.MODELS, 2)]
        pairs += [((m, t, a), (m, t, b)) for m in C.MODELS for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG"))]
        for x, y in pairs:
            for s in C.UNIVERSE:
                a_, b_ = SETS[x].get(s), SETS[y].get(s)
                if a_ is None or b_ is None or not (a_ or b_):
                    continue
                js, je = M[t](a_, b_), S.exact_jacc(a_, b_)
                ge_n += 1
                if js < je - 1e-12:
                    ge_bad += 1
                    worst = min(worst, js - je)
    check_b["J_sem_ge_J_exact"][lab] = {"slide_pairs": ge_n, "failures": ge_bad, "most_negative_difference": worst}
    check_b["edge_cases"][lab] = {t: {"co_empty_is_None": M[t](set(), set()) is None,
                                      "one_empty_is_0": M[t](set(), next(v for v in SETS[(C.MODELS[0], t, "MM")].values() if v)) == 0.0}
                                  for t in C.TASKS}
    chance(SETS, disp, lab)
    if (enc, pct, text) == PRIMARY:
        Wm = C.boot_weights()
        C.jacc = disp
        for m in C.MODELS:
            st = SETS[(m, "triples", "TX")], SETS[(m, "triples", "IMG")]
            obs = C.jmap_sets(st[0], st[1])
            ch = C.jmap_sets(st[0], shift(st[1]))
            C.jacc = S.exact_jacc
            obs_ex = C.jmap_sets(SETCACHE["N0"][(m, "triples", "TX")], SETCACHE["N0"][(m, "triples", "IMG")])
            C.jacc = disp
            d = C.boot_mean(obs, Wm) - C.boot_mean(ch, Wm)
            lo, hi = C.pct_ci(np.asarray(d))
            mmj = [C.point(C.jmap_sets(SETS[(p[0], "triples", "MM")], SETS[(p[1], "triples", "MM")]))
                   for p in itertools.combinations(C.MODELS, 2)]
            floor[C.SHORT[m]] = {"J_lex_N0": C.r4(C.point(obs_ex)), "J_sem": C.r4(C.point(obs)), "J_sem_chance": C.r4(C.point(ch)),
                                 "difference": C.r4(C.point(obs) - C.point(ch)), "ci95": [C.r4(lo), C.r4(hi)],
                                 "lifted_off_floor": bool(lo > 0), "N": len(obs), "N_chance": len(ch),
                                 "MM_model_pair_J_sem_all_pairs_mean": C.r4(float(np.mean(mmj)))}
check_b["PASS"] = all(v["failures"] == 0 for k in ("identical_sets_give_1", "no_allowed_pair_gives_0", "J_sem_ge_J_exact")
                      for v in check_b[k].values()) and all(all(x.values()) for v in check_b["edge_cases"].values() for x in v.values())
(S.HERE / "check_b.json").write_text(json.dumps(check_b, indent=1) + "\n")
C.write_csv(S.HERE / "chance_baseline.csv", chance_rows)
(S.HERE / "floor_test.json").write_text(json.dumps({"configuration": "mpnet | p99 | primary", "per_model": floor}, indent=1) + "\n")
print("check (b) PASS:", check_b["PASS"])
print(json.dumps(floor, indent=1))
