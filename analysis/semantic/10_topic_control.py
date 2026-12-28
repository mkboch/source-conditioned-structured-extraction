#!/usr/bin/env python3
"""EXTRA ANALYSIS, added after the plan (DEVIATIONS.md D2): topic-matched chance baseline.

The chance baseline specified in the analysis plan (07_checks_and_chance.py) pairs slide s with a slide pi(s) of a DIFFERENT lecture.
This control pairs s with a different slide sigma(s) of the SAME lecture, so the partner shares the lecture topic:
  sigma(s): one slide drawn uniformly from the other slides of s's lecture; rng = default_rng(20260821), a fresh
  generator; slides visited in manifest order, candidates in manifest order.
Everything else is exactly as in 07: J(A_a(s), A_b(sigma(s))) per source-contrast cell and J(A_m1(s), A_m2(sigma(s)))
per MM model pair, with the eligibility of cclib.jmap_sets. Configurations: mpnet at p99 with primary and with variant
item text (tau unchanged, from THRESHOLDS.json), plus exact matching on the published N0 sets for reference.
For each cell, J_source - same-lecture chance and J_model (all-pairs mean) - same-lecture chance are given with a
95% lecture-cluster bootstrap CI (cclib.boot_weights / boot_mean / pct_ci, one weight matrix, as in the floor test).
No primary result, threshold or existing file is changed.
Writes chance_baseline_same_lecture.csv and semantic_topic_control.csv."""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
U = list(C.UNIVERSE)
rng = np.random.default_rng(S.SEED)
sigma = {}
for s in U:
    cand = [x for x in U if x[0] == s[0] and x != s]
    sigma[s] = cand[int(rng.integers(len(cand)))]
pi = S.partner_map(C)
assert all(sigma[s][0] == s[0] and sigma[s] != s for s in U)

IDX = {(m, t, s): C.final_idx(m, t, s) for m in C.MODELS for t in C.TASKS for s in ("MM", "TX", "IMG")}
shift = lambda st: {s: st.get(sigma[s]) for s in C.UNIVERSE}
W = C.boot_weights()


def sets_for(text):
    return {k: S.make_sets(C, v, k[1], S.ITEM_TEXT[(k[1], text)]) for k, v in IDX.items()}


E = S.Emb("mpnet")
tau = S.thresholds("mpnet", "p99")
CONFIGS = [("exact | N0 (published lexical)", {k: C.set_index(v, k[1]) for k, v in IDX.items()}, None, None)]
for text in ("primary", "variant"):
    M = {t: S.SemanticMatcher(E, t, text, tau[t], S.ITEM_TEXT[(t, text)]) for t in C.TASKS}
    CONFIGS.append((f"mpnet | p99 | {text}", sets_for(text), M, text))

# published / semantic agreement values (all-pairs-mean comparator rows of each run)
RUNS = {"exact | N0 (published lexical)": "exact_N0", "mpnet | p99 | primary": "sem_mpnet_p99_primary",
        "mpnet | p99 | variant": "sem_mpnet_p99_variant"}
cross = {}
for r in csv.DictReader(open(S.HERE / "chance_baseline.csv")):
    cross[(r["configuration"], r["kind"], r["task"], r["pair_or_contrast"], r["model"])] = r["J_chance"]

chance_rows, table = [], []
for label, SETS, M, text in CONFIGS:
    if M is None:
        C.jacc = S.exact_jacc
    else:
        C.jacc = lambda x, y, M=M: (None if not (x or y) else M["triples" if next(iter(x or y)).count("|") == 2 else "concepts"](x, y))
    res = {(r["source_contrast"], r["cell"]): r for r in csv.DictReader(open(S.HERE / "runs" / RUNS[label] / "results" / "PRIMARY_COMPARATOR_RESULTS.csv"))
           if r["comparator"] == "all_pairs_mean"}
    for t in C.TASKS:
        tl = C.TL[t]
        obs_mp, ch_mp = {}, {}
        for p in itertools.combinations(C.MODELS, 2):
            A, B = SETS[(p[0], t, "MM")], SETS[(p[1], t, "MM")]
            obs_mp[p] = C.jmap_sets(A, B)
            ch_mp[p] = C.jmap_sets(A, shift(B))
            pr = "-".join(C.SHORT[x] for x in p)
            chance_rows.append({"configuration": label, "kind": "model pair (MM, P0)", "task": tl, "pair_or_contrast": pr, "model": "",
                                "J_chance_same_lecture": C.r4(C.point(ch_mp[p])), "N": len(ch_mp[p]),
                                "J_chance_cross_lecture": cross[(label, "model pair (MM, P0)", tl, pr, "")]})
        jm_obs = float(np.mean([C.point(v) for v in obs_mp.values()]))
        jm_ch = float(np.mean([C.point(v) for v in ch_mp.values()]))
        bm_obs = np.mean([C.boot_mean(v, W) for v in obs_mp.values()], axis=0)
        bm_ch = np.mean([C.boot_mean(v, W) for v in ch_mp.values()], axis=0)
        chance_rows.append({"configuration": label, "kind": "model pairs, all-pairs mean", "task": tl, "pair_or_contrast": "all pairs", "model": "",
                            "J_chance_same_lecture": C.r4(jm_ch), "N": "/".join(str(len(v)) for v in ch_mp.values()),
                            "J_chance_cross_lecture": cross[(label, "model pairs, all-pairs mean", tl, "all pairs", "")]})
        mlo, mhi = C.pct_ci(np.asarray(bm_obs - bm_ch))
        for m in C.MODELS:
            for sp in C.SOURCE_PAIRS:
                a, b = sp.split("-")
                obs = C.jmap_sets(SETS[(m, t, a)], SETS[(m, t, b)])
                ch = C.jmap_sets(SETS[(m, t, a)], shift(SETS[(m, t, b)]))
                cx = cross[(label, "source contrast", tl, sp, C.SHORT[m])]
                chance_rows.append({"configuration": label, "kind": "source contrast", "task": tl, "pair_or_contrast": sp, "model": C.SHORT[m],
                                    "J_chance_same_lecture": C.r4(C.point(ch)), "N": len(ch), "J_chance_cross_lecture": cx})
                lo, hi = C.pct_ci(np.asarray(C.boot_mean(obs, W) - C.boot_mean(ch, W)))
                cell = f"{C.SHORT[m]}-{tl}"
                rr = res[(sp, cell)]
                assert abs(float(rr["J_source"]) - C.r4(C.point(obs))) < 1e-9, (label, sp, cell)
                assert abs(float(rr["J_model"]) - C.r4(jm_obs)) < 1e-9, (label, sp, cell)
                table.append({"configuration": label, "source_contrast": sp, "cell": cell,
                              "J_source": rr["J_source"], "J_model": rr["J_model"],
                              "chance_cross_lecture_source": cx, "chance_same_lecture_source": C.r4(C.point(ch)),
                              "J_source_minus_same_lecture_chance": C.r4(C.point(obs) - C.point(ch)),
                              "ci95_low": C.r4(lo), "ci95_high": C.r4(hi), "J_source_above_same_lecture_chance": bool(lo > 0),
                              "chance_cross_lecture_model": cross[(label, "model pairs, all-pairs mean", tl, "all pairs", "")],
                              "chance_same_lecture_model": C.r4(jm_ch),
                              "J_model_minus_same_lecture_chance": C.r4(jm_obs - jm_ch), "model_ci95_low": C.r4(mlo), "model_ci95_high": C.r4(mhi),
                              "verdict": rr["verdict"], "simul_verdict": rr["simul_verdict"], "N_source_pair": len(obs), "N_chance": len(ch)})

C.write_csv(S.HERE / "chance_baseline_same_lecture.csv", chance_rows)
C.write_csv(S.HERE / "semantic_topic_control.csv", table)
print(json.dumps({"rows": len(table), "same_lecture_partner_map_sha_input": len(sigma)}, indent=1))
