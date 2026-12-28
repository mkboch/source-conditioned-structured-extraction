"""Independent recount (from raw records) of the full-cohort comparisons not covered by script 04:
  1. source-vs-model contrasts under alternative comparator definitions + individual model-pair verdicts,
     simultaneous max-|t| band, common-slide version, leave-one-lecture-out verdict stability;
  2. prompt sensitivity vs stochastic (T0.7) sensitivity;
  3. concept-budget 512 -> 1,024 diagnostic (add-on A1).
Uses only the frozen v3_metrics rules via rlib (validity, item sets, union-non-empty Jaccard) and the frozen lecture
bootstrap (seed 20260821, B = 10,000). Reads frozen trees read-only; writes ../results/CORE_RECOUNT.json only."""
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "@@MILU_ROOT@@/analysis_recovery_2026_11/scripts")
from rlib import (MODELS, TASKS, TL, SHORT, LECTURES, boot_weights, boot_mean, pct_ci, point, final_idx, cond_paths,  # noqa: E402
                  load_index, jmap, is_valid, item_set, verdict, read_jsonl, AV)

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
RR = AV / "analysis_recovery_2026_11"
Wm = boot_weights()
r4 = lambda x: round(float(x), 4)
res = {}

# ------------------------------------------------------------------ 1. comparators
SM = {(m, t, p): jmap(final_idx(m, t, p.split("-")[0]), final_idx(m, t, p.split("-")[1]), t)
      for m in MODELS for t in TASKS for p in ("MM-TX", "MM-IMG", "TX-IMG")}
MP = {(t, frozenset(p)): jmap(final_idx(p[0], t, "MM"), final_idx(p[1], t, "MM"), t) for t in TASKS for p in itertools.combinations(MODELS, 2)}
st = lambda mp: (point(mp), boot_mean(mp, Wm))
SUB = {("InternVL3-14B", "concepts"): "Qwen3-VL-32B-Instruct", ("InternVL3-14B", "triples"): "Qwen3-VL-32B-Instruct",
       ("Gemma-4-31B", "concepts"): "Qwen3-VL-32B-Instruct", ("Gemma-4-31B", "triples"): "Qwen3-VL-32B-Instruct",
       ("Qwen3-VL-32B-Instruct", "concepts"): "InternVL3-14B", ("Qwen3-VL-32B-Instruct", "triples"): "Gemma-4-31B"}
grid, boots, levels = {}, {}, {}
for m in MODELS:
    for t in TASKS:
        cell = f"{SHORT[m]}-{TL[t]}"
        S = {p: st(SM[(m, t, p)]) for p in ("MM-TX", "MM-IMG", "TX-IMG")}
        levels[cell] = {"J_" + p: r4(S[p][0]) for p in S} | {"N_" + p: len(SM[(m, t, p)]) for p in S}
        others = [o for o in MODELS if o != m]
        f = {o: st(MP[(t, frozenset((m, o)))]) for o in others}
        allp = {"".join(SHORT[x] for x in p): st(MP[(t, frozenset(p))]) for p in itertools.combinations(MODELS, 2)}
        Md = {"extremal_sensitivity": f[SUB[(m, t)]],
              "mean_focal_pairs": ((f[others[0]][0] + f[others[1]][0]) / 2, (f[others[0]][1] + f[others[1]][1]) / 2),
              "all_pairs_mean": (np.mean([v[0] for v in allp.values()]), np.mean([v[1] for v in allp.values()], axis=0)),
              **{f"pair_{k}": v for k, v in allp.items()}}
        levels[cell].update({"J_model_" + k: r4(v[0]) for k, v in Md.items()})
        levels[cell]["extremal_is_fullsample_min"] = min(others, key=lambda o: f[o][0]) == SUB[(m, t)]
        for sk, (sp, sb) in S.items():
            for mk, (mp, mb) in Md.items():
                lo, hi = pct_ci(sb - mb)
                grid[f"{sk}|{mk}|{cell}"] = {"delta": r4(sp - mp), "ci": [r4(lo), r4(hi)], "verdict": verdict(lo, hi)}
                boots[(sk, mk, cell)] = (sp - mp, sb - mb)
summary = {}
for sk in ("MM-TX", "MM-IMG", "TX-IMG"):
    for mk in ("extremal_sensitivity", "mean_focal_pairs", "all_pairs_mean", "pair_IG", "pair_IQ", "pair_GQ"):
        v = [grid[k]["verdict"] for k in grid if k.startswith(f"{sk}|{mk}|")]
        summary[f"{sk} vs {mk}"] = f"{v.count('SOURCE')}:{v.count('MODEL')}:{v.count('UNRESOLVED')}"
res["comparator_levels"] = levels
res["comparator_grid"] = grid
res["comparator_SMU_summary"] = summary

# simultaneous max-|t| band for the extremal rule
cells = [k[2] for k in boots if k[0] == "MM-IMG" and k[1] == "extremal_sensitivity"]
D = np.array([boots[("MM-IMG", "extremal_sensitivity", c)][0] for c in cells])
Bm = np.vstack([boots[("MM-IMG", "extremal_sensitivity", c)][1] for c in cells]).T
ok = np.all(np.isfinite(Bm), axis=1)
Bm = Bm[ok]
se = Bm.std(axis=0, ddof=1)
crit = float(np.quantile(np.max(np.abs(Bm - D) / se, axis=1), 0.95))
res["simultaneous_extremal"] = {"critical_value": round(crit, 3),
                                 **{c: {"delta": r4(D[i]), "band": [r4(D[i] - crit * se[i]), r4(D[i] + crit * se[i])],
                                        "verdict": verdict(D[i] - crit * se[i], D[i] + crit * se[i])} for i, c in enumerate(cells)}}

# common-slide version + leave-one-lecture-out (extremal rule)
cs, lolo = {}, {}
for m in MODELS:
    for t in TASKS:
        cell = f"{SHORT[m]}-{TL[t]}"
        a, b = SM[(m, t, "MM-IMG")], MP[(t, frozenset((m, SUB[(m, t)])))]
        ks = sorted(set(a) & set(b))
        d = {k: a[k] - b[k] for k in ks}
        lo, hi = pct_ci(boot_mean(d, Wm))
        cs[cell] = {"N_common": len(ks), "N_source": len(a), "N_model": len(b), "delta": r4(point(d)), "ci": [r4(lo), r4(hi)], "verdict": verdict(lo, hi)}
        full = grid[f"MM-IMG|extremal_sensitivity|{cell}"]["verdict"]
        same, rng = 0, []
        for L in LECTURES:
            keep = [l for l in LECTURES if l != L]
            a2 = {k: v for k, v in a.items() if k[0] != L}
            b2 = {k: v for k, v in b.items() if k[0] != L}
            W2 = boot_weights(k=len(keep))

            def bm(mp):
                li = {l: i for i, l in enumerate(keep)}
                Sx, Nx = np.zeros(len(keep)), np.zeros(len(keep))
                for (lec, _), v in mp.items():
                    Sx[li[lec]] += v
                    Nx[li[lec]] += 1
                with np.errstate(invalid="ignore", divide="ignore"):
                    return (W2 @ Sx) / (W2 @ Nx)
            lo2, hi2 = pct_ci(bm(a2) - bm(b2))
            rng.append(point(a2) - point(b2))
            same += verdict(lo2, hi2) == full
        lolo[cell] = {"full_verdict": full, "same_verdict_refits": f"{same}/{len(LECTURES)}", "delta_range": [r4(min(rng)), r4(max(rng))]}
res["common_slide_extremal"] = cs
res["leave_one_lecture_out_extremal"] = lolo

# ------------------------------------------------------------------ 2. prompt vs stochastic (full cohort, MM)
CP = cond_paths()
ps = {}
for m in MODELS:
    for t in TASKS:
        idx = {c: load_index(CP[(m, t)][c], "MM", t) for c in ("P0", "P1", "P2", "S1", "S2", "S3")}
        pj = [st(jmap(idx[a], idx[b], t)) for a, b in (("P0", "P1"), ("P0", "P2"), ("P1", "P2"))]
        sj = [st(jmap(idx[a], idx[b], t)) for a, b in (("S1", "S2"), ("S1", "S3"), ("S2", "S3"))]
        P, S = np.mean([x[0] for x in pj]), np.mean([x[0] for x in sj])
        db = np.mean([x[1] for x in pj], axis=0) - np.mean([x[1] for x in sj], axis=0)
        lo, hi = pct_ci(db)
        ps[f"{SHORT[m]}-{TL[t]}"] = {"mean_prompt_J": r4(P), "mean_stochastic_J_T0.7": r4(S), "D_prompt_minus_stochastic": r4(P - S),
                                     "ci": [r4(lo), r4(hi)],
                                     "verdict": "STOCHASTIC_MORE_DISRUPTIVE" if lo > 0 else ("PROMPT_MORE_DISRUPTIVE" if hi < 0 else "UNRESOLVED"),
                                     "prompt_pair_J": [r4(x[0]) for x in pj], "seed_pair_J": [r4(x[0]) for x in sj]}
res["prompt_vs_stochastic_full_cohort"] = ps

# ------------------------------------------------------------------ 3. concept budget 512 -> 1,024 (A1)
A1 = RR / "addons/A1_concept_budget_1024"
cb = {}
for m in MODELS:
    tot = {"length_limited_at_512": [0, 0], "valid_control": [0, 0, 0]}
    for s in ("MM", "TX", "IMG"):
        base = final_idx(m, "concepts", s)
        for f in sorted((A1 / f"results/{SHORT[m]}_{s}").glob("*.json")):
            r = json.loads(f.read_text())
            k = (r["lecture"], r["slide_id"])
            assert r["generation_config"]["max_new_tokens"] == 1024 and base[k]["generation_config"]["max_new_tokens"] == 512
            if is_valid(base[k]):
                tot["valid_control"][0] += 1
                tot["valid_control"][1] += is_valid(r)
                tot["valid_control"][2] += is_valid(r) and item_set("concepts", r["parsed_output"]) == item_set("concepts", base[k]["parsed_output"])
            else:
                tot["length_limited_at_512"][0] += 1
                tot["length_limited_at_512"][1] += is_valid(r)
    cb[m] = {"length_limited_at_512: n / valid_at_1024": tot["length_limited_at_512"],
             "valid_controls: n / valid / item_set_identical": tot["valid_control"]}
res["concept_budget_A1"] = cb

(OUT / "CORE_RECOUNT.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ("comparator_SMU_summary", "simultaneous_extremal", "common_slide_extremal",
                                      "leave_one_lecture_out_extremal", "prompt_vs_stochastic_full_cohort", "concept_budget_A1")}, indent=1, default=str))
