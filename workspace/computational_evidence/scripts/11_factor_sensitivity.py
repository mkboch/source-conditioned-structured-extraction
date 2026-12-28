"""Design inventory + identifiability check + matched factor-specific sensitivity analyses (CPU only, existing records).

Outputs (results/):
  DESIGN_INVENTORY.csv            every existing configuration: cohort, factor levels, budget, temperature, n, validity
  DESIGN_CROSSING.csv             which factor pairs are crossed on which cohort (identifiability of a global decomposition)
  CONFIGURATION_ENDPOINTS.csv     technical validity, valid-empty rate, extraction yield per configuration (with CIs)
  FACTOR_AGREEMENT_FULL.csv       matched one-factor structural disagreement (1 - J), full cohort, common slide sets
  FACTOR_AGREEMENT_FULL_PAIRWISE.csv  paired differences between factors on the same slides (lecture bootstrap CIs)
  FACTOR_AGREEMENT_100.csv        same, on the 100-slide subset where temperature 1.0 exists (incl. T1.0 seed factor)
  YIELD_DECOMPOSITION.csv         sum-of-squares shares of log(1+yield) in the fully crossed blocks only
  DOWNSTREAM_QUERY_BY_AXIS.csv    30-query answer-set Jaccard summarised by axis (from the verified recount)
Bootstrap: lectures (22), seed 20260821, B = 10,000. Nothing is written outside this package."""
import csv
import itertools
import json
import statistics
from collections import Counter, defaultdict

import numpy as np

import cclib as C

Wm = C.boot_weights()
CP = C.cond_paths()
S3E = C.S3 / "experiments"
FULL512 = {"InternVL3-14B": C.V2 / "results_full1062_internvl3_14b/full1062/records.jsonl",
           "Gemma-4-31B": C.V2 / "results_full1062_gemma4_31b/full1062/records.jsonl"}
H = set(C.H100)
LEC_IDX = {l: i for i, l in enumerate(C.LECTURES)}
log = {}


def ci(m):
    lo, hi = C.pct_ci(C.boot_mean(m, Wm))
    return C.r4(lo), C.r4(hi)


# ------------------------------------------------------------------ configuration registry
CONF = {}  # (model, task, label) -> dict(idx, cohort, factors)
for m in C.MODELS:
    for t in C.TASKS:
        for s in ("MM", "TX", "IMG"):
            CONF[(m, t, f"{s}|P0|greedy")] = dict(idx=C.final_idx(m, t, s), cohort="full1062", source=s, prompt="P0", decoding="greedy",
                                                  temperature=0.0, seed="-", budget="final")
        for p in ("P1", "P2"):
            CONF[(m, t, f"MM|{p}|greedy")] = dict(idx=C.load_index(CP[(m, t)][p], "MM", t), cohort="full1062", source="MM", prompt=p,
                                                  decoding="greedy", temperature=0.0, seed="-", budget="final")
        for i in (1, 2, 3):
            CONF[(m, t, f"MM|P0|T0.7|S{i}")] = dict(idx=C.load_index(CP[(m, t)][f"S{i}"], "MM", t), cohort="full1062", source="MM",
                                                    prompt="P0", decoding="sampled", temperature=0.7, seed=f"S{i}", budget="final")
        if "P0rep" in CP[(m, t)]:
            CONF[(m, t, "MM|P0|greedy|rerun")] = dict(idx=C.load_index(CP[(m, t)]["P0rep"], "MM", t), cohort="full1062", source="MM",
                                                      prompt="P0", decoding="greedy", temperature=0.0, seed="rerun", budget="final")
        if t == "triples":
            for s in ("MM", "TX", "IMG"):
                p = FULL512.get(m) or S3E / f"A_qwen512/{s}/records.jsonl"
                CONF[(m, t, f"{s}|P0|greedy|budget512")] = dict(idx=C.load_index(p, s, t), cohort="full1062", source=s, prompt="P0",
                                                                decoding="greedy", temperature=0.0, seed="-", budget="512")
        sh = C.SHORT[m]
        for i, sd in ((1, "s20260821"), (2, "s20260822")):
            CONF[(m, t, f"MM|P0|T1.0|S{i}")] = dict(idx=C.load_index(S3E / f"B_temperature/B_T1.0_{sh}_{t}_{sd}/records.jsonl", "MM", t),
                                                    cohort="subset100", source="MM", prompt="P0", decoding="sampled", temperature=1.0,
                                                    seed=f"S{i}", budget="final")

inv, endp = [], []
for (m, t, lab), c in CONF.items():
    idx = c["idx"]
    keys = [k for k in C.UNIVERSE if k in idx] if c["cohort"] == "full1062" else [k for k in C.H100 if k in idx]
    gc = Counter((idx[k]["generation_config"].get("max_new_tokens"), idx[k]["generation_config"].get("temperature")) for k in keys)
    inv.append({"model": m, "task": C.TL[t], "configuration": lab, "cohort": c["cohort"], "source": c["source"], "prompt": c["prompt"],
                "decoding": c["decoding"], "temperature": c["temperature"], "seed": c["seed"], "budget_label": c["budget"],
                "n_records": len(keys), "generation_config_(max_new_tokens,temperature)": dict(gc)})
    invalid = {k: float(not C.is_valid(idx[k])) for k in keys}
    val = [k for k in keys if C.is_valid(idx[k])]
    empty = {k: float(len(C.item_set(t, idx[k]["parsed_output"])) == 0) for k in val}
    yld = {k: float(len(C.item_set(t, idx[k]["parsed_output"]))) for k in val}
    endp.append({"model": m, "task": C.TL[t], "configuration": lab, "cohort": c["cohort"], "n_records": len(keys),
                 "n_invalid": int(sum(invalid.values())), "invalid_pct": C.r4(100 * C.point(invalid)),
                 "invalid_pct_ci": [None if x is None else round(100 * x, 2) for x in ci(invalid)],
                 "n_valid": len(val), "n_valid_empty": int(sum(empty.values())), "valid_empty_pct_of_valid": C.r4(100 * C.point(empty)),
                 "valid_empty_pct_ci": [None if x is None else round(100 * x, 2) for x in ci(empty)],
                 "mean_yield_valid": C.r4(C.point(yld)), "mean_yield_ci": list(ci(yld)),
                 "median_yield_valid": statistics.median(yld.values()) if yld else None})
C.write_csv(C.RES / "DESIGN_INVENTORY.csv", inv)
C.write_csv(C.RES / "CONFIGURATION_ENDPOINTS.csv", endp)

# ------------------------------------------------------------------ crossing / identifiability
cross = [
    ("source", "model", "full1062", "CROSSED", "3 sources x 3 models x 2 tasks at P0, greedy, final budget"),
    ("source", "prompt", "-", "NOT CROSSED", "P1/P2 exist only for MM input"),
    ("source", "seed", "-", "NOT CROSSED", "seeds exist only for MM input"),
    ("source", "budget", "full1062", "CROSSED (relations only)", "512 vs 1,024 for all 3 sources x 3 models, relations only"),
    ("source", "temperature", "-", "NOT CROSSED", "T1.0 only MM, 100 slides"),
    ("model", "prompt", "full1062", "CROSSED", "MM only"),
    ("model", "seed", "full1062", "CROSSED", "MM, P0, T0.7 only"),
    ("model", "budget", "full1062", "CROSSED (relations only)", "concept budget only as a targeted census"),
    ("model", "temperature", "subset100", "CROSSED (100 slides)", "MM, P0, seeds S1/S2 only"),
    ("prompt", "seed", "-", "NOT CROSSED", "sampled runs use P0 only; prompt runs are greedy only"),
    ("prompt", "budget", "-", "NOT CROSSED", "prompt variants only at the final budget"),
    ("prompt", "temperature", "-", "NOT CROSSED", "T1.0 only with P0"),
    ("seed", "temperature", "subset100", "CROSSED (2 seeds, 100 slides)", "T0.7 has 3 seeds on 1,062; T1.0 has 2 seeds on 100"),
    ("seed", "budget", "-", "NOT CROSSED", "seeds only at the final budget"),
    ("budget", "temperature", "-", "NOT CROSSED", "temperature runs only at the final budget"),
    ("task", "any", "full1062", "DIFFERENT ENDPOINT", "concept and relation item sets are different units; task is a stratifier, not a variance factor"),
    ("model scale (Qwen3.5-122B)", "any", "subset100", "OBSERVATIONAL", "different family/generation/serving stack; not a parameter-count manipulation"),
]
C.write_csv(C.RES / "DESIGN_CROSSING.csv", [dict(zip(("factor_a", "factor_b", "cohort", "status", "note"), r)) for r in cross])


# ------------------------------------------------------------------ matched one-factor structural agreement
_SC = {}


def sets(key):
    if key not in _SC:
        _SC[key] = C.set_index(CONF[key]["idx"], key[1])
    return _SC[key]


def J(a, b, uni=None):
    return C.jmap_sets(sets(a), sets(b), uni)


def factor_families(m, t, subset=False):
    F = {}
    F["source: remove image (MM vs TX)"] = [((m, t, "MM|P0|greedy"), (m, t, "TX|P0|greedy"))]
    F["source: remove transcript (MM vs IMG)"] = [((m, t, "MM|P0|greedy"), (m, t, "IMG|P0|greedy"))]
    F["source: unimodal swap (TX vs IMG)"] = [((m, t, "TX|P0|greedy"), (m, t, "IMG|P0|greedy"))]
    F["model (focal vs each other model, MM P0 greedy)"] = [((m, t, "MM|P0|greedy"), (o, t, "MM|P0|greedy")) for o in C.MODELS if o != m]
    F["prompt wording (P0/P1/P2, greedy)"] = [((m, t, f"MM|{a}|greedy"), (m, t, f"MM|{b}|greedy"))
                                             for a, b in itertools.combinations(("P0", "P1", "P2"), 2)]
    F["decoding: greedy vs sampled T0.7"] = [((m, t, "MM|P0|greedy"), (m, t, f"MM|P0|T0.7|S{i}")) for i in (1, 2, 3)]
    seeds = (1, 2) if subset else (1, 2, 3)
    F["seed at T0.7"] = [((m, t, f"MM|P0|T0.7|S{a}"), (m, t, f"MM|P0|T0.7|S{b}")) for a, b in itertools.combinations(seeds, 2)]
    if subset:
        F["seed at T1.0"] = [((m, t, "MM|P0|T1.0|S1"), (m, t, "MM|P0|T1.0|S2"))]
    if (m, t, "MM|P0|greedy|rerun") in CONF:
        F["deterministic rerun (noise floor)"] = [((m, t, "MM|P0|greedy"), (m, t, "MM|P0|greedy|rerun"))]
    if t == "triples":
        F["budget 512 vs 1,024 (both valid)"] = [((m, t, f"{s}|P0|greedy|budget512"), (m, t, f"{s}|P0|greedy")) for s in ("MM",)]
    return F


def run_block(universe, subset, tag):
    rows, prow = [], []
    for m in C.MODELS:
        for t in C.TASKS:
            F = factor_families(m, t, subset)
            maps = {f: [J(a, b, universe) for a, b in prs] for f, prs in F.items()}
            SEP = {f for f in maps if f.startswith("budget")}  # reported on own eligibility: matching on 512-validity drops the largest outputs
            common = set(universe)
            for f, ms in maps.items():
                if f in SEP:
                    continue
                for mp in ms:
                    common &= set(mp)
            common = sorted(common)
            dvals = {}
            for f, ms in maps.items():
                if f in SEP:
                    d = {k: 1 - v for k, v in ms[0].items()}
                    rows.append({"block": tag, "model": m, "task": C.TL[t], "factor": f, "n_pairs_averaged": len(ms),
                                 "N_common_slides": f"own eligibility {len(d)} (not matched)", "mean_disagreement_common": C.r4(C.point(d)),
                                 "ci95_low": ci(d)[0], "ci95_high": ci(d)[1], "N_each_pair_full_eligibility": str(len(d)),
                                 "mean_disagreement_full_eligibility": C.r4(C.point(d))})
                    continue
                d = {k: 1 - np.mean([mp[k] for mp in ms]) for k in common}
                dvals[f] = d
                full_d = [1 - C.point(mp) for mp in ms]
                rows.append({"block": tag, "model": m, "task": C.TL[t], "factor": f, "n_pairs_averaged": len(ms),
                             "N_common_slides": len(common), "mean_disagreement_common": C.r4(C.point(d)),
                             "ci95_low": ci(d)[0], "ci95_high": ci(d)[1],
                             "N_each_pair_full_eligibility": "/".join(str(len(mp)) for mp in ms),
                             "mean_disagreement_full_eligibility": C.r4(float(np.mean(full_d)))})
            for f1, f2 in itertools.combinations(dvals, 2):
                d = {k: dvals[f1][k] - dvals[f2][k] for k in common}
                lo, hi = ci(d)
                prow.append({"block": tag, "model": m, "task": C.TL[t], "factor_a": f1, "factor_b": f2, "N_common_slides": len(common),
                             "diff_disagreement_a_minus_b": C.r4(C.point(d)), "ci95_low": lo, "ci95_high": hi,
                             "direction": "a > b" if lo is not None and lo > 0 else ("a < b" if hi is not None and hi < 0 else "unresolved")})
    return rows, prow


full_rows, full_pairs = run_block(C.UNIVERSE, False, "full1062")
sub_rows, sub_pairs = run_block(C.H100, True, "subset100")
C.write_csv(C.RES / "FACTOR_AGREEMENT_FULL.csv", full_rows)
C.write_csv(C.RES / "FACTOR_AGREEMENT_FULL_PAIRWISE.csv", full_pairs)
C.write_csv(C.RES / "FACTOR_AGREEMENT_100.csv", sub_rows + sub_pairs)


# ------------------------------------------------------------------ yield decomposition (fully crossed blocks only)
def ss_terms(Y, lec, Wb):
    n, L, M = Y.shape
    yi = Y.mean((1, 2))
    dev = Y - yi[:, None, None]
    yis, yim = dev.mean(2), dev.mean(1)
    q_tot, q_src, q_mod = (dev ** 2).sum((1, 2)), M * (yis ** 2).sum(1), L * (yim ** 2).sum(1)
    w = Wb[:, lec]
    Wt = w.sum(1)
    ybar = (w @ yi) / Wt
    SS = {"slide": L * M * (w @ (yi ** 2) - Wt * ybar ** 2)}
    within = w @ q_tot
    ds = (w @ yis) / Wt[:, None]
    dm = (w @ yim) / Wt[:, None]
    SS["factor"] = M * Wt * (ds ** 2).sum(1)
    SS["model"] = L * Wt * (dm ** 2).sum(1)
    e = (w @ dev.reshape(n, L * M)) / Wt[:, None]
    SS["factor x model"] = Wt * (e ** 2).sum(1) - SS["factor"] - SS["model"]
    SS["slide x factor"] = w @ q_src - SS["factor"]
    SS["slide x model"] = w @ q_mod - SS["model"]
    SS["residual (slide x factor x model)"] = within - SS["factor"] - SS["model"] - SS["factor x model"] - SS["slide x factor"] - SS["slide x model"]
    tot = SS["slide"] + within
    return {k: v / tot for k, v in SS.items()}


ydec = []
BLOCKS = {"source (MM/TX/IMG)": ["MM|P0|greedy", "TX|P0|greedy", "IMG|P0|greedy"],
          "prompt (P0/P1/P2, MM)": ["MM|P0|greedy", "MM|P1|greedy", "MM|P2|greedy"],
          "seed (S1/S2/S3, MM, T0.7)": ["MM|P0|T0.7|S1", "MM|P0|T0.7|S2", "MM|P0|T0.7|S3"]}
for t in C.TASKS:
    for bname, labs in BLOCKS.items():
        keys = [k for k in C.UNIVERSE if all(C.is_valid(CONF[(m, t, l)]["idx"].get(k)) for m in C.MODELS for l in labs)]
        Y = np.array([[[np.log1p(len(C.item_set(t, CONF[(m, t, l)]["idx"][k]["parsed_output"]))) for m in C.MODELS] for l in labs] for k in keys])
        lec = np.array([LEC_IDX[k[0]] for k in keys])
        pt = ss_terms(Y, lec, np.ones((1, len(C.LECTURES))))
        # independent check of the residual against the direct 3-way decomposition (unweighted)
        g = Y.mean()
        r = (Y - Y.mean(2, keepdims=True) - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + Y.mean((1, 2), keepdims=True)
             + Y.mean((0, 2), keepdims=True) + Y.mean((0, 1), keepdims=True) - g)
        assert abs(pt["residual (slide x factor x model)"][0] - (r ** 2).sum() / ((Y - g) ** 2).sum()) < 1e-9
        bt = ss_terms(Y, lec, Wm)
        for term in pt:
            lo, hi = C.pct_ci(bt[term])
            ydec.append({"task": C.TL[t], "block": bname, "endpoint": "log(1 + unique items), valid outputs", "N_slides_all_cells_valid": len(keys),
                         "term": term.replace("factor", bname.split(" ")[0]), "share_of_total_SS": C.r4(pt[term][0]),
                         "ci95_low": C.r4(lo), "ci95_high": C.r4(hi)})
C.write_csv(C.RES / "YIELD_DECOMPOSITION.csv", ydec)

# ------------------------------------------------------------------ downstream answer-set agreement by axis (verified file)
gq = list(csv.DictReader(open(C.AV / "analysis_recovery_2026_11/outputs/graph_query_consistency.csv")))
agg = defaultdict(list)
for r in gq:
    agg[(r["axis"], r["task"], r["query_type"])].append((float(r["mean_answer_jaccard"]), r["model"], r["comparison"], r["n_queries_scored"], r["queries_identical"]))
dq = [{"axis": a, "task": t, "query_type": q, "n_rows": len(v), "min_answer_jaccard": min(x[0] for x in v),
       "max_answer_jaccard": max(x[0] for x in v), "mean_answer_jaccard": C.r4(np.mean([x[0] for x in v])),
       "rows": "; ".join(f"{x[1].split('-')[0]}:{x[2]}={x[0]} ({x[4]}/{x[3]} identical)" for x in v)}
      for (a, t, q), v in sorted(agg.items())]
C.write_csv(C.RES / "DOWNSTREAM_QUERY_BY_AXIS.csv", dq)

log["n_configurations"] = len(CONF)
log["subset100_lectures_represented"] = len({k[0] for k in C.H100})
(C.LOGS / "11_factor_sensitivity_log.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log))
