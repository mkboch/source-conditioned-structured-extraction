"""Independent recount of the Stage-3 / analysis-recovery experimental claims from RAW generation records.

Uses only the frozen validity / item-set / Jaccard rules (experiment_v3_main/code/v3_metrics.py via rlib) and the
frozen lecture-cluster bootstrap (seed 20260821, B = 10,000). No generation is run. Reads the original trees
read-only; writes only ../derived/EXPERIMENT_RECOUNT.json and prints a comparison against the filed summaries."""
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, "@@MILU_ROOT@@/analysis_recovery_2026_11/scripts")
from rlib import (AV, UNIVERSE, LECTURES, boot_weights, boot_mean, pct_ci, point, load_index, final_idx, cond_paths,  # noqa: E402
                  is_valid, item_set, jmap, read_jsonl, V2)

OUT = Path(__file__).resolve().parents[1] / "derived"
S3 = AV / "stage3_expansion_2026_11"
RR = AV / "analysis_recovery_2026_11"
Wm = boot_weights()
res = {}
r2 = lambda x: None if x is None else round(x, 4)
H = [(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(S3 / "manifests/HUMAN100_FROZEN_MANIFEST.csv"))]


def ci_of(m):
    lo, hi = pct_ci(boot_mean(m, Wm))
    return [r2(lo), r2(hi)]


# ------------------------------------------------------------------ 1. direct full-cohort 512 vs 1,024 relations
FULL512 = {"InternVL3-14B": V2 / "results_full1062_internvl3_14b/full1062/records.jsonl",
           "Gemma-4-31B": V2 / "results_full1062_gemma4_31b/full1062/records.jsonl"}
A = {}
tot_valid_both = tot_equal = 0
for m in ("InternVL3-14B", "Gemma-4-31B", "Qwen3-VL-32B-Instruct"):
    for s in ("MM", "TX", "IMG"):
        p512 = FULL512.get(m) or S3 / f"experiments/A_qwen512/{s}/records.jsonl"
        a, b = load_index(p512, s, "triples"), final_idx(m, "triples", s)
        keys = [k for k in UNIVERSE if k in a and k in b]
        budgets = Counter(a[k]["generation_config"]["max_new_tokens"] for k in keys)
        budgets_b = Counter(b[k]["generation_config"]["max_new_tokens"] for k in keys)
        inv512 = {k: 0.0 if is_valid(a[k]) else 1.0 for k in keys}
        inv1024 = {k: 0.0 if is_valid(b[k]) else 1.0 for k in keys}
        both = [k for k in keys if is_valid(a[k]) and is_valid(b[k])]
        eq = sum(item_set("triples", a[k]["parsed_output"]) == item_set("triples", b[k]["parsed_output"]) for k in both)
        tot_valid_both += len(both)
        tot_equal += eq
        rec = [k for k in keys if not is_valid(a[k]) and is_valid(b[k])]
        typ = [len(item_set("triples", b[k]["parsed_output"])) for k in both]
        yrec = [len(item_set("triples", b[k]["parsed_output"])) for k in rec]
        A[f"{m}|{s}"] = {"n": len(keys), "budget_512_file": dict(budgets), "budget_1024_file": dict(budgets_b),
                         "invalid_512_pct": r2(100 * sum(inv512.values()) / len(keys)), "invalid_512_ci_pct": [100 * x for x in ci_of(inv512)],
                         "invalid_1024_pct": r2(100 * sum(inv1024.values()) / len(keys)), "invalid_1024_ci_pct": [100 * x for x in ci_of(inv1024)],
                         "valid_both": len(both), "set_equal_both": eq, "recovered_at_1024": len(rec),
                         "median_recovered": statistics.median(yrec) if yrec else None, "median_typical": statistics.median(typ) if typ else None,
                         "raw512_prefix_of_raw1024": sum((b[k]["raw_output"] or "").startswith(a[k]["raw_output"] or "") for k in keys),
                         "path_512": str(p512)}
res["A_full_cohort_512_vs_1024"] = A
res["A_total_valid_both_all_models"] = {"valid_both": tot_valid_both, "set_equal": tot_equal}

# ------------------------------------------------------------------ 2. relation ladder 1,536 / 2,048
C = defaultdict(lambda: Counter())
SH = {"I": "InternVL3-14B", "G": "Gemma-4-31B", "Q": "Qwen3-VL-32B-Instruct"}
for d in sorted(x for x in (S3 / "experiments/C_ladder").iterdir() if x.is_dir() and x.name.startswith("C_ladder_")):
    _, _, sh, s, bud = d.name.split("_")
    recs = load_index(d / "records.jsonl", s, "triples")
    base = final_idx(SH[sh], "triples", s)
    for k, r in recs.items():
        grp = "length_limited_at_1024" if not is_valid(base[k]) else "valid_control_1024"
        C[(SH[sh], grp, bud)]["n"] += 1
        C[(SH[sh], grp, bud)]["valid"] += is_valid(r)
        C[(SH[sh], grp, bud)][f"budget_{r['generation_config']['max_new_tokens']}"] += 1
        if bud == "2048" and grp == "valid_control_1024":
            C[(SH[sh], grp, bud)]["set_identical_to_1024"] += item_set("triples", r["parsed_output"]) == item_set("triples", base[k]["parsed_output"])
res["C_ladder"] = {"|".join(k): dict(v) for k, v in sorted(C.items())}
n1024_limited = sum(1 for m in SH.values() for s in ("MM", "TX", "IMG") for k, r in final_idx(m, "triples", s).items() if k in UNIVERSE and not is_valid(r)
                    and len((r.get("raw_output") or "")) > 0)
res["C_total_invalid_relation_records_at_1024_all_models"] = n1024_limited

# ------------------------------------------------------------------ 3. second temperature (T = 1.0)
CP = cond_paths()
Bt = {}
for sh, m in SH.items():
    for t in ("concepts", "triples"):
        p1 = S3 / f"experiments/B_temperature/B_T1.0_{sh}_{t}_s20260821/records.jsonl"
        p2 = S3 / f"experiments/B_temperature/B_T1.0_{sh}_{t}_s20260822/records.jsonl"
        T1 = {1: load_index(p1, "MM", t), 2: load_index(p2, "MM", t)}
        T7 = {i: load_index(CP[(m, t)][f"S{i}"], "MM", t) for i in (1, 2)}
        j1 = jmap(T1[1], T1[2], t, H)
        j7 = jmap(T7[1], T7[2], t, H)
        common = sorted(set(j1) & set(j7))
        d = {k: j1[k] - j7[k] for k in common}
        bud1 = Counter(r["generation_config"]["max_new_tokens"] for r in T1[1].values())
        bud7 = Counter(T7[1][k]["generation_config"]["max_new_tokens"] for k in H if k in T7[1])
        temp7 = Counter(str(T7[1][k]["generation_config"].get("temperature")) for k in H if k in T7[1])
        Bt[f"{m}|{t}"] = {"J_within_T1.0": r2(point(j1)), "n_T1.0": len(j1), "J_within_T0.7_S1S2": r2(point(j7)), "n_T0.7": len(j7),
                         "paired_diff_T1.0_minus_T0.7": r2(point(d)), "paired_ci": ci_of(d), "n_paired": len(d),
                         "valid_T1.0": [sum(is_valid(T1[i].get(k)) for k in H) for i in (1, 2)],
                         "budget_T1.0": dict(bud1), "budget_T0.7_on_100": dict(bud7), "temperature_T0.7_records": dict(temp7)}
res["B_temperature"] = Bt

# ------------------------------------------------------------------ 4. Qwen3.5-122B-A10B (sequential primary pass)
E = read_jsonl(S3 / "experiments/E_larger_model/records.jsonl")
byc = defaultdict(dict)
for r in E:
    byc[(r["condition_name"], r["mode"], r["task"])][(r["lecture"], r["slide_id"])] = r
seq = {k: v for k, v in byc.items() if "seq" in k[0]}
Ev = {f"{c}|{mo}|{t}": {"n": len(v), "valid": sum(is_valid(r) for r in v.values()),
                        "budget": dict(Counter(r["generation_config"].get("max_new_tokens") or r["generation_config"].get("max_tokens") for r in v.values())),
                        "model_id": sorted({r.get("model_id") for r in v.values()})}
      for (c, mo, t), v in sorted(seq.items())}
val = [is_valid(r) for v in seq.values() for r in v.values()]
res["E_sequential_validity"] = {"cells": Ev, "pooled_valid": sum(val), "pooled_n": len(val)}
src = lambda s, t: byc[("P0seq1" if s == "MM" else "P0_seq", s, t)]
EJ = {}
for t in ("concepts", "triples"):
    for a, b in (("MM", "TX"), ("MM", "IMG"), ("TX", "IMG")):
        j = jmap(src(a, t), src(b, t), t, H)
        EJ[f"{t}|{a}-{b}"] = {"J": r2(point(j)), "n": len(j), "ci": ci_of(j)}
    rep = [k for k in H if k in byc[("P0seq1", "MM", t)] and k in byc[("P0seq2", "MM", t)]]
    EJ[f"{t}|rerun_identical_raw"] = f"{sum(byc[('P0seq1','MM',t)][k]['raw_output'] == byc[('P0seq2','MM',t)][k]['raw_output'] for k in rep)}/{len(rep)}"
    s1, s2 = byc[("S1_T0.7_seq", "MM", t)], byc[("S2_T0.7_seq", "MM", t)]
    j = jmap(s1, s2, t, H)
    EJ[f"{t}|seed_S1-S2_T0.7"] = {"J": r2(point(j)), "n": len(j)}
    img = byc[("P0_seq", "IMG", t)]
    EJ[f"{t}|IMG_empty_rate_among_valid"] = r2(sum(1 for r in img.values() if is_valid(r) and not item_set(t, r["parsed_output"])) /
                                               max(1, sum(is_valid(r) for r in img.values())))
qimg = final_idx("Qwen3-VL-32B-Instruct", "triples", "IMG")
EJ["Qwen3-VL-32B_IMG_relation_empty_rate_on_HUMAN100_valid"] = r2(sum(1 for k in H if is_valid(qimg.get(k)) and not item_set("triples", qimg[k]["parsed_output"])) /
                                                                  sum(1 for k in H if is_valid(qimg.get(k))))
res["E_agreement"] = EJ

# ------------------------------------------------------------------ 5. 30-query answer-set Jaccard diagnostic
qs = json.loads((RR / "addons/A2_graph_query_consistency/QUERY_SET_FROZEN.json").read_text())
per = list(csv.DictReader(open(RR / "outputs/graph_query_per_query.csv")))
filed = list(csv.DictReader(open(RR / "outputs/graph_query_consistency.csv")))
grp = defaultdict(list)
for r in per:
    if r["status"] == "excluded":
        continue
    L, R_, S_ = int(r["n_answers_left"]), int(r["n_answers_right"]), int(r["n_shared"])
    u = L + R_ - S_
    grp[(r["model"], r["task"], r["axis"], r["comparison"], r["query_type"])].append(1.0 if u == 0 else S_ / u)
chk = []
for f in filed:
    k = (f["model"], f["task"], f["axis"], f["comparison"], f["query_type"])
    v = grp.get(k, [])
    mine = statistics.mean(v) if v else None
    chk.append({"key": "|".join(k), "filed": float(f["mean_answer_jaccard"]), "recomputed": r2(mine), "n": len(v),
                "match": mine is not None and abs(mine - float(f["mean_answer_jaccard"])) < 6e-5})
res["G_30query"] = {"n_frozen_queries": len(qs["queries"]), "rows": len(filed), "rows_matching_recount": sum(c["match"] for c in chk),
                    "mismatches": [c for c in chk if not c["match"]],
                    "MM-IMG_and_seed_rows": [c for c in chk if "MM-IMG" in c["key"] or "|S1-S2|" in c["key"]]}

(OUT / "EXPERIMENT_RECOUNT.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
