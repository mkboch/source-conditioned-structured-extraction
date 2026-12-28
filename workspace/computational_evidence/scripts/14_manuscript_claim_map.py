"""Check every numeric claim of the earlier manuscript version against raw records or the frozen original analysis.
[Repository version: the manuscript claim table is not written; REPOSITORY_BUILD_LOG.json.]

Checks (logs/14_claim_checks.json):
  T2  paired source-vs-model (extremal rule): manuscript/original analysis vs independent recount
  T5  yield table vs CONFIGURATION_ENDPOINTS.csv
  T6  directed containment recomputed from raw records (frozen rule) vs manuscript
  T7  prompt / stochastic pairwise J vs CORE_RECOUNT.json
  T9  relation-budget rows vs EXPERIMENT_RECOUNT.json
  RERUN  Qwen P0 vs P0-repeat raw-output byte identity (1,062 x 2 tasks)
  ORDER  MM-TX > MM-IMG > TX-IMG under N0-N3 normalizations
  GATE   per-cell validity < 90% at the 512-token relation ceiling (would change eligibility under the paper's gate)
Reads only; no record is modified."""
import csv
import json

import numpy as np

import cclib as C
from rlib import contain_map  # frozen containment rule (both valid, left non-empty)

Wm = C.boot_weights()
P = C.AV / "publication_evidence/results"
core = json.load(open(P / "CORE_RECOUNT.json"))
exp = json.load(open(P / "EXPERIMENT_RECOUNT.json"))
orig = json.load(open(C.AV / "experiment_v3_main/analysis/final_strengthening_20260910/FINAL_STRENGTHENING_RESULTS.json"))
endp = {(r["model"], r["task"], r["configuration"]): r for r in csv.DictReader(open(C.RES / "CONFIGURATION_ENDPOINTS.csv"))}
norm = list(csv.DictReader(open(C.RES / "NORMALIZATION_ROBUSTNESS.csv")))
chk = {}

# ---- T2
t2 = []
for r in orig["paired_source_vs_model"]:
    cell = C.cell_name(r["model"], "concepts" if r["task"] == "concepts" else "triples")
    g = core["comparator_grid"][f"MM-IMG|extremal_sensitivity|{cell}"]
    t2.append({"cell": cell, "manuscript_delta": round(r["delta_source_minus_model"], 4), "recount_delta": g["delta"],
               "manuscript_ci": [round(r["ci_low"], 4), round(r["ci_high"], 4)], "recount_ci": g["ci"],
               "max_abs_ci_endpoint_diff": round(max(abs(r["ci_low"] - g["ci"][0]), abs(r["ci_high"] - g["ci"][1])), 4),
               "verdict_same": r["verdict"].split("_")[0] == g["verdict"]})
chk["T2_paired_extremal_rule"] = t2

# ---- T5 (manuscript Table 5 transcribed)
T5 = {("I", "C"): [(1061, 8.302, 8, .75), (1058, 8.332, 8, 3.69), (1061, 5.624, 5, 3.77)],
      ("I", "R"): [(1061, 8.572, 8, .57), (1061, 9.662, 9, 2.64), (1057, 5.037, 4, 18.54)],
      ("G", "C"): [(1053, 8.370, 8, 1.14), (1050, 8.321, 8, 2.29), (1047, 5.741, 5, 2.48)],
      ("G", "R"): [(1057, 7.941, 7, .38), (1062, 8.597, 8, 1.60), (1051, 5.524, 4, 4.19)],
      ("Q", "C"): [(1037, 11.522, 11, 1.93), (1044, 9.920, 10, 6.80), (1050, 8.732, 8, 11.71)],
      ("Q", "R"): [(1051, 11.383, 11, .86), (1055, 12.358, 12, 5.31), (1060, 3.953, 0, 54.72)]}
inv = {v: k for k, v in C.SHORT.items()}
bad5 = []
for (m, t), vals in T5.items():
    for s, (n, mean, med, zr) in zip(("MM", "TX", "IMG"), vals):
        e = endp[(inv[m], "concepts" if t == "C" else "relations", f"{s}|P0|greedy")]
        ok = int(e["n_valid"]) == n and abs(float(e["mean_yield_valid"]) - mean) < 6e-4 and float(e["median_yield_valid"]) == med \
            and abs(float(e["valid_empty_pct_of_valid"]) - zr) < 6e-3
        if not ok:
            bad5.append((m, t, s, n, mean, med, zr, e["n_valid"], e["mean_yield_valid"], e["median_yield_valid"], e["valid_empty_pct_of_valid"]))
chk["T5_yield_mismatches"] = bad5

# ---- T6 containment (manuscript values transcribed: left->right, right->left)
T6 = {("I", "concepts"): {"MM-TX": (.4757, .4752), "MM-IMG": (.3103, .4691), "TX-IMG": (.1388, .2258)},
      ("I", "triples"): {"MM-TX": (.2051, .1924), "MM-IMG": (.1005, .1515), "TX-IMG": (.0024, .0057)},
      ("G", "concepts"): {"MM-TX": (.6082, .5882), "MM-IMG": (.3869, .5737), "TX-IMG": (.1670, .2654)},
      ("G", "triples"): {"MM-TX": (.2669, .2444), "MM-IMG": (.1815, .2382), "TX-IMG": (.0034, .0063)},
      ("Q", "concepts"): {"MM-TX": (.3808, .4457), "MM-IMG": (.2733, .3888), "TX-IMG": (.1206, .1485)},
      ("Q", "triples"): {"MM-TX": (.2138, .2073), "MM-IMG": (.0188, .0602), "TX-IMG": (.0008, .0034)}}
t6, bad6 = [], 0
for (m, t), d in T6.items():
    for sp, (lr, rl) in d.items():
        a, b = sp.split("-")
        A, B = C.final_idx(inv[m], t, a), C.final_idx(inv[m], t, b)
        x, y = contain_map(A, B, t), contain_map(B, A, t)
        px, py = C.r4(C.point(x)), C.r4(C.point(y))
        cx, cy = C.pct_ci(C.boot_mean(x, Wm)), C.pct_ci(C.boot_mean(y, Wm))
        ok = abs(px - lr) < 6e-5 and abs(py - rl) < 6e-5
        bad6 += not ok
        t6.append({"cell": f"{m}-{t}", "pair": sp, "manuscript": [lr, rl], "recount": [px, py], "n": [len(x), len(y)],
                   "ci_recount": [[C.r4(v) for v in cx], [C.r4(v) for v in cy]], "match": ok})
chk["T6_containment"] = {"rows": t6, "mismatches": bad6}

# ---- T7
T7 = {("I", "C"): ([.5887, .5593, .5240], [.4234, .4218, .4168]), ("I", "R"): ([.3194, .3319, .3410], [.1346, .1327, .1337]),
      ("G", "C"): ([.7493, .7637, .6808], [.7759, .7781, .7814]), ("G", "R"): ([.2973, .3374, .3862], [.4292, .4240, .4151]),
      ("Q", "C"): ([.5301, .4879, .4135], [.5456, .5350, .5437]), ("Q", "R"): ([.2228, .2790, .3293], [.2746, .2776, .2728])}
bad7 = []
for (m, t), (pj, sj) in T7.items():
    r = core["prompt_vs_stochastic_full_cohort"][f"{m}-{'concepts' if t == 'C' else 'relations'}"]
    if any(abs(a - b) > 6e-5 for a, b in zip(pj + sj, r["prompt_pair_J"] + r["seed_pair_J"])):
        bad7.append((m, t, pj, sj, r["prompt_pair_J"], r["seed_pair_J"]))
chk["T7_mismatches"] = bad7

# ---- T9 (I/G rows; Qwen Pilot-100 rows superseded)
t9 = {}
for k, v in exp["A_full_cohort_512_vs_1024"].items():
    t9[k] = {"invalid_512_pct": v["invalid_512_pct"], "invalid_1024_pct": v["invalid_1024_pct"], "valid_both": v["valid_both"],
             "set_equal_both": v["set_equal_both"], "median_recovered": v["median_recovered"], "median_typical": v["median_typical"],
             "ratio": None if not v["median_typical"] else round(v["median_recovered"] / v["median_typical"], 1)}
chk["T9_budget"] = t9
chk["T9_incumbent_valid_both_total"] = sum(v["valid_both"] for k, v in t9.items() if not k.startswith("Qwen"))

# ---- deterministic rerun (Qwen, raw bytes)
rr = {}
for t in C.TASKS:
    a = C.final_idx("Qwen3-VL-32B-Instruct", t, "MM")
    b = C.load_index(C.cond_paths()[("Qwen3-VL-32B-Instruct", t)]["P0rep"], "MM", t)
    ks = [k for k in C.UNIVERSE if k in a and k in b]
    rr[t] = f"{sum(a[k].get('raw_output') == b[k].get('raw_output') for k in ks)}/{len(ks)} raw-identical (universe {len(C.UNIVERSE)})"
chk["RERUN_qwen_raw_identity"] = rr

# ---- ordering under normalization
order = {}
for nm in sorted({r["normalization"] for r in norm}):
    ok = 0
    cells = sorted({r["cell"] for r in norm if r["normalization"] == nm})
    for c in cells:
        J = {r["source_contrast"]: float(r["J_source"]) for r in norm if r["normalization"] == nm and r["cell"] == c and r["comparator"] == "all_pairs_mean"}
        ok += J["MM-TX"] > J["MM-IMG"] > J["TX-IMG"]
    order[nm] = f"{ok}/{len(cells)}"
chk["ORDER_MMTX_gt_MMIMG_gt_TXIMG"] = order

# ---- eligibility consequence at 512 (paper's gate: every mode-task cell >= 90% valid)
chk["GATE_cells_below_90pct_valid_at_512"] = [f"{k[0]}|{k[2]}: {100 - float(v['invalid_pct']):.2f}% valid"
                                              for k, v in endp.items() if k[2].endswith("budget512") and float(v["invalid_pct"]) > 10]
q12 = [100 - float(v["invalid_pct"]) for k, v in endp.items() if k[0].startswith("Qwen") and k[2] in
       ("MM|P1|greedy", "MM|P2|greedy", "MM|P0|T0.7|S1", "MM|P0|T0.7|S2", "MM|P0|T0.7|S3", "MM|P0|greedy|rerun")]
chk["QWEN_EXTENSION_12_validity_range_pct"] = [round(min(q12), 2), round(max(q12), 2), len(q12)]
chk["LECTURES_in_manifest"] = C.LECTURES
(C.LOGS / "14_claim_checks.json").write_text(json.dumps(chk, indent=1, default=str))

# ====================================================================== claim map
V, VR, CD, SUP, UN, NR, FR = ("VERIFIED", "VERIFIED_NEEDS_REWORDING", "COMPARATOR_DEPENDENT", "SUPERSEDED",
                              "UNSUPPORTED_UNVERIFIED_ANNOTATION_PROVENANCE", "NOT_REAUDITED_IN_THIS_PACKAGE", "FRAMING")
R = "results/"
t2max = max(x["max_abs_ci_endpoint_diff"] for x in t2)
# [repository version] A manuscript claim table that was written here is not part of this repository
# (REPOSITORY_BUILD_LOG.json). The numeric checks above, which write
# logs/14_claim_checks.json, are unchanged.
print(json.dumps({k: chk[k] for k in ("T5_yield_mismatches", "T7_mismatches", "RERUN_qwen_raw_identity", "ORDER_MMTX_gt_MMIMG_gt_TXIMG",
                                      "GATE_cells_below_90pct_valid_at_512", "QWEN_EXTENSION_12_validity_range_pct", "T9_incumbent_valid_both_total")}, indent=1))
print("T6 mismatches", bad6, "| T2 max CI diff", t2max, "| verdicts same", all(x["verdict_same"] for x in t2))
