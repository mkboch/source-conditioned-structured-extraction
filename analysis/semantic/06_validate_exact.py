#!/usr/bin/env python3
"""Validation check (a), the stop rule (ANALYSIS_PLAN.md section 6a).

Compares the exact-match runs (exact string equality through the Hungarian code path) with the published 1,117
results:
  runs/exact_N0   scripts 13 and 11 with the published N0 item sets: every output file byte for byte
  runs/exact_E1   script 13 with E1 sets: concept rows vs the E1_term_only_concepts_N0 rows of NORMALIZATION_ROBUSTNESS
  runs/exact_N0c  script 13 with N0c sets: all rows vs the N0c_componentwise_check rows of NORMALIZATION_ROBUSTNESS
Writes check_a.json; exits 1 (stop) if anything differs."""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "results/cohort_1117"
CE = PUB / "computational_evidence"
res = {"byte_identical": {}, "normalization_rows": {}}
for f in ("results/PRIMARY_COMPARATOR_RESULTS.csv", "logs/13_primary_comparator_log.json", "results/FACTOR_AGREEMENT_FULL.csv",
          "results/FACTOR_AGREEMENT_FULL_PAIRWISE.csv", "results/FACTOR_AGREEMENT_100.csv", "results/CONFIGURATION_ENDPOINTS.csv",
          "results/DESIGN_INVENTORY.csv", "results/DESIGN_CROSSING.csv", "results/YIELD_DECOMPOSITION.csv",
          "results/DOWNSTREAM_QUERY_BY_AXIS.csv", "logs/11_factor_sensitivity_log.json"):
    res["byte_identical"][f] = (HERE / "runs/exact_N0" / f).read_bytes() == (CE / f).read_bytes()
for s in ("13_primary_comparator", "11_factor_sensitivity"):
    res["byte_identical"][f"_bootstrap_frames/{s}.json"] = \
        (HERE / f"runs/exact_N0/bootstrap_frames_{s}.json").read_bytes() == (PUB / f"_bootstrap_frames/{s}.json").read_bytes()
r = [x for x in csv.DictReader(open(HERE / "runs/exact_N0/results/PRIMARY_COMPARATOR_RESULTS.csv")) if x["comparator"] == "all_pairs_mean"]
res["model_pair_means"] = {"concepts": sorted({x["J_model"] for x in r if "concepts" in x["cell"]}),
                           "relations": sorted({x["J_model"] for x in r if "relations" in x["cell"]})}
res["model_pair_means_ok"] = res["model_pair_means"] == {"concepts": ["0.2769"], "relations": ["0.079"]}

NR = list(csv.DictReader(open(CE / "results/NORMALIZATION_ROBUSTNESS.csv")))
COLS = ("J_source", "J_model", "delta_source_minus_model", "ci95_low", "ci95_high", "verdict", "N_source_pair", "N_model_pairs")
for run, norm, only in (("exact_E1", "E1_term_only_concepts_N0", "concepts"), ("exact_N0c", "N0c_componentwise_check", None)):
    pub = {(x["source_contrast"], x["comparator"], x["cell"]): x for x in NR if x["normalization"] == norm}
    mine = {(x["source_contrast"], x["comparator"], x["cell"]): x
            for x in csv.DictReader(open(HERE / f"runs/{run}/results/PRIMARY_COMPARATOR_RESULTS.csv"))}
    keys = [k for k in pub if only is None or only in k[2]]
    bad = [k for k in keys if any(str(pub[k][c]) != str(mine[k][c]) for c in COLS)]
    res["normalization_rows"][norm] = {"rows_compared": len(keys), "columns": COLS, "mismatches": [list(k) for k in bad]}
ok = all(res["byte_identical"].values()) and res["model_pair_means_ok"] and \
    all(not v["mismatches"] and v["rows_compared"] for v in res["normalization_rows"].values())
res["PASS"] = ok
(HERE / "check_a.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
sys.exit(0 if ok else 1)
