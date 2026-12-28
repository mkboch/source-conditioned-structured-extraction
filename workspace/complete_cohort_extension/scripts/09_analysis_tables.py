"""Supplementary analysis tables derived ONLY from the analysis outputs (no recomputation), for each cohort present.

    python3 09_analysis_tables.py

Q6  graph-query comparisons broken down by query type (CR/RR/RN) and perturbation axis
Q7  relation agreement (source pairs and model comparator) under every normalization variant
plus the frozen query inventory (30 queries, matching/selection rules, per-query change totals).
Outputs: UPDATED_COMPUTATIONAL_RESULTS/analysis_tables/*.csv
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
OUT = PKG / "UPDATED_COMPUTATIONAL_RESULTS/analysis_tables"
OUT.mkdir(parents=True, exist_ok=True)
QJ = Path(__file__).resolve().parents[2] / "analysis_recovery_2026_11/addons/A2_graph_query_consistency/QUERY_SET_FROZEN.json"


def rd(p):
    return list(csv.DictReader(open(p)))


def wr(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print(name, len(rows))


q6_all, q7_all, inv = [], [], {}
for cohort in ("1062", "1117"):
    W = PKG / "UPDATED_COMPUTATIONAL_RESULTS/_work" / cohort
    gq = W / "analysis_recovery_2026_11/outputs/graph_query_change_counts.csv"
    if not gq.exists():
        print("skip cohort", cohort); continue
    cc = rd(gq)
    cons = {(r["model"], r["task"], r["axis"], r["comparison"], r["query_type"]): r
            for r in rd(W / "analysis_recovery_2026_11/outputs/graph_query_consistency.csv")}
    agg = defaultdict(lambda: {"n_comparisons": 0, "queries_changed": 0, "queries_scored": 0, "jac": []})
    for r in cc:
        for key in ((r["axis"], r["query_type"]), (r["axis"], "ALL"), ("ALL", r["query_type"]), ("ALL", "ALL")):
            a = agg[key]
            a["n_comparisons"] += 1
            a["queries_changed"] += int(r["queries_changed"])
            a["queries_scored"] += int(r["queries_changed"]) + int(r["queries_identical"])
            c = cons[(r["model"], r["task"], r["axis"], r["comparison"], r["query_type"])]
            a["jac"].append(float(c["mean_answer_jaccard"]))
    for (ax, qt), a in sorted(agg.items()):
        q6_all.append({"cohort": cohort, "axis": ax, "query_type": qt, "n_comparisons": a["n_comparisons"],
                       "queries_changed": a["queries_changed"], "queries_scored": a["queries_scored"],
                       "share_changed": round(a["queries_changed"] / a["queries_scored"], 4) if a["queries_scored"] else "",
                       "mean_of_mean_answer_jaccard": round(sum(a["jac"]) / len(a["jac"]), 4)})
    for r in rd(W / "computational_evidence/results/NORMALIZATION_ROBUSTNESS.csv"):
        if r["comparator"] == "all_pairs_mean" and r["cell"].endswith("relations"):
            q7_all.append({"cohort": cohort, "normalization": r["normalization"], "status": r["status"], "cell": r["cell"],
                           "source_contrast": r["source_contrast"], "J_source": r["J_source"], "J_model_all_pairs": r["J_model"],
                           "delta": r["delta_source_minus_model"], "ci95": f"[{r['ci95_low']}, {r['ci95_high']}]",
                           "verdict": r["verdict"], "verdict_changed_vs_N0": r["verdict_changed_vs_N0"], "N_source_pair": r["N_source_pair"]})
    for r in rd(W / "analysis_recovery_2026_11/outputs/graph_query_by_query_totals.csv"):
        inv.setdefault(r["query"], {})[f"{r['query_type']}_changed_over_scored_{cohort}"] = f"{r['comparisons_changed']}/{r['comparisons_scored']}"

wr("Q6_GRAPH_QUERY_BREAKDOWN.csv", q6_all)
wr("Q7_RELATION_AGREEMENT_UNDER_NORMALIZATION.csv", q7_all)
# Q7 compact: per cohort x cell x contrast, range over the five non-exploratory + exploratory variants
rng = defaultdict(list)
for r in q7_all:
    if r["normalization"].startswith(("N0", "N1", "N2", "N3")):
        rng[(r["cohort"], r["cell"], r["source_contrast"])].append(r)
wr("Q7_RELATION_RANGE_SUMMARY.csv", [{"cohort": k[0], "cell": k[1], "source_contrast": k[2], "variants": len(v),
                                      "J_source_min": min(float(x["J_source"]) for x in v), "J_source_max": max(float(x["J_source"]) for x in v),
                                      "J_model_min": min(float(x["J_model_all_pairs"]) for x in v), "J_model_max": max(float(x["J_model_all_pairs"]) for x in v),
                                      "verdicts": "/".join(sorted({x["verdict"] for x in v}))} for k, v in sorted(rng.items())])
Q = json.load(open(QJ))
rows = []
for i, q in enumerate(Q["queries"], 1):
    d = {"order": i, "query": q}
    for k in sorted({k for v in inv.values() for k in v}):
        d[k] = inv.get(q, {}).get(k, "")
    rows.append(d)
wr("QUERY_INVENTORY.csv", rows)
json.dump({k: Q[k] for k in Q if k != "queries"} | {"n_queries": len(Q["queries"]), "source_file_sha256":
           __import__("hashlib").sha256(QJ.read_bytes()).hexdigest()}, open(OUT / "QUERY_SET_RULES.json", "w"), indent=1)
