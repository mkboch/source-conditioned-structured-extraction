"""Side-by-side comparison of the 1,062-slide (22-lecture) and 1,117-slide (23-lecture) analysis outputs.

Inputs: UPDATED_COMPUTATIONAL_RESULTS/_work/1062 (byte-identical to the stored packages; verified in
logs/05_validation_1062.txt) and UPDATED_COMPUTATIONAL_RESULTS/_work/1117.
Output: OLD_VS_EXPANDED_RESULTS.csv - one row per (file, row key, quantity), every numeric or categorical
value, with the 1,062 value, the 1,117 value, the difference, and flags:
  classification_changed  categorical verdict/direction/classification columns that differ
  scope                   full_cohort | bounded_not_extended (subset100 / ladder / temperature / larger model / A1)
Bounded experiments use the same records in both cohorts and (since the 2026-12-21 revision of xshim) the original
22-lecture bootstrap frame, so every bounded value must be identical; any bounded difference is listed as an error.
Every changed classification gets a change_category:
  statistical_verdict        a CI-based verdict / direction / classification of a statistic changed
  derived_flag               a flag computed FROM verdicts (verdict_changed_vs_N0, used_in_N3, ambiguous_short_form)
  lolo_denominator_only      leave-one-lecture-out agreement "n/n" -> "m/m" (all refits agree in both; only the
                             number of lectures changed)
  lolo_agreement             leave-one-lecture-out agreement changed otherwise
  obsolete_manuscript_check  status of a check of the earlier manuscript version's 1,062-slide numbers against the 1,117
                             recomputation (claim map / claim checks): not a scientific result
Label normalisation for matching: the 1,117 outputs label the cohort "full1117" and the Human-100 block "Human-100"
(the 1,062 outputs keep the original labels "full1062" / "subset100").
Also writes logs/06_classification_changes.json.
"""
import csv
import json
import math
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
W = PKG / "UPDATED_COMPUTATIONAL_RESULTS/_work"
CLASS_COLS = {"verdict", "classification", "simul_verdict", "common_slide_verdict", "direction", "verdict_N0",
              "verdict_changed_vs_N0", "status", "evidence_status", "used_in_N3", "ambiguous_short_form", "LOLO_same_verdict"}
FILES = {  # relative path -> key columns
    "computational_evidence/results/PRIMARY_COMPARATOR_RESULTS.csv": ["role", "source_contrast", "comparator", "cell"],
    "computational_evidence/results/NORMALIZATION_ROBUSTNESS.csv": ["normalization", "source_contrast", "comparator", "cell"],
    "computational_evidence/results/CONFIGURATION_ENDPOINTS.csv": ["model", "task", "configuration", "cohort"],
    "computational_evidence/results/FACTOR_AGREEMENT_FULL.csv": ["block", "model", "task", "factor"],
    "computational_evidence/results/FACTOR_AGREEMENT_FULL_PAIRWISE.csv": ["block", "model", "task", "factor_a", "factor_b"],
    "computational_evidence/results/FACTOR_AGREEMENT_100.csv": ["block", "model", "task", "factor", "factor_a", "factor_b"],
    "computational_evidence/results/YIELD_DECOMPOSITION.csv": ["task", "block", "endpoint", "term"],
    "computational_evidence/results/DOWNSTREAM_QUERY_BY_AXIS.csv": ["axis", "task", "query_type"],
    "computational_evidence/results/NORMALIZATION_MERGE_AUDIT.csv": ["normalization", "task", "variant_key"],
    "computational_evidence/results/ABBREVIATION_DICTIONARY_AUTOEXTRACTED.csv": ["short_form"],
    "computational_evidence/results/DESIGN_INVENTORY.csv": ["model", "task", "configuration", "cohort"],
    "manuscript_checks/COMPARATOR_ELIGIBILITY_CHECK.csv": ["source_contrast", "cell", "scheme"],
    "analysis_recovery_2026_11/outputs/graph_query_consistency.csv": ["model", "task", "axis", "comparison", "query_type"],
    "analysis_recovery_2026_11/outputs/graph_query_change_counts.csv": ["model", "task", "axis", "comparison", "query_type"],
}
JSONS = ["publication_evidence/results/CORE_RECOUNT.json", "publication_evidence/results/EXPERIMENT_RECOUNT.json",
         "computational_evidence/logs/14_claim_checks.json"]
BOUNDED_JSON = ("C_ladder", "C_total_invalid", "B_temperature", "E_sequential", "E_agreement", "concept_budget_A1")


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def scope_of(fname, key):
    if "FACTOR_AGREEMENT_100" in fname or "subset100" in key or "Human-100" in key:
        return "bounded_not_extended"
    if any(b in key for b in BOUNDED_JSON):
        return "bounded_not_extended"
    return "full_cohort"


rows, changes, missing = [], [], []
FLAG_COLS = {"verdict_changed_vs_N0", "used_in_N3", "ambiguous_short_form"}


def category(fname, col, a, b):
    last = col.split(".")[-1]
    if "MANUSCRIPT_CLAIM_EVIDENCE_MAP" in fname or "14_claim_checks" in fname or last in ("status", "evidence_status"):
        return "obsolete_manuscript_check"
    if last in FLAG_COLS:
        return "derived_flag"
    if last == "LOLO_same_verdict" or "same_verdict_refits" in last:
        sa, sb = str(a).split("/"), str(b).split("/")
        if len(sa) == 2 and len(sb) == 2 and sa[0] == sa[1] and sb[0] == sb[1]:
            return "lolo_denominator_only"
        return "lolo_agreement"
    return "statistical_verdict"


def norm_label(v):
    return v.replace("full1117", "full1062").replace("Human-100", "subset100") if isinstance(v, str) else v


def add(fname, key, col, a, b):
    na, nb = num(a), num(b)
    is_class = col in CLASS_COLS or col.split(".")[-1] in CLASS_COLS or col.split(".")[-1].startswith("verdict")
    sc = scope_of(fname, key)
    r = {"file": fname.split("/")[-1], "row_key": key, "quantity": col, "value_1062": a, "value_1117": b,
         "difference_1117_minus_1062": None if (na is None or nb is None or isinstance(a, bool)) else round(nb - na, 6),
         "changed": str(norm_label(a)) != str(norm_label(b)), "scope": sc}
    r["classification_changed"] = bool((is_class or "same_verdict_refits" in col) and r["changed"])
    r["change_category"] = category(fname, col, a, b) if r["classification_changed"] else ""
    rows.append(r)
    if r["classification_changed"]:
        changes.append(r)


for f, keys in FILES.items():
    A = {tuple(r.get(k, "") for k in keys): r for r in csv.DictReader(open(W / "1062" / f))}
    B = {tuple(norm_label(r.get(k, "")) for k in keys): r for r in csv.DictReader(open(W / "1117" / f))}
    for k in sorted(set(A) | set(B)):
        if k not in A or k not in B:
            missing.append({"file": f, "key": k, "in_1062": k in A, "in_1117": k in B}); continue
        for col in A[k]:
            if col in keys:
                continue
            add(f, "|".join(k), col, A[k][col], B[k].get(col))


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}.{k}" if p else str(k))
    elif isinstance(o, list) and o and all(isinstance(x, (int, float, str, bool)) or x is None for x in o) and len(o) <= 4:
        for i, v in enumerate(o):
            yield f"{p}[{i}]", v
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


for f in JSONS:
    A = dict(flat(json.load(open(W / "1062" / f))))
    B = dict(flat(json.load(open(W / "1117" / f))))
    for k in sorted(set(A) | set(B), key=str):
        if k not in A or k not in B:
            missing.append({"file": f, "key": k, "in_1062": k in A, "in_1117": k in B}); continue
        head, _, last = k.rpartition(".")
        add(f, head, last, A[k], B[k])

out = PKG / "OLD_VS_EXPANDED_RESULTS.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
from collections import Counter  # noqa: E402
summary = {"rows": len(rows), "changed_values": sum(r["changed"] for r in rows),
           "bounded_rows": sum(r["scope"] != "full_cohort" for r in rows),
           "bounded_values_changed_ERROR": [r for r in rows if r["scope"] != "full_cohort" and r["changed"]],
           "classification_changes_by_category": dict(Counter(c["change_category"] for c in changes)),
           "classification_changes": changes,
           "keys_present_in_only_one_cohort": missing}
(PKG / "logs").mkdir(parents=True, exist_ok=True)
json.dump(summary, open(PKG / "logs/06_classification_changes.json", "w"), indent=1, default=str)
print("rows", len(rows), "changed", summary["changed_values"], "bounded rows", summary["bounded_rows"],
      "bounded values changed (must be 0):", len(summary["bounded_values_changed_ERROR"]),
      "class changes by category", summary["classification_changes_by_category"], "unmatched keys", len(missing))
for c in changes:
    print(f"  [{c['change_category']}] {c['file']:34s} {c['row_key'][:64]:64s} {c['quantity']:22s} {c['value_1062']} -> {c['value_1117']}")
