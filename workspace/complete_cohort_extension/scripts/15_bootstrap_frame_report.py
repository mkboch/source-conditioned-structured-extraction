"""Document the bootstrap sampling frame of every reported experiment and the effect of the frame correction.

Inputs: UPDATED_COMPUTATIONAL_RESULTS/_work/{1062,1117} (current runs), the previous 1,117 run with the global
23-lecture frame (acceptance_work/previous_run_global23/1117), the bounded experiments' records
(read only to count slides and lectures).
Outputs (UPDATED_COMPUTATIONAL_RESULTS/bootstrap_frames/):
  BOOTSTRAP_FRAME_BY_EXPERIMENT.csv   experiment, slide set, lectures with items, frame (1,062 run / corrected 1,117
                                      run / previous 1,117 run), inference used, justification
  BOOTSTRAP_FRAME_CORRECTION.csv      every value that differs between the previous and the corrected 1,117 run, with
                                      the 1,062 value, and whether a classification field changed
  BOOTSTRAP_CALLS.csv                 per-script bootstrap call counts by frame (from xshim's call log)
No statistic is copied or overwritten: all values are read from the outputs of the analysis scripts.
"""
import csv
import glob
import json
import os
from collections import Counter
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = AV / "complete_cohort_extension"
W = PKG / "UPDATED_COMPUTATIONAL_RESULTS/_work"
PREV = AV / "acceptance_work/previous_run_global23/1117"
OUT = PKG / "UPDATED_COMPUTATIONAL_RESULTS/bootstrap_frames"
OUT.mkdir(parents=True, exist_ok=True)
S3, RR, V3 = AV / "stage3_expansion_2026_11", AV / "analysis_recovery_2026_11", AV / "experiment_v3_main"


def lects(keys):
    return len({k[0] for k in keys}), len(set(keys))


def rec_keys(paths):
    ks = set()
    for p in paths:
        for l in open(p):
            if l.strip():
                r = json.loads(l); ks.add((r["lecture"], r["slide_id"]))
    return ks


H = {(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(S3 / "manifests/HUMAN100_FROZEN_MANIFEST.csv"))}
PIL = {(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(V3 / "manifests/pilot100_manifest.csv"))}
FULL = {(r["lecture"], r["slide_id"]) for r in csv.DictReader(open(PKG / "EXPANDED_MANIFEST.csv"))}
CLAD = rec_keys(glob.glob(str(S3 / "experiments/C_ladder/C_ladder_*/records.jsonl")))
ELM = rec_keys([S3 / "experiments/E_larger_model/records.jsonl"])
A1 = {tuple(Path(p).name.split("__")[:2]) for p in glob.glob(str(RR / "addons/A1_concept_budget_1024/results/*/*.json"))}
J = lambda keys: f"{lects(keys)[1]} slides / {lects(keys)[0]} lectures"
FULL_J = "lecture-cluster bootstrap over the complete cohort; Lecture 20 is a sampled cluster"
BOUND_J = ("fixed subset drawn from the 1,062-slide cohort and not extended to Lecture 20; the 1,117 run reuses the "
           "original 22-lecture frame and weight matrix, so its intervals equal the published 1,062-run intervals")
EXP = [
    ("Primary comparator, source vs model contrasts (13)", "PRIMARY_COMPARATOR_RESULTS.csv", J(FULL), "23", "lecture-cluster percentile CI + simultaneous band", FULL_J),
    ("Comparator eligibility schemes A-D (15)", "COMPARATOR_ELIGIBILITY_CHECK.csv", J(FULL), "23", "lecture-cluster percentile CI", FULL_J),
    ("Normalization robustness (12)", "NORMALIZATION_ROBUSTNESS.csv", J(FULL), "23", "lecture-cluster percentile CI", FULL_J),
    ("Core recount, extremal comparator + LOLO (07)", "CORE_RECOUNT.json", J(FULL), "23 (LOLO refits: 22 = 23 minus the left-out lecture)", "lecture-cluster CI; leave-one-lecture-out", FULL_J),
    ("Factor agreement, full cohort (11)", "FACTOR_AGREEMENT_FULL*.csv", J(FULL), "23", "lecture-cluster percentile CI", FULL_J),
    ("Configuration endpoints, full-cohort configurations (11)", "CONFIGURATION_ENDPOINTS.csv (cohort full1117)", J(FULL), "23", "lecture-cluster percentile CI", FULL_J),
    ("Yield variance decomposition (11)", "YIELD_DECOMPOSITION.csv", J(FULL), "23 (weight matrix indexed directly)", "lecture-cluster percentile CI", FULL_J),
    ("Relation budget 512 vs 1,024, full cohort (04 section A)", "EXPERIMENT_RECOUNT.json A_full_cohort_512_vs_1024", J(FULL), "23", "lecture-cluster percentile CI", FULL_J),
    ("Claim-map recomputations (14)", "MANUSCRIPT_CLAIM_EVIDENCE_MAP.csv", J(FULL), "23", "lecture-cluster percentile CI", FULL_J + "; status column is an obsolete manuscript-value check"),
    ("Second temperature T = 1.0 (04 section B; 11 Human-100 blocks)", "EXPERIMENT_RECOUNT.json B_temperature; FACTOR_AGREEMENT_100.csv; CONFIGURATION_ENDPOINTS.csv (Human-100 rows)", f"Human-100: {J(H)}", "22 (original)", "lecture-cluster percentile CI", BOUND_J),
    ("Larger model Qwen3.5-122B-A10B (04 section E)", "EXPERIMENT_RECOUNT.json E_sequential_validity, E_agreement", f"Human-100 records: {J(ELM)}", "22 (original)", "lecture-cluster percentile CI", BOUND_J),
    ("Relation budget ladder 1,536 / 2,048 (04 section C)", "EXPERIMENT_RECOUNT.json C_ladder", f"C ladder: {J(CLAD)}", "none (counts only)", "exact counts, no interval", "no bootstrap is computed"),
    ("Concept budget 1,024 census A1 (14 claim checks)", "14_claim_checks.json concept budget", f"A1: {J(A1)}", "none (counts only)", "exact counts, no interval", "no bootstrap is computed"),
    ("Graph-query answer consistency (s11/s20; 04 section G)", "graph_query_*.csv", "30 frozen queries over the complete cohort", "query bootstrap (30 queries), seed 20261124", "query-resampling percentile CI", "the resampled unit is the query, not the lecture; unaffected by the lecture frame"),
    ("Pilot-100 deterministic reruns (InternVL, Gemma; 512)", "historical stage-2/4/7 records (not re-analysed here)", f"Pilot-100: {J(PIL)}", "none (counts only)", "exact counts", "byte-identity counts"),
    ("Final-budget repeatability (P6, new)", "repeatability/REPEATABILITY_FINAL_BUDGET.csv", f"Pilot-100: {J(PIL)}", "none (counts only)", "exact counts", "byte-identity counts; no estimate over lectures"),
]
with open(OUT / "BOOTSTRAP_FRAME_BY_EXPERIMENT.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n")
    w.writerow(["experiment", "outputs", "slide_set", "frame_1117_corrected", "frame_1062_run", "frame_1117_previous_run", "inference", "justification"])
    for e, o, s, f, inf, j in EXP:
        prev = "23 (global; incorrect for this subset)" if f.startswith("22") else f
        w.writerow([e, o, s, f, f if not f.startswith("23") else "22", prev, inf, j])


def flat(o, p=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from flat(v, f"{p}.{k}" if p else k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from flat(v, f"{p}[{i}]")
    else:
        yield p, o


def load(path):
    if path.endswith(".json"):
        return dict(flat(json.load(open(path))))
    rows = list(csv.reader(open(path))); h = rows[0]
    return {f"row{i + 1}:{h[j]}": v for i, r in enumerate(rows[1:]) for j, v in enumerate(r)}


CLASS = ("verdict", "direction", "classification", "status")
rows = []
N = W / "1117"
for f in sorted(glob.glob(str(N / "**/*"), recursive=True)):
    rel = os.path.relpath(f, N)
    if not os.path.isfile(f) or "scripts/" in rel or "stdout_" in rel or rel.startswith("_bootstrap_frames"):
        continue
    a, b = load(str(PREV / rel)), load(f)
    o = load(str(W / "1062" / rel))
    for k in a:
        lab = lambda s: str(s).replace("full1062", "full1117").replace("subset100", "Human-100").replace(
            "T0.7 has 3 seeds on 1,062; T1.0 has 2 seeds on 100", "T0.7 has 3 seeds on 1,117; T1.0 has 2 seeds on Human-100")
        if a[k] != b.get(k) and lab(a[k]) != str(b.get(k)):  # label-only changes (05 LABELS_1117) are not frame effects
            rows.append({"file": rel, "key": k, "previous_1117_global23": a[k], "corrected_1117": b.get(k), "value_1062": o.get(k),
                         "corrected_equals_1062": o.get(k) == b.get(k), "is_classification_field": k.split(":")[-1].split(".")[-1].startswith(CLASS)})
with open(OUT / "BOOTSTRAP_FRAME_CORRECTION.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "key", "previous_1117_global23", "corrected_1117", "value_1062", "corrected_equals_1062", "is_classification_field"],
                       lineterminator="\n")
    w.writeheader(); w.writerows(rows)
calls = []
for c in ("1062", "1117"):
    agg = Counter()
    for f in sorted((W / c / "_bootstrap_frames").glob("*.json")):
        d = json.load(open(f))
        for r in d["calls"]:
            agg[(d["script"], r["frame"])] += r["n_calls"]
    calls += [{"cohort": c, "script": s, "frame": fr, "n_bootstrap_statistics": n} for (s, fr), n in sorted(agg.items())]
with open(OUT / "BOOTSTRAP_CALLS.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(calls[0]), lineterminator="\n"); w.writeheader(); w.writerows(calls)
by_file = Counter(r["file"] for r in rows)
print("values changed by the frame correction:", len(rows), dict(by_file))
print("all corrected values equal the 1,062-run values:", all(r["corrected_equals_1062"] for r in rows))
print("classification fields changed by the correction:", [r for r in rows if r["is_classification_field"]])
