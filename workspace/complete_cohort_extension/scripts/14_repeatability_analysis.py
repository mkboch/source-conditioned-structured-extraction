"""P6 - matched final-budget deterministic repeatability of InternVL3-14B and Gemma-4-31B (NEW diagnostic, 2026-12-21).

Design (fixed before the runs; generation/regen_jobs_repeatability.json):
  * frozen subset: Pilot-100 (experiment_v3_main/manifests/pilot100_manifest.csv; rows 1, 11, ..., 991 of the frozen
    1,062 manifest; frozen in August 2026, before this diagnostic);
  * configurations: the final ones of the paper - concepts P0 512 tokens (v2 runner) and relations P0 1,024 tokens
    (v3 runner) - plus relations P0 512 tokens, which the same v2 invocation produces (used by the budget comparison);
    all three evidence configurations (MM, TX, IMG); greedy decoding; original runners, arguments and environment;
  * sessions: S0 = the August/November 2026 full-cohort records restricted to Pilot-100; S1 and S2 = two new,
    independent processes (separate model loads on separate GPUs), written to new directories by 10_regenerate.py.
Endpoints per (model, task, budget, configuration) and session pair:
  raw_identical (byte identity of raw_output), validity agreement, and for pairs where both are valid the mean
  item-set Jaccard (frozen v3_metrics.item_set; union-non-empty rule) and the number of pairs with different item sets.
No bootstrap is applied (this is a count of exact reproductions, not an estimate over lectures).
Writes UPDATED_COMPUTATIONAL_RESULTS/repeatability/REPEATABILITY_FINAL_BUDGET.csv and .json.
"""
import csv
import itertools
import json
import sys
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AV / "experiment_v3_main/code"))
import v3_metrics as VM  # noqa: E402

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else AV / "complete_cohort_extension/generation/repeatability"
OUT = PKG / "UPDATED_COMPUTATIONAL_RESULTS/repeatability"
OUT.mkdir(parents=True, exist_ok=True)
jobs = json.load(open(PKG / "generation/regen_jobs_repeatability.json"))
report = json.load(open(RUN / "REGEN_REPORT.json"))
KEY = lambda r: (r["lecture"], r["slide_id"], r["mode"], r["task"])
sess = {}  # (model, runner) -> {"S0": {...}, "S1": {...}, "S2": {...}}
for j in jobs:
    s = j["name"].rsplit("__REPEAT_", 1)[1]
    d = sess.setdefault((j["model"], j["runner"]), {})
    rp = RUN / report["jobs"][j["name"]]["records_path"]
    d[s] = {KEY(r): r for r in VM.read_jsonl(rp)}
    if "S0" not in d:
        ref = {}
        for r in j["reference"]:
            for x in VM.read_jsonl(Path(r["path"])):
                if r.get("task") in (None, x["task"]):
                    ref[KEY(x)] = x
        d["S0"] = {k: ref[k] for k in d[s]}  # restricted to the regenerated (Pilot-100) keys
rows = []
for (model, runner), d in sorted(sess.items()):
    keys = sorted(set(d["S1"]) & set(d["S2"]) & set(d["S0"]))
    assert len(keys) == len(d["S1"]) == len(d["S2"])
    budget = {"v2": 512, "v3": 1024}[runner]
    for task, mode in sorted({(k[3], k[2]) for k in keys}):
        ks = [k for k in keys if k[3] == task and k[2] == mode]
        for a, b in itertools.combinations(("S0", "S1", "S2"), 2):
            ra, rb = [d[a][k] for k in ks], [d[b][k] for k in ks]
            ident = sum(x["raw_output"] == y["raw_output"] for x, y in zip(ra, rb))
            va = [VM.is_valid(x) for x in ra]; vb = [VM.is_valid(y) for y in rb]
            both = [(x, y) for x, y, p, q in zip(ra, rb, va, vb) if p and q]
            js, diff = [], 0
            for x, y in both:
                A, B = VM.item_set(task, x.get("parsed_output")), VM.item_set(task, y.get("parsed_output"))
                diff += A != B
                if A | B:
                    js.append(len(A & B) / len(A | B))
            rows.append({"model": model, "task": "relations" if task == "triples" else task, "max_new_tokens": budget,
                         "final_configuration": (task == "concepts" and budget == 512) or (task == "triples" and budget == 1024),
                         "evidence": mode, "session_pair": f"{a}-{b}", "n_slides": len(ks), "raw_identical": ident,
                         "raw_identical_pct": round(100 * ident / len(ks), 2), "validity_agree": sum(p == q for p, q in zip(va, vb)),
                         "n_both_valid": len(both), "item_sets_differ": diff,
                         "mean_item_jaccard_both_valid": round(sum(js) / len(js), 4) if js else None})
with open(OUT / "REPEATABILITY_FINAL_BUDGET.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
tot = {}
for r in rows:
    t = tot.setdefault((r["model"], r["session_pair"]), [0, 0])
    t[0] += r["raw_identical"]; t[1] += r["n_slides"]
summary = {"design": __doc__.split("Endpoints")[0].strip(), "regen_report_all_pass": report["ALL_PASS"],
           "jobs": {n: {k: v[k] for k in ("status", "records", "expected", "unique_keys", "executed_this_run", "rc", "gpu", "start", "end")}
                    for n, v in report["jobs"].items()},
           "raw_identical_by_model_and_session_pair": {f"{m} {p}": f"{a}/{b}" for (m, p), (a, b) in sorted(tot.items())},
           "rows": rows}
json.dump(summary, open(OUT / "REPEATABILITY_FINAL_BUDGET.json", "w"), indent=1)
for k, v in summary["raw_identical_by_model_and_session_pair"].items():
    print(k, v)
