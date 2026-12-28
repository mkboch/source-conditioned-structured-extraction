"""Reproducibility canary: compare every regenerated record with the stored original, byte for byte.

Acceptance rule (fixed before the comparison was run): a model x code path passes only if EVERY canary
record has (a) exact_prompt identical, (b) raw_output identical, (c) record_seed identical where the original
records one. Nothing is relaxed; any difference is reported per record.
Writes results/CANARY_REPRODUCIBILITY.csv and logs/04_canary_summary.json.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


def read_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


rows, summary = [], defaultdict(lambda: {"n": 0, "raw_identical": 0, "prompt_identical": 0, "seed_identical": 0, "missing": 0})
for j in json.load(open(PKG / "generation/jobs_canary.json")):
    orig = {(r["lecture"], r["slide_id"], r["mode"], r["task"]): r for r in read_jsonl(j["original_records"])}
    gen_path = Path(j["records_path"])
    new = read_jsonl(gen_path) if gen_path.exists() else []
    new_keys = {(r["lecture"], r["slide_id"], r["mode"], r["task"]) for r in new}
    path = "v2_runner" if j["runner"] == "v2" else ("stage3_wrapper" if j["runner"] == "stage3" else "v3_runner")
    for r in new:
        k = (r["lecture"], r["slide_id"], r["mode"], r["task"])
        o = orig[k]
        raw_eq = r.get("raw_output") == o.get("raw_output")
        pr_eq = r.get("exact_prompt") == o.get("exact_prompt")
        sd_eq = ("record_seed" not in o) or (r.get("record_seed") == o.get("record_seed"))
        s = summary[(j["model"], path, j["condition"])]
        s["n"] += 1; s["raw_identical"] += raw_eq; s["prompt_identical"] += pr_eq; s["seed_identical"] += sd_eq
        rows.append({"model": j["model"], "code_path": path, "condition": j["condition"], "lecture": k[0], "slide_id": k[1],
                     "mode": k[2], "task": k[3], "exact_prompt_identical": pr_eq, "raw_output_identical": raw_eq,
                     "record_seed_identical": sd_eq if "record_seed" in o else "n/a (greedy v2 record)",
                     "generation_error": r.get("generation_error") or "",
                     "original_len": len(o.get("raw_output") or ""), "regenerated_len": len(r.get("raw_output") or "")})
    exp = j["n_expected"]
    s = summary[(j["model"], path, j["condition"])]
    s["expected"] = exp
    s["missing"] = exp - len(new_keys)

(PKG / "results").mkdir(exist_ok=True)
with open(PKG / "results/CANARY_REPRODUCIBILITY.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
out, model_pass = [], defaultdict(lambda: True)
for (m, path, c), s in sorted(summary.items()):
    ok = s["missing"] == 0 and s["raw_identical"] == s["prompt_identical"] == s["seed_identical"] == s["n"] == s["expected"]
    model_pass[(m, path)] &= ok
    out.append(dict(model=m, code_path=path, condition=c, **s, PASS=ok))
res = {"per_condition": out, "per_model_code_path": {f"{m} | {p}": v for (m, p), v in model_pass.items()},
       "total_records": len(rows), "total_raw_identical": sum(r["raw_output_identical"] for r in rows),
       "ALL_PASS": all(model_pass.values()) and len(rows) == sum(s["expected"] for s in summary.values())}
json.dump(res, open(PKG / "logs/04_canary_summary.json", "w"), indent=1)
for o in out:
    print(f"{o['model']:22s} {o['code_path']:14s} {o['condition']:36s} {o['raw_identical']}/{o['expected']} raw  prompt {o['prompt_identical']}  seed {o['seed_identical']}  {'PASS' if o['PASS'] else 'FAIL'}")
print("TOTAL", res["total_raw_identical"], "/", res["total_records"], "ALL_PASS =", res["ALL_PASS"])
