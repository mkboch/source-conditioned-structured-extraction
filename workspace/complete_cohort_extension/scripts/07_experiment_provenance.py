"""EXPERIMENT_PROVENANCE.csv: one row per analysed generation condition, read from the records themselves.

Full-cohort conditions (59): 1,062-slide original records + 55-slide Lecture 20 extension records.
Bounded experiments: listed with their own (unchanged) denominators; not extended.
Every field is read from the records; 'not recorded' is written where a record carries no value.
"""
import csv
import glob
import json
from collections import Counter
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
rel = lambda p: str(Path(p).resolve()).replace(str(AV) + "/", "")
canary = json.load(open(PKG / "logs/04_canary_summary.json"))["per_model_code_path"]


def load(p):
    if not Path(p).exists() and __import__("os").environ.get("RELEASE_TRIAL") == "1":
        return []  # trial run while generation is still running; the final run requires every file
    return [json.loads(l) for l in open(p) if l.strip()]


def summarize(rows):
    gc = Counter(json.dumps({k: (r.get("generation_config") or {}).get(k) for k in ("max_new_tokens", "do_sample", "temperature", "top_p")}, sort_keys=True) for r in rows)
    val = sum(bool(r.get("json_parse_success")) and bool(r.get("schema_valid")) and not r.get("generation_error") for r in rows)
    ts = sorted(r["timestamp"] for r in rows)
    one = lambda f: ";".join(sorted({str(r.get(f)) if r.get(f) not in (None, "") else "not recorded" for r in rows}))
    runner = ";".join(sorted({json.dumps(r["frozen_runner_sha256"], sort_keys=True) if r.get("frozen_runner_sha256") else "not recorded in record" for r in rows}))
    return dict(n_records=len(rows), n_slides=len({(r["lecture"], r["slide_id"]) for r in rows}), n_valid=val,
                validity_pct=round(100 * val / len(rows), 2) if rows else None, n_generation_errors=sum(bool(r.get("generation_error")) for r in rows),
                first_timestamp=ts[0], last_timestamp=ts[-1], generation_config=";".join(gc), model_revision=one("model_revision"),
                transformers_version=one("transformers_version"), prompt_version=one("prompt_version"), prompt_sha256=one("prompt_sha256"),
                base_seed=one("random_seed"), dataset_manifest_hash=one("dataset_manifest_hash"), experiment_version=one("experiment_version"),
                frozen_runner_sha256=runner)


out = []
for j in json.load(open(PKG / "generation/jobs_lecture20.json")):
    path = "v2_runner" if j["runner"] == "v2" else ("stage3_wrapper" if j["runner"] == "stage3" else "v3_runner")
    orig_all, new_all = load(j["original_records"]), load(j["records_path"])
    for mode in j["modes"]:
        for task in j["tasks"]:
            o = [r for r in orig_all if r["mode"] == mode and r["task"] == task]
            n = [r for r in new_all if r["mode"] == mode and r["task"] == task]
            if not n and __import__("os").environ.get("RELEASE_TRIAL") == "1":
                continue
            so, sn = summarize(o), summarize(n)
            row = {"scope": "full_cohort_extended", "model": j["model"], "task": "relations" if task == "triples" else task,
                   "source": mode, "condition": j["condition"], "code_path": path, "interpreter_env": "gemma_venv (transformers 5.14.1)" if "venv_gemma4" in j["python"] else "base (transformers 4.57.6)",
                   "original_records": rel(j["original_records"]), "lecture20_records": rel(j["records_path"]),
                   "canary_byte_identical": canary.get(f"{j['model']} | {path}")}
            for k, v in so.items():
                row[f"orig_{k}"] = v
            for k, v in sn.items():
                row[f"L20_{k}"] = v
            row["config_match"] = all(so[k] == sn[k] for k in ("generation_config", "model_revision", "prompt_version", "prompt_sha256", "base_seed", "experiment_version", "frozen_runner_sha256")) \
                and (so["transformers_version"] == sn["transformers_version"] or so["transformers_version"] == "not recorded")
            if j["condition"].startswith("qwen_P0_repeat"):
                row["note"] = ("deterministic rerun control. ORIGINAL rerun: separate session 2026-09-04/05, about 8-9 days after the P0 run "
                               "(2026-08-26/28). LECTURE 20 rerun: generated in the SAME extension session as the Lecture 20 P0 records; "
                               "it tests same-session repeatability only.")
            elif j["runner"] == "v2":
                row["note"] = "experiment_v2 records carry no transformers_version / frozen_runner_sha256 field; environment inferred (see EXPERIMENT_EXTENSION_PLAN.md flag 2) and confirmed by the byte-identical canary"
            else:
                row["note"] = ""
            out.append(row)

S3E, V3R, A1 = AV / "stage3_expansion_2026_11/experiments", AV / "experiment_v3_main/results", AV / "analysis_recovery_2026_11/addons/A1_concept_budget_1024/results"
BOUNDED = [("temperature 1.0 (Stage 3 B)", "Human-100 sample (100 slides, 22 lectures)", f"{S3E}/B_temperature/*/records.jsonl"),
           ("relation budget ladder 1,536/2,048 (Stage 3 C)", "records still length-limited at 1,024 plus controls", f"{S3E}/C_ladder/*/records.jsonl"),
           ("larger model Qwen3.5-122B-A10B-FP8 via vLLM (Stage 3 E)", "Human-100 sample", f"{S3E}/E_larger_model/records.jsonl"),
           ("relations 512 vs 1,024 diagnostic", "Pilot-100 (manifest rows 1, 11, ..., 991)", f"{V3R}/token_budget_1024/*/records.jsonl"),
           ("visual resolution (stage 9)", "Pilot-100, IMG only", f"{V3R}/stage9_resolution/*/records.jsonl"),
           ("concept budget 512 -> 1,024 add-on A1", "predefined targeted sample: ceiling-invalid records + 20 valid controls per model", f"{A1}/*/records.jsonl")]
for name, sample, pat in BOUNDED:
    for p in sorted(glob.glob(pat)):
        rows = load(p)
        s = summarize(rows)
        row = {"scope": "bounded_not_extended", "model": ";".join(sorted({r.get("model_id", "?") for r in rows})), "task": ";".join(sorted({r["task"] for r in rows})),
               "source": ";".join(sorted({r["mode"] for r in rows})), "condition": f"{name} :: {Path(p).parent.name}", "code_path": "", "interpreter_env": "",
               "original_records": rel(p), "lecture20_records": "", "canary_byte_identical": "", "config_match": "",
               "note": f"sampling scope: {sample}; denominator unchanged by the Lecture 20 extension"}
        for k, v in s.items():
            row[f"orig_{k}"] = v
        out.append(row)

keys = []
for r in out:
    for k in r:
        if k not in keys:
            keys.append(k)
with open(PKG / "EXPERIMENT_PROVENANCE.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n"); w.writeheader(); w.writerows(out)
full = [r for r in out if r["scope"] == "full_cohort_extended"]
print("full-cohort conditions:", len(full), "| L20 records:", sum(r["L20_n_records"] for r in full),
      "| config_match all:", all(r["config_match"] for r in full), "| bounded rows:", len(out) - len(full))
for r in full:
    if not r["config_match"] or r["L20_n_records"] != 55 or r["L20_n_generation_errors"]:
        print("  CHECK", r["model"], r["condition"], r["source"], r["task"], r["L20_n_records"], r["L20_n_generation_errors"], r["config_match"])
