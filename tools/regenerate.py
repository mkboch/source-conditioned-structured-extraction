#!/usr/bin/env python3
"""Regenerate model outputs into a NEW directory and compare them with immutable reference records.

    python3 regenerate.py --jobs JOBS.json --out-root NEW_EMPTY_DIR --workdir WORKSPACE/experiment_v3_main
                          [--only NAME[,NAME...]] [--gpus 0,1,...] [--resume] [--expect-identical | --no-reference]

Safety rules (enforced, not advisory)
  * Reference records are read-only inputs. Every job writes ONLY below <out-root>/<job name>/.
  * <out-root> must not exist or must be empty. A non-empty <out-root> is refused unless --resume is given
    (documented resume mode: v3 jobs skip completed keys, v2 jobs are refused because the v2 runner appends).
  * <out-root> may not contain, or lie inside the directory of, any reference record file.
  * Without --resume a v3 job must report "already complete : 0" and "to generate: <expected>" in its log, so a
    v3 run cannot silently skip the reproduction; a v2 job's records file must not exist before launch.
  * After each job: executed record count == expected, record keys == selection x modes x tasks, no duplicate keys,
    no generation errors. A runner exit code != 0 fails the job, with one documented exception: the frozen v2
    runner returns 1 when any record is invalid (`return 1 if bad else 0`); rc == 1 is accepted for a v2 job only
    if the records file is complete, has no traceback in its log and actually contains an invalid record.
  * Every regenerated record is compared with its reference record: raw_output (always), exact_prompt (when the
    reference keeps it) and record_seed (when the reference records one).
  * Redacted references (public release): e-mail addresses in released records are replaced by "[email-redacted-N]".
    A regenerated raw_output then counts as matching only if it equals the reference character for character
    everywhere else, each placeholder position holds an e-mail address, and the placeholder->address mapping is
    one-to-one within the record (case-insensitive). Such records are counted separately
    ("identical_except_redacted_email"); byte-identical records are counted as "raw_identical".
  * Without the reference records (the repository does not contain them; see docs/REPRODUCIBILITY.md), pass
    --no-reference: every check above except the comparison with reference records is still applied, and the report
    states that no comparison was made. --no-reference and --expect-identical are mutually exclusive.
  * Exit status: 0 only if every selected job passes (and, with --expect-identical, every raw output is identical).
Outputs: <out-root>/REGEN_REPORT.json, <out-root>/REGEN_COMPARISON.csv, <out-root>/logs/<job>.log
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", required=True, type=Path)
ap.add_argument("--out-root", required=True, type=Path)
ap.add_argument("--workdir", required=True, type=Path, help="working directory for the runners (<workspace>/experiment_v3_main)")
ap.add_argument("--only", default="")
ap.add_argument("--gpus", default="", help="comma list; job i on its own 'gpu' field, remapped onto this list")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--expect-identical", action="store_true")
ap.add_argument("--no-reference", action="store_true", help="generate and check without comparing to reference records")
a = ap.parse_args()
if a.no_reference and a.expect_identical:
    raise SystemExit("--no-reference and --expect-identical are mutually exclusive")

now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
KEY = lambda r: (r["lecture"], r["slide_id"], r["mode"], r["task"])
PLACEHOLDER = re.compile(r"\[email-redacted-\d+\]")
EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # the pattern the release builder redacted


def redaction_match(ref, gen):
    """True if gen equals the redacted reference ref everywhere except at placeholder positions, each of which holds
    an e-mail address, with a one-to-one placeholder<->address mapping (case-insensitive) within the record."""
    if not isinstance(ref, str) or not isinstance(gen, str) or not PLACEHOLDER.search(ref):
        return False
    parts, ids = PLACEHOLDER.split(ref), PLACEHOLDER.findall(ref)
    m = re.fullmatch("".join(re.escape(p) + (f"({EMAIL})" if i < len(ids) else "") for i, p in enumerate(parts)), gen, re.S)
    if not m:
        return False
    fwd, back = {}, {}
    for ph, addr in zip(ids, m.groups()):
        addr = addr.lower()
        if fwd.setdefault(ph, addr) != addr or back.setdefault(addr, ph) != ph:
            return False
    return not re.search(EMAIL, PLACEHOLDER.sub("", ref))
read_jsonl = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

jobs = json.load(open(a.jobs))
if a.only:
    want = set(a.only.split(","))
    jobs = [j for j in jobs if j["name"] in want]
    missing = want - {j["name"] for j in jobs}
    if missing:
        raise SystemExit(f"unknown job names: {sorted(missing)}")
if not jobs:
    raise SystemExit("no jobs selected")
names = [j["name"] for j in jobs]
if len(set(names)) != len(names):
    raise SystemExit("duplicate job names")

out = a.out_root.resolve()
if out.exists() and any(out.iterdir()) and not a.resume:
    raise SystemExit(f"REFUSED: --out-root {out} is not empty (use a new directory, or --resume to continue an interrupted run)")
refs = {Path(r["path"]).resolve() for j in jobs for r in j["reference"]}
for rp in refs:
    if rp == out or out in rp.parents or rp.parent == out or out.is_relative_to(rp.parent):
        raise SystemExit(f"REFUSED: --out-root {out} overlaps reference records {rp}")
if a.resume and any(j["runner"] == "v2" for j in jobs):
    for j in jobs:
        if j["runner"] == "v2" and (out / j["name"]).exists():
            raise SystemExit(f"REFUSED: --resume cannot continue v2 job {j['name']} (the v2 runner appends); delete its directory")
if not a.no_reference:
    for rp in sorted(refs):
        if not rp.is_file():
            raise SystemExit(f"REFUSED: reference records missing: {rp} (obtain them, see docs/REPRODUCIBILITY.md, "
                             "or pass --no-reference to generate without comparison)")
gmap = [int(x) for x in a.gpus.split(",")] if a.gpus else None
(out / "logs").mkdir(parents=True, exist_ok=True)


def records_path(j):
    return out / j["name"] / (f"{j['v2_phase']}/records.jsonl" if j["runner"] == "v2" else "records.jsonl")


def expected_keys(j):
    sel = list(csv.DictReader(open(j["selection_manifest"], newline="")))
    return {(r["lecture"], r["slide_id"], m, t) for r in sel for m in j["modes"] for t in j["tasks"]}


def run_job(j, gpu, report):
    jd = out / j["name"]
    rp = records_path(j)
    pre_existing = len(read_jsonl(rp)) if rp.exists() else 0
    if j["runner"] == "v2" and rp.exists():
        report[j["name"]] = {"status": "FAIL", "reason": "v2 records file existed before launch (would append)"}; return
    args = [x.replace("@@OUT@@", str(jd)) for x in j["args"]]
    assert sum("@@OUT@@" in x for x in j["args"]) == 1, j["name"]
    cmd = [j["python"], j["script"]] + args
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    log = out / "logs" / f"{j['name']}.log"
    t0 = now()
    with open(log, "a") as lf:
        lf.write(f"# {t0} START gpu={gpu} :: {' '.join(cmd)}\n"); lf.flush()
        rc = subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, cwd=str(a.workdir))
        lf.write(f"# {now()} END rc={rc}\n")
    text = log.read_text(errors="replace")
    recs = read_jsonl(rp) if rp.exists() else []
    keys = [KEY(r) for r in recs]
    exp = expected_keys(j)
    problems = []
    if len(exp) != j["n_expected"]:
        problems.append(f"selection gives {len(exp)} keys, job expects {j['n_expected']}")
    if len(keys) != len(set(keys)):
        problems.append(f"{len(keys) - len(set(keys))} duplicate record keys")
    if set(keys) != exp:
        problems.append(f"record keys != expected (missing {len(exp - set(keys))}, extra {len(set(keys) - exp)})")
    n_err = sum(bool(r.get("generation_error")) for r in recs)
    if n_err:
        problems.append(f"{n_err} generation errors")
    executed = len(recs) - pre_existing
    if j["runner"] != "v2" and not a.resume:
        want = f"already complete : 0 | to generate: {j['n_expected']}"
        if want not in text:
            problems.append(f"v3 log lacks '{want}' (runner skipped or resumed)")
    if not a.resume and executed != j["n_expected"]:
        problems.append(f"executed {executed} generations, expected {j['n_expected']}")
    n_invalid = sum(not (r.get("json_parse_success") and r.get("schema_valid") and not r.get("generation_error")) for r in recs)
    rc_ok = rc == 0 or (j["runner"] == "v2" and rc == 1 and "Traceback" not in text and n_invalid > 0 and not problems)
    if not rc_ok:
        problems.append(f"runner exit code {rc}")
    # reference comparison
    ref = {}
    for r in ([] if a.no_reference else j["reference"]):
        for x in read_jsonl(r["path"]):
            if r.get("task") in (None, x["task"]) and KEY(x) in exp:
                ref[KEY(x)] = x
    rows = []
    for r in recs:
        o = ref.get(KEY(r))
        raw_same = o is not None and r.get("raw_output") == o.get("raw_output")
        rows.append({"job": j["name"], "model": j["model"], "condition": j["condition"], "runner": j["runner"],
                     "lecture": r["lecture"], "slide_id": r["slide_id"], "mode": r["mode"], "task": r["task"],
                     "reference_found": o is not None,
                     "raw_output_identical": raw_same,
                     "identical_except_redacted_email": (not raw_same and o is not None
                                                         and redaction_match(o.get("raw_output"), r.get("raw_output"))),
                     "exact_prompt_identical": ("n/a" if o is None or "exact_prompt" not in o else r.get("exact_prompt") == o.get("exact_prompt")),
                     "record_seed_identical": ("n/a" if o is None or "record_seed" not in o else r.get("record_seed") == o.get("record_seed")),
                     "regenerated_valid": bool(r.get("json_parse_success") and r.get("schema_valid") and not r.get("generation_error")),
                     "reference_valid": None if o is None else bool(o.get("json_parse_success") and o.get("schema_valid") and not o.get("generation_error"))})
    n_ref = sum(x["reference_found"] for x in rows)
    if n_ref != len(rows) and not a.no_reference:
        problems.append(f"{len(rows) - n_ref} regenerated records have no reference record")
    n_raw = sum(x["raw_output_identical"] for x in rows)
    n_red = sum(x["identical_except_redacted_email"] for x in rows)
    n_pr_bad = sum(x["exact_prompt_identical"] is False for x in rows)
    n_sd_bad = sum(x["record_seed_identical"] is False for x in rows)
    if n_pr_bad:
        problems.append(f"{n_pr_bad} exact_prompt differences")
    if n_sd_bad:
        problems.append(f"{n_sd_bad} record_seed differences")
    if a.expect_identical and n_raw + n_red != len(rows):
        problems.append(f"{len(rows) - n_raw - n_red} raw outputs differ from reference")
    report[j["name"]] = {"status": "PASS" if not problems else "FAIL", "problems": problems, "gpu": gpu, "start": t0, "end": now(),
                         "rc": rc, "expected": j["n_expected"], "records": len(recs), "unique_keys": len(set(keys)),
                         "executed_this_run": executed, "pre_existing": pre_existing, "invalid": n_invalid,
                         "raw_identical": n_raw, "identical_except_redacted_email": n_red, "compared": len(rows), "records_path": str(rp.relative_to(out)), "_rows": rows}


report = {}
queues = {}
for j in jobs:
    g = j["gpu"] if gmap is None else gmap[j["gpu"] % len(gmap)]
    queues.setdefault(g, []).append(j)


def worker(g, js):
    for j in js:
        try:
            run_job(j, g, report)
        except Exception as e:  # noqa: BLE001 - a crash of the wrapper must fail the job, never pass silently
            report[j["name"]] = {"status": "FAIL", "problems": [f"wrapper exception: {e!r}"]}


started = now()
th = [threading.Thread(target=worker, args=(g, js)) for g, js in sorted(queues.items())]
[t.start() for t in th]
[t.join() for t in th]

rows = [r for v in report.values() for r in v.pop("_rows", [])]
if rows:
    with open(out / "REGEN_COMPARISON.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(rows)
ok = all(report.get(n, {}).get("status") == "PASS" for n in names)
summary = {"started": started, "finished": now(), "jobs_file": a.jobs.name, "resume_mode": a.resume, "expect_identical": a.expect_identical,
           "reference_comparison": "not made (--no-reference)" if a.no_reference else "made",
           "n_jobs": len(names), "n_pass": sum(report.get(n, {}).get("status") == "PASS" for n in names),
           "records_compared": len(rows), "raw_identical": sum(r["raw_output_identical"] for r in rows),
           "identical_except_redacted_email": sum(r["identical_except_redacted_email"] for r in rows), "ALL_PASS": ok,
           "jobs": {n: report.get(n, {"status": "FAIL", "problems": ["not run"]}) for n in names}}
json.dump(summary, open(out / "REGEN_REPORT.json", "w"), indent=1)
for n in names:
    v = summary["jobs"][n]
    print(f"{v['status']} {n}: {v.get('records')}/{v.get('expected')} records, raw identical {v.get('raw_identical')}/{v.get('compared')}"
          + (f" (+{v['identical_except_redacted_email']} identical except redacted e-mail)" if v.get("identical_except_redacted_email") else "")
          + (f"  problems: {v['problems']}" if v.get("problems") else ""))
print(f"ALL_PASS={ok}  raw identical {summary['raw_identical']}/{summary['records_compared']}"
      f"  identical except redacted e-mail {summary['identical_except_redacted_email']}")
sys.exit(0 if ok else 1)
