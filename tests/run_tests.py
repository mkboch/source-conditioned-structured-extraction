#!/usr/bin/env python3
"""Acceptance tests of the repository. They never write inside the repository.

    python3 tests/run_tests.py                                   # T1-T5, T8 (CPU, about a minute)
    python3 tests/run_tests.py --medislate DIR                   # + T6 dataset verification
    python3 tests/run_tests.py --medislate DIR --records-from FULL_RELEASE            # + T4b record verification
    python3 tests/run_tests.py --medislate DIR --records-from FULL_RELEASE --full     # + T7 (CPU, about 1-2 h)
    python3 tests/run_tests.py --medislate DIR --records-from FULL_RELEASE --gpu-smoke \\
        --base-python PY --gemma-python GEMMA_PY --gpus 0,1,2   # + T9 GPU regeneration smoke test
    --records-from DIR  a full reproducibility release holding the 303 generation-record files listed in
                        RECORDS_MANIFEST.csv (not part of this repository; see docs/REPRODUCIBILITY.md)
    --workdir DIR       scratch location (default: a new temporary directory; must be outside the repository)

T1  SHA256SUMS.txt lists every file of the repository exactly once (the .git directory excepted), every hash matches,
    no cache/transient files exist
T2  no personal data in any file: no e-mail address, home-directory path or IPv4 address; no prior-review identifier
T3  every inventoried workspace file matches RELEASE_INVENTORY.csv; only known placeholders; Python files parse; the
    full-release build round trip reported no mismatch, every repository transform is recorded
    (REPOSITORY_BUILD_LOG.json), and no renamed comparator label (docs/CHANGES.md) remains in workspace/ or results/
T4  the repository contains no generation records; RECORDS_MANIFEST.csv lists each withheld record file once
T4b (with --records-from) every withheld record file is present in FULL_RELEASE with the manifest's SHA-256, and
    carries no exact_prompt and no absolute path
T5  prompt templates equal the hashes frozen in v3_runner.py; prompts/templates/ equals the workspace copies
T6  every image and transcript of the 1,117 slides matches dataset/DATASET_CHECKSUMS.csv
T7  (needs --records-from) materialize a workspace with the records, rerun the complete analysis chain for both
    cohorts, and compare every output with results/cohort_<N>/ byte for byte (path placeholders substituted)
T8  regeneration safety (CPU): every job file (canary, Lecture 20, repeatability, original 1,062-slide cohort) is
    consistent and references only record files listed in RECORDS_MANIFEST.csv; tools/regenerate.py refuses a non-empty output root, an output root overlapping the
    reference records, resuming a v2 job, missing reference records without --no-reference, and --no-reference
    together with --expect-identical; a stand-in CPU job runs end to end with --no-reference
T9  (needs --records-from) GPU smoke test: regenerate one job per runner implementation into a new directory; every
    raw output, prompt and seed must equal the reference records
Exit status 0 only if every selected test passes.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--medislate", type=Path)
ap.add_argument("--full", action="store_true")
ap.add_argument("--gpu-smoke", action="store_true")
ap.add_argument("--base-python", default=sys.executable)
ap.add_argument("--gemma-python", default="")
ap.add_argument("--gpus", default="0")
ap.add_argument("--workdir", type=Path)
ap.add_argument("--records-from", type=Path)
a = ap.parse_args()
sha = lambda b: hashlib.sha256(b).hexdigest()
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
results = []
EXT = "complete_cohort_extension"
TOKENS = ("@@MILU_ROOT@@", "@@BASE_PYTHON@@", "@@GEMMA_PYTHON@@")  # filled in by tools/setup_workspace.py
RUNTIME_TOKENS = ("@@OUT@@",)  # output directory, filled in per job by tools/regenerate.py at run time (checked in T8)


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def scratch():
    if a.workdir:
        d = a.workdir.resolve()
        assert not d.is_relative_to(HERE), "--workdir must be outside the release"
        d.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(dir=d))
    return Path(tempfile.mkdtemp())


def materialize(root, medislate, gemma="", records=False):
    cmd = [sys.executable, str(HERE / "tools/setup_workspace.py"), "--medislate", str(medislate), "--root", str(root),
           "--base-python", a.base_python, "--skip-dataset-check"] + (["--gemma-python", gemma] if gemma else []) \
        + (["--records-from", str(a.records_from)] if records else [])
    subprocess.check_call(cmd, env=ENV, stdout=subprocess.DEVNULL)


# T1 ---------------------------------------------------------------------------------------------------------------
listed, bad = {}, []
for line in open(HERE / "SHA256SUMS.txt"):
    h, p = line.rstrip("\n").split("  ", 1)
    listed[p] = h
present = {str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and ".git" not in p.relative_to(HERE).parts[:1]} - {"SHA256SUMS.txt"}
missing = sorted(set(listed) - present)
unlisted = sorted(present - set(listed))
transient = sorted(p for p in present if "__pycache__" in p or p.endswith((".pyc", ".pyo", ".log", "~")) or "/.ipynb_checkpoints/" in p)
bad = [p for p in sorted(set(listed) & present) if sha((HERE / p).read_bytes()) != listed[p]]
check(f"T1 SHA256SUMS.txt: {len(listed)} entries, every file listed once and matching; no cache or transient files",
      not (missing or unlisted or transient or bad),
      f"missing {missing[:3]} unlisted {unlisted[:3]} transient {transient[:3]} mismatched {bad[:3]}")

# T2 ---------------------------------------------------------------------------------------------------------------
PAT = {"e-mail address": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
       "home-directory path": r"/ho" r"me/[\w.-]+|/Us" r"ers/[\w.-]+|[A-Za-z]:\\\\?Users",
       "IPv4 address": r"(?<![\w.=])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])",
       "prior-review identifier": r"\bARR\s?\d{2,4}\b|open" r"review|rebut" r"tal|meta-?rev" r"iew|reviewer[s]? [A-Z][A-Za-z0-9]{2,4}\b"}
hits = {k: [] for k in PAT}
for p in sorted(HERE.rglob("*")):
    if not p.is_file() or p.suffix in (".png", ".pdf") or p.relative_to(HERE).parts[0] == ".git":
        continue
    t = p.read_bytes().decode("utf-8", errors="replace")
    for k, pat in PAT.items():
        m = re.search(pat, t, flags=re.I if k == "prior-review identifier" else 0)
        if m:
            hits[k].append(f"{p.relative_to(HERE)}: {m.group(0)[:40]}")
check("T2 no e-mail address, home path, IPv4 address or prior-review identifier in any file",
      not any(hits.values()), "; ".join(f"{k}: {v[:2]}" for k, v in hits.items() if v))

# T3 ---------------------------------------------------------------------------------------------------------------
inv = list(csv.DictReader(open(HERE / "RELEASE_INVENTORY.csv")))
bad = []
for r in inv:
    f = HERE / r["release_path"]
    if not f.is_file() or sha(f.read_bytes()) != r["release_sha256"]:
        bad.append(r["release_path"] + " (hash)"); continue
    if r["kind"].startswith("generation_records"):
        continue
    t = f.read_bytes().decode("utf-8")
    if set(re.findall(r"@@[A-Z_]+@@", t)) - set(TOKENS) - set(RUNTIME_TOKENS):
        bad.append(r["release_path"] + " (unknown placeholder)")
    if f.suffix == ".py":
        try:
            ast.parse(t.replace("@@MILU_ROOT@@", "/x").replace("@@BASE_PYTHON@@", "/x/python").replace("@@GEMMA_PYTHON@@", "/x/python"))
        except SyntaxError as e:
            bad.append(f"{r['release_path']} (syntax: {e})")
log = json.load(open(HERE / "REPOSITORY_BUILD_LOG.json"))
rt = log["full_release_build"]["template_and_rename_round_trip"]
gr = log["full_release_build"]["generation_records"]
tr = log["repository_transforms"]
for x in tr:
    f = HERE / x["path"]
    if x["repository_sha256"] is None:  # file removed in the repository version
        if f.exists():
            bad.append(x["path"] + " (should be removed)")
    elif not f.is_file() or sha(f.read_bytes()) != x["repository_sha256"]:
        bad.append(x["path"] + " (transform record)")
# renamed labels and identifiers (docs/CHANGES.md): none of the previous ones is left in the code or the results
OLD_LABELS = ("PRIMARY (selected during revision", "SENSITIVITY (submitted;", "extremal_fixed_submitted", "extremal_fixed(submitted)",
              "PRIMARY (submitted metric)", "simultaneous_submitted", "common_slide_submitted",
              "leave_one_lecture_out_submitted", "submitted_is_fullsample_min", "T2_paired_submitted_rule",
              "submitted comparator")
for p in sorted([*(HERE / "workspace").rglob("*"), *(HERE / "results").rglob("*")]):
    if p.is_file() and p.suffix in (".py", ".csv", ".json", ".jsonl", ".md", ".txt"):
        t = p.read_text(encoding="utf-8", errors="replace")
        bad += [f"{p.relative_to(HERE)} (previous label {o!r})" for o in OLD_LABELS if o in t]
check(f"T3 {len(inv)} inventoried workspace files intact and well formed; build round trip {rt['checked']} files, "
      f"{rt['mismatches']} mismatches; record outputs changed other than e-mail redaction: "
      f"{gr['output_fields_changed_other_than_email_redaction']}; {len(tr)} repository transform(s) recorded; "
      "no previous label or identifier in workspace/ or results/",
      not bad and rt["mismatches"] == 0 and gr["output_fields_changed_other_than_email_redaction"] == 0, "; ".join(bad[:5]))

# T4 ---------------------------------------------------------------------------------------------------------------
man = list(csv.DictReader(open(HERE / "RECORDS_MANIFEST.csv")))
mpaths = [r["release_path"] for r in man]
present_rec = [r["release_path"] for r in man if (HERE / r["release_path"]).exists()]
stray = []  # any workspace file that holds a model output (raw_output field) is a generation record
for p in sorted((HERE / "workspace").rglob("*.json*")):
    lines = p.read_text(encoding="utf-8").splitlines() if p.suffix == ".jsonl" else [p.read_text(encoding="utf-8")]
    for l in lines:
        try:
            d = json.loads(l) if l.strip() else None
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "raw_output" in d:
            stray.append(str(p.relative_to(HERE))); break
check(f"T4 no generation records in the repository; RECORDS_MANIFEST.csv lists {len(man)} withheld files "
      f"({sum(int(r['n_records']) for r in man)} records) once each",
      not present_rec and not stray and len(set(mpaths)) == len(mpaths) == 303
      and not any(r["kind"].startswith("generation_records") for r in inv), f"present {present_rec[:3]} stray {stray[:3]}")
if a.records_from:
    bad, n = [], 0
    for r in man:
        f = a.records_from / r["release_path"]
        if not f.is_file() or sha(f.read_bytes()) != r["release_sha256"]:
            bad.append(r["release_path"] + " (missing or hash)"); continue
        recs = [json.loads(l) for l in open(f)] if f.suffix == ".jsonl" else [json.load(open(f))]
        if len(recs) != int(r["n_records"]):
            bad.append(r["release_path"] + " (count)")
        for d in recs:
            n += 1
            if "exact_prompt" in d or any(str(d.get(k, "")).startswith(("/", "@@")) for k in ("image_path", "text_path")):
                bad.append(r["release_path"]); break
    check(f"T4b {len(man) - len(bad)}/{len(man)} withheld record files found in --records-from with matching SHA-256; "
          f"{n} records carry no exact_prompt and no absolute path", not bad and n > 0, "; ".join(bad[:3]))

# T5 ---------------------------------------------------------------------------------------------------------------
pdir = HERE / "workspace/experiment_v3_main/prompts"
frozen = dict(re.findall(r'"(\w+\.txt)":\s+"([0-9a-f]{64})"', (HERE / "workspace/experiment_v3_main/code/v3_runner.py").read_text()))
bad = [k for k, v in frozen.items() if sha((pdir / k).read_bytes()) != v]
bad += [p.name for p in (HERE / "prompts/templates").glob("*.txt") if p.read_bytes() != (pdir / p.name).read_bytes()]
check("T5 prompt templates match the frozen prompt hashes; prompts/templates/ equals the workspace copies",
      not bad and len(frozen) == 6 and len(list((HERE / "prompts/templates").glob("*.txt"))) == len(list(pdir.glob("*.txt"))), "; ".join(bad))

# T6 ---------------------------------------------------------------------------------------------------------------
if a.medislate:
    rows = list(csv.DictReader(open(HERE / "dataset/DATASET_CHECKSUMS.csv")))
    bad = [r["release_path"] for r in rows if not (a.medislate / r["release_path"]).is_file()
           or sha((a.medislate / r["release_path"]).read_bytes()) != r["sha256"]]
    check(f"T6 dataset: all {len(rows)} image/transcript files of the 1,117 slides match their checksums", not bad and len(rows) == 2234, f"{len(bad)} mismatches")

# T7 ---------------------------------------------------------------------------------------------------------------
if a.full:
    assert a.medislate and a.records_from, "--full needs --medislate and --records-from"
    root = scratch() / "ws"
    materialize(root, a.medislate, records=True)
    ext = root / EXT
    for cohort in ("1062", "1117"):
        rc = subprocess.call([a.base_python, str(ext / "scripts/05_run_analyses.py"), cohort], cwd=ext, env=ENV, stdout=subprocess.DEVNULL)
        bad, n = [], 0
        refdir = HERE / "results" / f"cohort_{cohort}"
        for ref in sorted(refdir.rglob("*")):
            if ref.is_file():
                n += 1
                got = ext / "UPDATED_COMPUTATIONAL_RESULTS/_work" / cohort / ref.relative_to(refdir)
                if not got.is_file() or got.read_bytes().decode("utf-8").replace(str(root), "@@MILU_ROOT@@").replace(a.base_python, "@@BASE_PYTHON@@") != ref.read_bytes().decode("utf-8"):
                    bad.append(str(ref.relative_to(HERE)))
        check(f"T7 cohort {cohort}: analysis chain rc={rc}; {n - len(bad)}/{n} outputs re-derived from the released records equal results/ byte for byte",
              rc == 0 and not bad and n > 0, "; ".join(bad[:5]))

# T8 ---------------------------------------------------------------------------------------------------------------
root = scratch() / "ws_regen"
materialize(root, a.medislate or root.parent / "no_dataset", records=bool(a.records_from))
gen = root / EXT / "generation"
regen = [sys.executable, str(HERE / "tools/regenerate.py"), "--workdir", str(root / "experiment_v3_main")]
probs = []
mset = set(mpaths)
for kind in ("canary", "lecture20", "repeatability", "original1062"):
    for j in json.load(open(gen / f"regen_jobs_{kind}.json")):
        sel = sum(1 for _ in open(j["selection_manifest"])) - 1
        if sel * len(j["modes"]) * len(j["tasks"]) != j["n_expected"]:
            probs.append(f"{j['name']}: count")
        for r in j["reference"]:
            rel = "workspace/" + str(Path(r["path"]).relative_to(root))
            if rel not in mset:
                probs.append(f"{j['name']}: reference not in RECORDS_MANIFEST.csv: {rel}")
            if a.records_from and not Path(r["path"]).is_file():
                probs.append(f"{j['name']}: missing reference {r['path']}")
        if sum("@@OUT@@" in x for x in j["args"]) != 1:
            probs.append(f"{j['name']}: output placeholder")
ne = root.parent / "nonempty"; ne.mkdir(); (ne / "x").write_text("x")
run = lambda extra: subprocess.run(regen + extra, env=ENV, capture_output=True, text=True)
L20 = ["--jobs", str(gen / "regen_jobs_lecture20.json")]
r1 = run(L20 + ["--out-root", str(ne), "--only", "InternVL3-14B__p1_mm"])
r2 = run(L20 + ["--out-root", str(gen / "lecture20"), "--only", "InternVL3-14B__p1_mm", "--resume"])
v2dir = root.parent / "v2resume"; (v2dir / "InternVL3-14B__v2_full1062_P0_512").mkdir(parents=True)
r3 = run(["--jobs", str(gen / "regen_jobs_canary.json"), "--out-root", str(v2dir), "--only", "InternVL3-14B__v2_full1062_P0_512", "--resume"])
r5 = run(L20 + ["--out-root", str(root.parent / "new5"), "--only", "InternVL3-14B__p1_mm", "--no-reference", "--expect-identical"])
cases = [("non-empty output root", r1, "not empty"), ("overlap with reference records", r2, "overlaps reference"),
         ("resume of a v2 job", r3, "cannot continue v2"), ("--no-reference with --expect-identical", r5, "mutually exclusive")]
if not a.records_from:
    cases.append(("missing reference records", run(L20 + ["--out-root", str(root.parent / "new4"), "--only", "InternVL3-14B__p1_mm"]),
                  "reference records missing"))
for nm, r, want in cases:
    if r.returncode == 0 or want not in (r.stdout + r.stderr):
        probs.append(f"{nm} not refused (rc={r.returncode})")
# stand-in CPU job: exercises the complete --no-reference path of regenerate.py without a model
fk = root.parent / "standin"; fk.mkdir()
(fk / "sel.csv").write_text("lecture,slide_id\nLecture1,Slide1\nLecture2,Slide3\n")
(fk / "runner.py").write_text(
    "import json,sys,pathlib\nout=pathlib.Path(sys.argv[sys.argv.index('--out')+1]);out.mkdir(parents=True)\n"
    "print('already complete : 0 | to generate: 4')\n"
    "with open(out/'records.jsonl','w') as f:\n"
    " for l,s in (('Lecture1','Slide1'),('Lecture2','Slide3')):\n"
    "  for m in ('MM','TX'):\n"
    "   f.write(json.dumps({'lecture':l,'slide_id':s,'mode':m,'task':'concepts','raw_output':'{}',"
    "'json_parse_success':True,'schema_valid':True})+'\\n')\n")
json.dump([{"name": "standin", "model": "none", "condition": "standin", "runner": "v3", "python": sys.executable,
            "script": str(fk / "runner.py"), "args": ["--out", "@@OUT@@"], "selection_manifest": str(fk / "sel.csv"),
            "modes": ["MM", "TX"], "tasks": ["concepts"], "n_expected": 4, "gpu": 0,
            "reference": [{"path": str(fk / "refs/absent.jsonl")}]}], open(fk / "jobs.json", "w"))
r6 = subprocess.run([sys.executable, str(HERE / "tools/regenerate.py"), "--jobs", str(fk / "jobs.json"), "--out-root",
                     str(fk / "out"), "--workdir", str(fk), "--no-reference"], env=ENV, capture_output=True, text=True)
rep6 = json.load(open(fk / "out/REGEN_REPORT.json")) if (fk / "out/REGEN_REPORT.json").exists() else {}
if not (r6.returncode == 0 and rep6.get("ALL_PASS") and rep6.get("reference_comparison", "").startswith("not made")):
    probs.append(f"stand-in --no-reference job failed (rc={r6.returncode}) {r6.stdout[-300:]} {r6.stderr[-300:]}")
check("T8 regeneration safety: job files consistent and covered by RECORDS_MANIFEST.csv; non-empty root, reference "
      "overlap, v2 resume, missing references and --no-reference with --expect-identical are refused; stand-in "
      "--no-reference job passes", not probs, "; ".join(probs[:5]))

# T9 ---------------------------------------------------------------------------------------------------------------
if a.gpu_smoke:
    assert a.medislate and a.gemma_python and a.records_from, "--gpu-smoke needs --medislate, --gemma-python and --records-from"
    SMOKE = ["InternVL3-14B__v2_full1062_P0_512", "Gemma-4-31B__v2_full1062_P0_512", "InternVL3-14B__p1_mm", "Gemma-4-31B__p1_mm",
             "Qwen3-VL-32B-Instruct__qwen_S20260821_concepts512_MM", "Qwen3-VL-32B-Instruct__A_qwen_rel512_MM", "InternVL3-14B__final_P0_rel1024"]
    root = scratch() / "ws_gpu"
    materialize(root, a.medislate, a.gemma_python, records=True)
    out = root.parent / "regen_out"
    r = subprocess.run([sys.executable, str(HERE / "tools/regenerate.py"), "--jobs", str(root / EXT / "generation/regen_jobs_canary.json"),
                        "--out-root", str(out), "--workdir", str(root / "experiment_v3_main"), "--only", ",".join(SMOKE),
                        "--gpus", a.gpus, "--expect-identical"], env=ENV, capture_output=True, text=True)
    print(r.stdout[-3000:])
    rep = json.load(open(out / "REGEN_REPORT.json")) if (out / "REGEN_REPORT.json").exists() else {}
    check(f"T9 GPU smoke test: {rep.get('n_pass')}/{len(SMOKE)} runner jobs pass; raw outputs identical "
          f"{rep.get('raw_identical')}/{rep.get('records_compared')}, identical except redacted e-mail "
          f"{rep.get('identical_except_redacted_email')} (report: {out / 'REGEN_REPORT.json'})",
          r.returncode == 0 and rep.get("ALL_PASS") and rep.get("n_pass") == len(SMOKE), r.stderr[-500:])

fails = [x for x in results if not x[1]]
print(f"\n{len(results) - len(fails)}/{len(results)} tests passed")
sys.exit(1 if fails else 0)
