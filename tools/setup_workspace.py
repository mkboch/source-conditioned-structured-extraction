#!/usr/bin/env python3
"""Materialize the release workspace on your machine (outside the release directory).

    python3 tools/setup_workspace.py --medislate /path/to/MEDI-SLATE --root /abs/path/new_workspace \\
        [--base-python /path/to/python3] [--gemma-python /path/to/gemma-venv/python] [--skip-dataset-check] \\
        [--records-from /path/to/full_release]

1. Copies workspace/ to --root (which must be new or empty), replacing @@MILU_ROOT@@, @@BASE_PYTHON@@ and
   @@GEMMA_PYTHON@@ byte-exactly (CRLF files stay CRLF).
2. Links the dataset into the layout the frozen code expects:
       <root>/Lecture<N>                                  -> <medislate>/Lectures/Lecture <N>     (N != 20)
       <root>/MEDI_SLATE_PUBLISHED_LECTURE20/Lecture20     -> <medislate>/Lectures/Lecture 20
2b. With --records-from: copies the 303 generation-record files listed in RECORDS_MANIFEST.csv from a full
   reproducibility release (a directory with the same workspace/ layout), after checking each file's SHA-256
   against the manifest. The repository itself does not contain these records (docs/REPRODUCIBILITY.md).
3. Verifies every image/transcript of the 1,117 slides against dataset/DATASET_CHECKSUMS.csv.
4. The two shared runner files contain the root path in argparse defaults, so their SHA-256 depends on --root, and
   the frozen v3_runner refuses runners whose hash it does not know. The hash table in
   <root>/experiment_v3_main/code/v3_runner.py is updated to the materialized hashes; the mapping (frozen hash ->
   materialized hash) is written to <root>/SETUP_REPORT.json. That the release files equal the frozen originals
   after reversing the placeholders and folder names was verified when the release was built (RELEASE_BUILD_LOG.json).
The dataset is MEDI-SLATE at commit 30a7e5b0677e95421e4ff56d13ed9a75ac9e4008 (see dataset/DATASET.md).
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--medislate", required=True, type=Path, help="MEDI-SLATE checkout at commit 30a7e5b0 (dataset/DATASET.md)")
ap.add_argument("--root", required=True, type=Path)
ap.add_argument("--base-python", default=sys.executable)
ap.add_argument("--gemma-python", default="")
ap.add_argument("--skip-dataset-check", action="store_true")
ap.add_argument("--records-from", type=Path, help="full release directory holding the generation records")
a = ap.parse_args()
root = a.root.resolve()
if root.is_relative_to(HERE):
    raise SystemExit("--root must be outside the release directory")
if root.exists() and any(root.iterdir()):
    raise SystemExit(f"--root {root} exists and is not empty")
subs = [("@@GEMMA_PYTHON@@", a.gemma_python or "GEMMA_PYTHON_NOT_SET"), ("@@BASE_PYTHON@@", a.base_python), ("@@MILU_ROOT@@", str(root))]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

for src in (HERE / "workspace").rglob("*"):
    if src.is_dir():
        continue
    dst = root / src.relative_to(HERE / "workspace")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        t = src.read_bytes().decode("utf-8")
        for k, v in subs:
            t = t.replace(k, v)
        dst.write_bytes(t.encode("utf-8"))
    except UnicodeDecodeError:
        shutil.copy2(src, dst)

n_rec = 0
if a.records_from:
    src_root = a.records_from.resolve()
    bad_rec = []
    for r in csv.DictReader(open(HERE / "RECORDS_MANIFEST.csv")):
        src = src_root / r["release_path"]
        if not src.is_file() or sha(src) != r["release_sha256"]:
            bad_rec.append(r["release_path"]); continue
        dst = root / Path(r["release_path"]).relative_to("workspace")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        n_rec += 1
    if bad_rec:
        raise SystemExit(f"{len(bad_rec)} record files missing or not matching RECORDS_MANIFEST.csv, e.g. {bad_rec[:3]}")
    print(f"generation records copied and verified: {n_rec}")

med = a.medislate.resolve()
for n in range(1, 24):
    link = root / ("MEDI_SLATE_PUBLISHED_LECTURE20/Lecture20" if n == 20 else f"Lecture{n}")
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(med / "Lectures" / f"Lecture {n}", link)

bad = 0
if not a.skip_dataset_check:
    for r in csv.DictReader(open(HERE / "dataset/DATASET_CHECKSUMS.csv")):
        p = med / r["release_path"]
        if not p.is_file() or sha(p) != r["sha256"]:
            bad += 1
            print("DATASET MISMATCH:", r["release_path"])
    print("dataset files verified:", "ALL OK" if bad == 0 else f"{bad} MISMATCHES")

code = root / "experiment_v3_main/code"
v3 = code / "v3_runner.py"
t = v3.read_text()
report = {"generation_records_copied": n_rec, "dataset_mismatches": bad, "dataset_checked": not a.skip_dataset_check, "runner_hash_updates": {}}
for name, frozen in (("run_structured_extraction_v2.py", "98ed4423ab40a278827525c0c3f5cb5fcc1ef12bd404bc7589551aecd0a564dc"),
                     ("run_structured_extraction_gemma4_v2.py", "b74de19b32d2a801838b9261017b283a8f6ad7c2f6ab70bfbed13cacf11d26ab")):
    new = sha(code / name)
    assert t.count(frozen) == 1
    t = t.replace(frozen, new)
    report["runner_hash_updates"][name] = {"frozen": frozen, "materialized": new}
v3.write_text(t)
json.dump(report, open(root / "SETUP_REPORT.json", "w"), indent=1)
print("workspace ready at", root)
sys.exit(1 if bad else 0)
