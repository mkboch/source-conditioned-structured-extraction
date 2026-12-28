"""Scripted check that the 1,062-cohort re-run reproduces the stored analysis outputs byte for byte.

Every file written by `05_run_analyses.py 1062` (except stdout captures, the bootstrap-frame call logs and the script
copies) is mapped to the stored file at the same path below the study root and compared byte for byte.
One output has no stored counterpart at that path: publication_evidence/derived/EXPERIMENT_RECOUNT.json is
the intermediate that 05_run_analyses.py copies to results/EXPERIMENT_RECOUNT.json (as in the stored package); it is
compared with that copy instead.

This replaces the earlier ad-hoc counts "22/22" (STATUS.md) and "24/24" (FINAL_AUDIT.md) of the previous package,
whose file lists were not saved and cannot be reconstructed.
Writes logs/12_reproduction_1062.csv and prints the summary.
"""
import csv
import filecmp
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
W = PKG / "UPDATED_COMPUTATIONAL_RESULTS/_work/1062"
rows = []
for p in sorted(W.rglob("*")):
    rel = p.relative_to(W)
    if not p.is_file() or "scripts" in rel.parts or p.name.startswith("stdout_") or rel.parts[0] == "_bootstrap_frames":
        continue
    stored = AV / rel
    note = ""
    if str(rel) == "publication_evidence/derived/EXPERIMENT_RECOUNT.json":
        stored = W / "publication_evidence/results/EXPERIMENT_RECOUNT.json"
        note = "intermediate; compared with its results/ copy (whose stored counterpart is checked in its own row)"
    rows.append({"output": str(rel), "stored_counterpart": str(stored.relative_to(AV)) if stored.is_relative_to(AV) else str(stored),
                 "exists": stored.is_file(), "byte_identical": stored.is_file() and filecmp.cmp(p, stored, shallow=False), "note": note})
with open(PKG / "logs/12_reproduction_1062.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
direct = [r for r in rows if not r["note"]]
print(f"outputs: {len(rows)}; with a stored counterpart at the same path: {len(direct)}, byte-identical "
      f"{sum(r['byte_identical'] for r in direct)}/{len(direct)}; intermediate copy identical: "
      f"{all(r['byte_identical'] for r in rows if r['note'])}")
raise SystemExit(0 if all(r["byte_identical"] for r in rows) else 1)
