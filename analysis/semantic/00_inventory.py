#!/usr/bin/env python3
"""Input inventory (descriptive counts only; no semantic computation).

Lists every generation-record file the semantic analysis reads, with its record counts, and per condition the
number of slides, valid records and valid-empty records in the 1,117-slide cohort (Human-100 for the T1.0 runs).
The condition registry is the one of scripts 13 (P0, three sources) and 11 (matched factors) of
workspace/computational_evidence/scripts. Writes analysis/semantic/INPUT_INVENTORY.csv and INPUT_FILES.csv.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

C = S.harness()
VM = C.xshim.VM
conds = S.conditions(C)
rel = S.rel

rows = []
for an, m, t, lab, coh, idx, p in conds:
    keys = [k for k in (C.UNIVERSE if coh == "1117" else C.H100) if k in idx]
    val = [k for k in keys if C.is_valid(idx[k])]
    emp = [k for k in val if not C.item_set(t, idx[k]["parsed_output"])]
    rows.append({"analysis": an, "model": m, "task": C.TL[t], "condition": lab, "cohort": coh, "records_file": rel(p),
                 "n_slides_with_record": len(keys), "n_lecture20": sum(k[0] == "Lecture20" for k in keys),
                 "n_valid": len(val), "n_invalid": len(keys) - len(val), "n_valid_empty": len(emp)})
C.write_csv(S.HERE / "INPUT_INVENTORY.csv", rows)

read = C.xshim._orig_read  # the unpatched reader: counts the lines of each file on disk
files = {}
for an, m, t, lab, coh, idx, p in conds:
    files[rel(p)] = "records file" + (" (the cohort harness appends its Lecture 20 records in memory)"
                                      if str(Path(p)) in C.xshim.MERGE_LOG else "")
for path, adds in C.xshim.MERGE_LOG.items():
    for lp, task, n in adds:
        files[rel(lp)] = "Lecture 20 records" + (f" (only task {task} used)" if task else "")
out = [{"records_file": f, "role": r, "n_records_in_file": len(read(S.WS / f))} for f, r in sorted(files.items())]
C.write_csv(S.HERE / "INPUT_FILES.csv", out)
print(len(rows), "conditions;", len(out), "files;", sum(o["n_records_in_file"] for o in out), "records")
