"""Re-run the frozen analysis chain on one cohort: python3 05_run_analyses.py {1062|1117}.

The original scripts are COPIED (never edited in place) into
UPDATED_COMPUTATIONAL_RESULTS/_work/<cohort>/<package>/scripts/ and only these textual redirections are applied
(each must match exactly once or the run aborts):
  * the rlib import is preceded by `import xshim` (cohort shim; see analysis_harness/xshim.py);
  * cross-package reads of DERIVED outputs (graph-query CSVs, CORE/EXPERIMENT recounts) point to the same
    cohort's _work tree instead of the stored 1,062 packages;
  * cclib's transcript folder lookup goes through xshim.texts_dir (Lecture 20 transcripts are read from the
    verified MEDI-SLATE download).
Run order follows the dependency chain: s11 -> s20 -> 04 -> 07 -> 11 -> 12 -> 13 -> 14 -> 15.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

AV = Path("@@MILU_ROOT@@")
PKG = Path(__file__).resolve().parents[1]
cohort = sys.argv[1]
WORK = PKG / "UPDATED_COMPUTATIONAL_RESULTS/_work" / cohort
HARNESS = PKG / "scripts/analysis_harness"
SHIM = f'sys.path.insert(0, "{HARNESS}"); import xshim  # cohort shim\n'
RLIB_LINE = 'sys.path.insert(0, "@@MILU_ROOT@@/analysis_recovery_2026_11/scripts")'

PLAN = [  # (package, script, [(old, new), ...])
    ("analysis_recovery_2026_11", "s11_graph_query_consistency.py",
     [("sys.path.insert(0, str(Path(__file__).parent))", f'sys.path.insert(0, "{HARNESS}"); import xshim\nsys.path.insert(0, str(Path(__file__).parent))')]),
    ("analysis_recovery_2026_11", "s20_graph_query_per_query.py",
     [("import itertools\n", f"import itertools\nimport sys as _s; _s.path.insert(0, \"{HARNESS}\"); import xshim\n")]),
    ("publication_evidence", "04_verify_experiments.py",
     [(RLIB_LINE, SHIM + RLIB_LINE),
      ('RR / "outputs/graph_query_per_query.csv"', 'xshim.RR_OUT / "graph_query_per_query.csv"'),
      ('RR / "outputs/graph_query_consistency.csv"', 'xshim.RR_OUT / "graph_query_consistency.csv"')]),
    ("publication_evidence", "07_recount_core_comparisons.py", [(RLIB_LINE, SHIM + RLIB_LINE)]),
    ("computational_evidence", "cclib.py",
     [(RLIB_LINE, SHIM + RLIB_LINE), ('(AV / lec / "Texts")', "xshim.texts_dir(AV, lec)")]),
    ("computational_evidence", "11_factor_sensitivity.py",
     [('C.AV / "analysis_recovery_2026_11/outputs/graph_query_consistency.csv"', 'C.xshim.RR_OUT / "graph_query_consistency.csv"')]),
    ("computational_evidence", "12_normalization_robustness.py",
     [('C.AV / "publication_evidence/results/CORE_RECOUNT.json"', 'C.xshim.PUB_RES / "CORE_RECOUNT.json"')]),
    ("computational_evidence", "13_primary_comparator.py", []),
    ("computational_evidence", "14_manuscript_claim_map.py",
     [('P = C.AV / "publication_evidence/results"', "P = C.xshim.PUB_RES")]),
    ("manuscript_checks", "15_comparator_eligibility_check.py",
     [('"@@MILU_ROOT@@/computational_evidence/scripts"', f'"{WORK}/computational_evidence/scripts"')]),
]

# Label-only substitutions applied to the 1,117 copies (they change text labels, never a computation; each must occur
# exactly the stated number of times). The 1,062 copies keep the original labels so that run stays byte-identical to
# the stored outputs. "full1062" is a cohort LABEL in 11_factor_sensitivity.py (also compared with itself on line 68,
# so the logic is unchanged); "full1062" inside record PATHS (run-directory names) is provenance and is not touched.
# "subset100" there denotes the Human-100 manifest (C.H100), not Pilot-100.
LABELS_1117 = {
    "11_factor_sensitivity.py": [('"full1062"', '"full1117"', 13),
                                 ("T0.7 has 3 seeds on 1,062; T1.0 has 2 seeds on 100", "T0.7 has 3 seeds on 1,117; T1.0 has 2 seeds on Human-100", 1),
                                 ('"subset100"', '"Human-100"', 5)],
}

if WORK.exists():
    shutil.rmtree(WORK)
for pkg, script, subs in PLAN:
    src = AV / pkg / "scripts" / script
    dst = WORK / pkg / "scripts" / script
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = src.read_text()
    for old, new in subs:
        assert text.count(old) == 1, f"{script}: expected exactly one occurrence of {old!r}, found {text.count(old)}"
        text = text.replace(old, new)
    if cohort == "1117":
        for old, new, n in LABELS_1117.get(script, []):
            assert text.count(old) == n, f"{script}: expected {n} occurrences of {old!r}, found {text.count(old)}"
            text = text.replace(old, new)
    dst.write_text(text)
# 04 writes ../derived, 07 ../results; 14 expects EXPERIMENT_RECOUNT next to CORE_RECOUNT (results/)
(WORK / "publication_evidence/derived").mkdir(parents=True, exist_ok=True)
for d in ("results", "logs"):
    (WORK / "computational_evidence" / d).mkdir(parents=True, exist_ok=True)
(WORK / "manuscript_checks/logs").mkdir(parents=True, exist_ok=True)

env = dict(os.environ, XCOHORT=cohort, XWORK=str(WORK), PYTHONDONTWRITEBYTECODE="1")
PY = "@@BASE_PYTHON@@"
for pkg, script, _ in PLAN:
    if script == "cclib.py":
        continue
    d = WORK / pkg / "scripts"
    log = WORK / pkg / f"stdout_{script.replace('.py', '')}.txt"
    print(f"[{cohort}] {pkg}/{script}", flush=True)
    with open(log, "w") as fh:
        rc = subprocess.call([PY, str(d / script)], cwd=d, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(open(log).read()[-3000:])
        raise SystemExit(f"{script} failed rc={rc}")
    if script == "04_verify_experiments.py":  # 14 reads EXPERIMENT_RECOUNT.json from PUB results (as in the stored package)
        (WORK / pkg / "results").mkdir(exist_ok=True)
        shutil.copy(WORK / pkg / "derived/EXPERIMENT_RECOUNT.json", WORK / pkg / "results/EXPERIMENT_RECOUNT.json")
print("DONE", cohort)
