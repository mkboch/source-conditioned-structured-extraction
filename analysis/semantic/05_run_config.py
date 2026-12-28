#!/usr/bin/env python3
"""Run script 13 (and optionally 11) of the published analysis for one matching configuration, as the published 1,117
run ran them (ANALYSIS_PLAN.md sections 1, 5 and 7).

    python3 05_run_config.py NAME --matcher {exact,semantic} --items {N0,E1,N0c,primary,variant}
                             [--enc mpnet|bge --pct p95|p99|p999] [--scripts 13,11] [--near]

* Copies of cclib.py, 13_primary_comparator.py and 11_factor_sensitivity.py are prepared from the materialized
  workspace with the text redirections and the 1,117 label substitutions of 05_run_analyses.py (its PLAN and
  LABELS_1117 are read from that file by executing only its definitions, not retyped).
* Each script runs in its own process with XCOHORT=1117 (the cohort harness), from its own folder, as in 05.
* Before the script runs, cclib.jacc is replaced by the matching function (semlib), and cclib.set_index is given the
  item-set arguments of the configuration (the same arguments the published normalization variants use). Nothing else
  is changed.
* Outputs (results/ and logs/ of the copies, and the bootstrap-frame log) are copied to analysis/semantic/runs/NAME/.
"""
import argparse
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import semlib as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--matcher", choices=["exact", "semantic"], required=True)
ap.add_argument("--items", choices=["N0", "E1", "N0c", "primary", "variant"], required=True)
ap.add_argument("--enc", choices=list(S.ENCODERS))
ap.add_argument("--pct", choices=list(S.PERCENTILES))
ap.add_argument("--scripts", default="13")
ap.add_argument("--near", action="store_true", help="collect near-threshold pairs (primary configuration)")
ap.add_argument("--child", help=argparse.SUPPRESS)
a = ap.parse_args()
RUN = S.WORK / "runs" / a.name          # private: script copies, harness work directory
OUT = S.HERE / "runs" / a.name          # committed: aggregate outputs
SCRIPTS = {"13": "13_primary_comparator.py", "11": "11_factor_sensitivity.py"}


def item_args(C, task):
    """(f, term_only) for cclib.set_index: N0 frozen; E1 term only; N0c component-wise frozen."""
    name = a.items if a.items in ("N0", "E1", "N0c") else S.ITEM_TEXT[(task, a.items)]
    if task == "triples" and name == "E1":
        name = "N0"  # E1 is a concept endpoint; with --items E1 relations keep the published N0 sets (as in script 12)
    return {"N0": (None, False), "E1": (None, True), "N0c": (C.frozen_text, False)}[name]


def prepare():
    """Script copies exactly as 05_run_analyses.py prepares them for cohort 1117."""
    src05 = S.WS / "complete_cohort_extension/scripts/05_run_analyses.py"
    text = src05.read_text()
    g = {"__file__": str(src05), "__name__": "prepare05"}
    argv, sys.argv = sys.argv, [str(src05), "1117"]
    exec(compile(text.split("if WORK.exists():")[0], str(src05), "exec"), g)
    sys.argv = argv
    plan = {script: (pkg, subs) for pkg, script, subs in g["PLAN"]}
    d = RUN / "computational_evidence/scripts"
    d.mkdir(parents=True, exist_ok=True)
    for script in ("cclib.py", *SCRIPTS.values()):
        pkg, subs = plan[script]
        t = (S.WS / pkg / "scripts" / script).read_text()
        for old, new in subs:
            assert t.count(old) == 1, (script, old)
            t = t.replace(old, new)
        for old, new, n in g["LABELS_1117"].get(script, []):
            assert t.count(old) == n, (script, old)
            t = t.replace(old, new)
        (d / script).write_text(t)
    for sub in ("results", "logs"):
        (RUN / "computational_evidence" / sub).mkdir(parents=True, exist_ok=True)
    rr = RUN / "analysis_recovery_2026_11/outputs"
    rr.mkdir(parents=True, exist_ok=True)
    shutil.copy(S.HERE.parents[1] / "results/cohort_1117/analysis_recovery_2026_11/outputs/graph_query_consistency.csv", rr)
    return d


def child(script):
    d = RUN / "computational_evidence/scripts"
    os.environ.update(XCOHORT="1117", XWORK=str(RUN), PYTHONDONTWRITEBYTECODE="1")
    os.chdir(d)
    sys.path.insert(0, str(d))
    sys.argv = [str(d / script)]
    import cclib as C  # the prepared copy (it imports the cohort harness first)
    assert len(C.UNIVERSE) == 1117 and len(C.LECTURES) == 23
    orig_set_index = C.set_index
    used = {"set_index_calls": 0}

    def set_index(idx, task, f=None, term_only=False):
        assert f is None and not term_only, "scripts 13 and 11 call set_index with its defaults"
        used["set_index_calls"] += 1
        return orig_set_index(idx, task, *item_args(C, task))

    C.set_index = set_index
    near = {}
    if a.matcher == "exact":
        matcher = S.exact_jacc
    else:
        E = S.Emb(a.enc)
        tau = S.thresholds(a.enc, a.pct)
        per_task = {}
        for t in C.TASKS:
            text = a.items if a.items in ("primary", "variant") else "primary"
            rec = None
            if a.near:
                near[t] = {"above": {}, "below": {}}
                rec = make_recorder(near[t], t, text)
            per_task[t] = S.SemanticMatcher(E, t, text, tau[t], S.ITEM_TEXT[(t, text)], record=rec)
        matcher = Dispatch(per_task)
    S.install(C, matcher)
    t0 = time.time()
    runpy.run_path(str(d / script), run_name="__main__")
    info = {"script": script, "matcher": a.matcher, "items": a.items, "encoder": a.enc, "percentile": a.pct,
            "tau": S.thresholds(a.enc, a.pct) if a.matcher == "semantic" else None, "raw_dot": S.RAW_DOT,
            "seconds": round(time.time() - t0, 1), **used,
            "jacc_calls": getattr(matcher, "calls", None) if a.matcher == "semantic" else None}
    (RUN / f"run_info_{script.replace('.py', '')}.json").write_text(json.dumps(info, indent=1))
    if a.near:
        (RUN / "near_threshold_raw.json").write_text(json.dumps(
            {t: {k: [[*p, v] for p, v in near[t][k].items()] for k in near[t]} for t in near}))


class Dispatch:
    """Routes each set comparison to the matcher of its task. The task is read from the key format of the item set:
    relation keys (N0c) have two '|' separators, concept keys one (N0c) or none (E1)."""

    def __init__(self, per_task):
        self.m = per_task

    @property
    def calls(self):
        return {t: m.calls for t, m in self.m.items()}

    def __call__(self, x, y):
        k = next(iter(x or y), None)
        if k is None:
            return None
        return self.m["triples" if k.count("|") == 2 else "concepts"](x, y)


def make_recorder(store, task, text):
    """Near-threshold collection (ANALYSIS_PLAN.md 6d): matched pairs (similarity >= tau) and, for every item left
    unmatched, its most similar item in the other set when that similarity is < tau. Keyed by the string pair."""
    import numpy as np

    def label(A, i):
        return S.texts_for_key(task, S.ITEM_TEXT[(task, text)], A[i])["item"]

    def rec(A, B, sim, allowed, r, c):
        ok = allowed[r, c] if len(r) else np.array([], bool)
        for i, j in zip(r[ok], c[ok]):
            key = (label(A, i), label(B, j))
            store["above"][key] = float(sim[i, j])
        mr, mc = set(r[ok].tolist()), set(c[ok].tolist())
        for i in range(len(A)):
            if i not in mr:
                j = int(np.argmax(sim[i]))
                if sim[i, j] < S.thresholds_cache[task]:
                    store["below"][(label(A, i), label(B, j))] = float(sim[i, j])
        for j in range(len(B)):
            if j not in mc:
                i = int(np.argmax(sim[:, j]))
                if sim[i, j] < S.thresholds_cache[task]:
                    store["below"][(label(A, i), label(B, j))] = float(sim[i, j])
    return rec


if a.child:
    if a.near:
        S.thresholds_cache = {t: S.thresholds(a.enc, a.pct)[t]["item"] for t in ("concepts", "triples")}
    child(a.child)
    sys.exit(0)

assert a.matcher == "exact" or (a.enc and a.pct)
if RUN.exists():
    shutil.rmtree(RUN)
prepare()
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)
for k in a.scripts.split(","):
    script = SCRIPTS[k]
    cmd = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--child", script]
    with open(RUN / f"stdout_{script.replace('.py', '')}.txt", "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
    if rc:
        print(open(RUN / f"stdout_{script.replace('.py', '')}.txt").read()[-3000:])
        raise SystemExit(f"{script} failed rc={rc}")
for sub in ("results", "logs"):
    for f in sorted((RUN / "computational_evidence" / sub).glob("*")):
        (OUT / sub).mkdir(exist_ok=True)
        shutil.copy(f, OUT / sub / f.name)
for f in sorted(RUN.glob("run_info_*.json")) + sorted((RUN / "_bootstrap_frames").glob("*.json")):
    shutil.copy(f, OUT / (f.name if f.parent == RUN else f"bootstrap_frames_{f.name}"))
print("done", a.name, [p.name for p in sorted(OUT.rglob("*")) if p.is_file()])
