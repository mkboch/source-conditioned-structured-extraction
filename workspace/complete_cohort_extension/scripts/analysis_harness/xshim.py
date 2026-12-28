"""Cohort shim for re-running the FROZEN analysis scripts on the 1,062- or 1,117-slide cohort.

Imported by the analysis-script copies BEFORE they import rlib. Environment variable XCOHORT selects:
  1062  -> nothing is patched except the output directory (validates that the copies reproduce the stored outputs);
  1117  -> rlib.UNIVERSE / LECTURES / LEC_IDX / MANIFEST come from EXPANDED_MANIFEST.csv (23 lectures), and
           read_jsonl(<original 1,062 records file>) returns the original records followed by the Lecture 20
           records generated for exactly that condition (in memory only; no stored file is concatenated or edited).

The metric, validity rule, item-set rule and bootstrap (seed 20260821, B = 10,000) are untouched. The lecture-cluster
bootstrap frame is chosen PER STATISTIC (see "bootstrap sampling frame" below): 23 lectures for statistics that
include Lecture 20 items (complete-cohort analyses), the original 22-lecture frame and weight matrix for statistics
whose items all come from the 1,062-slide cohort (fixed-subset / bounded experiments). (Revision 2026-12-21: the
first 1,117 run applied 23 clusters globally, which also moved the intervals of fixed-subset experiments.)
"""
import json
import os
import sys
from pathlib import Path

PKG = Path("@@MILU_ROOT@@/complete_cohort_extension")
COHORT = os.environ["XCOHORT"]
assert COHORT in ("1062", "1117")
WORK = Path(os.environ["XWORK"])                     # .../_work/<cohort>
RR_OUT = WORK / "analysis_recovery_2026_11/outputs"
PUB_RES = WORK / "publication_evidence/results"
L20_TEXTS = Path("@@MILU_ROOT@@/MEDI_SLATE_PUBLISHED_LECTURE20/Lecture20/Texts")

sys.dont_write_bytecode = True
if os.environ.get("XTRACE"):  # optional: record every file opened for reading (used to build the release input list)
    _trace = open(os.environ["XTRACE"], "a")

    def _hook(event, args):
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
            if "w" not in mode and "a" not in mode and "x" not in mode:
                _trace.write(os.fsdecode(args[0]) + "\n"); _trace.flush()
    sys.addaudithook(_hook)
sys.path.insert(0, "@@MILU_ROOT@@/analysis_recovery_2026_11/scripts")
import rlib  # noqa: E402
import v3_metrics as VM  # noqa: E402

rlib.OUT = RR_OUT
RR_OUT.mkdir(parents=True, exist_ok=True)
MERGE_LOG = {}

# ---------------------------------------------------------------- bootstrap sampling frame (per statistic)
# The frozen code draws ONE lecture-cluster weight matrix per script with k = len(rlib.LECTURES). Setting LECTURES to
# 23 would silently move every fixed-subset experiment (no Lecture 20 items) onto a 23-cluster frame with different
# random draws. The rule applied here instead:
#   * a statistic whose items include a Lecture 20 slide (complete-cohort analysis) -> 23-lecture frame
#     (weights = boot_weights(seed, B, k=23));
#   * a statistic whose items are all from the original 1,062-slide cohort (fixed-subset / bounded experiments,
#     and nothing else in the 1,117 run) -> the ORIGINAL 22-lecture frame, with exactly the weight matrix the
#     original analysis drew (boot_weights(seed, B, k=22)), so these intervals equal the 1,062-run intervals.
# Bootstrap results carry their frame; combining a 22-frame and a 23-frame bootstrap in one statistic raises
# FrameMixError instead of passing silently. Explicit-k calls (leave-one-lecture-out refits) pass through unchanged.
# Every call is logged to <work>/_bootstrap_frames/<script>.json (script, caller line, frame, n items, n lectures).
import atexit  # noqa: E402
import inspect  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402

L22 = list(rlib.LECTURES)  # frame of the 1,062-slide manifest (before any cohort patch)
assert len(L22) == 22
L22_SET = set(L22)
_ORIG_BW, _ORIG_BM, _ORIG_LS = rlib.boot_weights, rlib.boot_mean, rlib.lec_sums
FRAME_LOG = Counter()


class FrameMixError(RuntimeError):
    pass


def _caller():
    for fr in inspect.stack()[2:]:
        if not fr.filename.endswith(("xshim.py", "rlib.py")):
            return f"{Path(fr.filename).name}:{fr.lineno}:{fr.function}"
    return "?"


class FramedWeights(np.ndarray):
    """23-frame weight matrix that also carries the original 22-frame matrix; arithmetic on it yields plain arrays."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        inputs = [np.asarray(x) if isinstance(x, FramedWeights) else x for x in inputs]
        return getattr(ufunc, method)(*inputs, **kw)

    def __getitem__(self, item):
        return np.asarray(self)[item]


class FramedStat(np.ndarray):
    """Bootstrap replicate vector tagged with its sampling frame."""

    def __array_finalize__(self, obj):
        self.frame = getattr(obj, "frame", None)

    @staticmethod
    def _frames(objs, acc):
        for x in objs:
            if isinstance(x, FramedStat) and x.frame is not None:
                acc.add(x.frame)
            elif isinstance(x, (list, tuple)):
                FramedStat._frames(x, acc)
        return acc

    @staticmethod
    def _plain(x):
        if isinstance(x, FramedStat):
            return np.asarray(x)
        if isinstance(x, (list, tuple)):
            return type(x)(FramedStat._plain(y) for y in x)
        return x

    def __array_ufunc__(self, ufunc, method, *inputs, **kw):
        fr = self._frames(inputs, set())
        if len(fr) > 1:
            raise FrameMixError(f"{ufunc.__name__} combines bootstrap frames {sorted(fr)} at {_caller()}")
        res = getattr(ufunc, method)(*[self._plain(x) for x in inputs], **{k: self._plain(v) for k, v in kw.items()})
        if method == "__call__" and isinstance(res, np.ndarray) and res.ndim > 0:
            res = res.view(FramedStat); res.frame = next(iter(fr), None)
        return res

    def __array_function__(self, func, types, args, kwargs):
        fr = self._frames(list(args) + list(kwargs.values()), set())
        if len(fr) > 1:
            raise FrameMixError(f"{func.__name__} combines bootstrap frames {sorted(fr)} at {_caller()}")
        return func(*self._plain(tuple(args)), **{k: self._plain(v) for k, v in kwargs.items()})


def boot_weights(seed: int = rlib.SEED, B: int = rlib.NBOOT, k: int | None = None):
    if k is not None:  # explicit cluster count (leave-one-lecture-out refits): unchanged
        FRAME_LOG[(_caller(), f"explicit k={k} (leave-one-lecture-out refit)")] += 1
        return _ORIG_BW(seed=seed, B=B, k=k)
    if COHORT == "1062":
        return _ORIG_BW(seed=seed, B=B)
    W = _ORIG_BW(seed=seed, B=B, k=len(rlib.LECTURES)).view(FramedWeights)
    W.w22 = _ORIG_BW(seed=seed, B=B, k=22)
    return W


def boot_mean(m: dict, Wm):
    lecs = {k[0] for k in m}
    if not isinstance(Wm, FramedWeights):  # 1,062 run (or an explicit matrix): original behaviour
        FRAME_LOG[(_caller(), f"{Wm.shape[1]}-lecture frame" + (" (original 1,062 frame)" if COHORT == "1062" else ""), )] += 1
        return _ORIG_BM(m, Wm)
    if not m:  # empty item set: all-NaN replicates under either frame; compatible with both
        FRAME_LOG[(_caller(), "empty item set (no frame)")] += 1
        res, frame = _ORIG_BM(m, np.asarray(Wm)), None
    elif lecs - L22_SET:
        FRAME_LOG[(_caller(), "23-lecture frame (complete 1,117-slide cohort)")] += 1
        res, frame = _ORIG_BM(m, np.asarray(Wm)), 23
    else:
        FRAME_LOG[(_caller(), "22-lecture frame (original; items from the 1,062-slide cohort only)")] += 1
        S, N = _ORIG_LS(m, lectures=L22)
        num, den = Wm.w22 @ S, Wm.w22 @ N
        with np.errstate(invalid="ignore", divide="ignore"):
            res, frame = num / den, 22
    out = np.asarray(res).view(FramedStat); out.frame = frame
    return out


rlib.boot_weights, rlib.boot_mean = boot_weights, boot_mean


@atexit.register
def _write_frame_log():
    d = WORK / "_bootstrap_frames"
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"caller": c, "frame": f, "n_calls": n} for (c, f), n in sorted(FRAME_LOG.items())]
    json.dump({"cohort": COHORT, "script": Path(sys.argv[0]).name, "calls": rows},
              open(d / f"{Path(sys.argv[0]).stem}.json", "w"), indent=1)


if COHORT == "1117":
    EXP = PKG / "EXPANDED_MANIFEST.csv"
    rlib.MANIFEST = EXP
    rlib.UNIVERSE = VM.read_manifest_keys(EXP)
    rlib.LECTURES = sorted({k[0] for k in rlib.UNIVERSE})
    rlib.LEC_IDX = {l: i for i, l in enumerate(rlib.LECTURES)}
    assert len(rlib.UNIVERSE) == 1117 and len(rlib.LECTURES) == 23

    # original records file -> [(Lecture 20 records file, task filter)]
    MAP = {}
    jobs = json.load(open(PKG / "generation/jobs_lecture20.json"))
    by_cond = {(j["model"], j["condition"]): j["records_path"] for j in jobs}
    for j in jobs:
        if j["runner"] == "v2":  # experiment_v2 full1062 file: P0 concepts 512 AND relations 512
            MAP.setdefault(j["original_records"], []).append((j["records_path"], None))
        else:
            MAP.setdefault(j["original_records"], []).append((j["records_path"], None))
    fts = Path("@@MILU_ROOT@@/experiment_v3_main/results/final_task_specific/merged")
    for m in ("InternVL3-14B", "Gemma-4-31B"):   # merged = P0 concepts (experiment_v2) + P0 relations 1,024 (stage B)
        MAP[str(fts / f"{m}.jsonl")] = [(by_cond[(m, "v2_full1062_P0_512")], "concepts"), (by_cond[(m, "final_P0_rel1024")], "triples")]
    q = "Qwen3-VL-32B-Instruct"
    MAP[str(fts / f"{q}.jsonl")] = [(by_cond[(q, "final_P0_con512")], "concepts"), (by_cond[(q, "final_P0_rel1024")], "triples")]

    _orig_read = VM.read_jsonl

    def read_jsonl(path):
        rows = _orig_read(path)
        for lp, task in MAP.get(str(Path(path)), []):
            add = [r for r in _orig_read(lp) if task is None or r["task"] == task]
            assert add, f"no Lecture 20 records for {path} <- {lp}"
            assert all(r["lecture"] == "Lecture20" for r in add)
            rows = rows + add
            MERGE_LOG.setdefault(str(path), []).append((lp, task, len(add)))
        return rows

    VM.read_jsonl = read_jsonl
    rlib.read_jsonl = read_jsonl


def texts_dir(av, lec):
    """Transcript folder of a lecture (Lecture 20 comes from the verified MEDI-SLATE download)."""
    return L20_TEXTS if lec == "Lecture20" else av / lec / "Texts"
