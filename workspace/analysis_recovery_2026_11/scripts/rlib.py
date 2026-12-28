"""Analysis-recovery shared library.

READ-ONLY access to the frozen study. Nothing here writes outside the recovery workspace.
The item-set construction / normalisation / validity rule are imported from the FROZEN
`experiment_v3_main/code/v3_metrics.py` so that every recomputation uses the identical metric.
"""
from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

AV = Path("@@MILU_ROOT@@")
V3 = AV / "experiment_v3_main"
V2 = AV / "experiment_v2"
W = AV / "analysis_recovery_2026_11"
OUT = W / "outputs"

sys.path.insert(0, str(V3 / "code"))
import v3_metrics as VM  # noqa: E402  (frozen module, imported not modified)

item_set = VM.item_set
is_valid = VM.is_valid
jacc = VM._jaccard
read_jsonl = VM.read_jsonl

MANIFEST = V3 / "manifests/milu1062_manifest.csv"
UNIVERSE = VM.read_manifest_keys(MANIFEST)
LECTURES = sorted({k[0] for k in UNIVERSE})
LEC_IDX = {l: i for i, l in enumerate(LECTURES)}
MODELS = ["InternVL3-14B", "Gemma-4-31B", "Qwen3-VL-32B-Instruct"]
SHORT = {"InternVL3-14B": "I", "Gemma-4-31B": "G", "Qwen3-VL-32B-Instruct": "Q"}
TASKS = ["concepts", "triples"]
TL = {"concepts": "concepts", "triples": "relations"}
SOURCES = ["MM", "TX", "IMG"]
SOURCE_PAIRS = [("MM", "TX"), ("MM", "IMG"), ("TX", "IMG")]
SEED = 20260821  # frozen analysis seed
NBOOT = 10000

R = V3 / "results"
FTS = R / "final_task_specific"
QAX = R / "qwen_axis_completion_20260903"

# ---------------------------------------------------------------- condition registry
# (model, task) -> {condition label -> (path, mode filter)}; all MM unless noted.
def cond_paths():
    m = {}
    for mod, d2, d4, dC, dD in [
        ("InternVL3-14B", "internvl3_14b_p", "internvl3_14b_seed", "stageC_internvl3_14b_P", "stageD_internvl3_14b_seed"),
        ("Gemma-4-31B", "gemma4_31b_p", "gemma4_31b_seed", "stageC_gemma4_31b_P", "stageD_gemma4_31b_seed"),
    ]:
        merged = FTS / "merged" / f"{mod}.jsonl"
        m[(mod, "concepts")] = {
            "P0": merged,
            "P1": R / "stage2_full1062" / f"{d2}1_MM" / "records.jsonl",
            "P2": R / "stage2_full1062" / f"{d2}2_MM" / "records.jsonl",
            "S1": R / "stage4_full1062" / f"{d4}20260821_MM" / "records.jsonl",
            "S2": R / "stage4_full1062" / f"{d4}20260822_MM" / "records.jsonl",
            "S3": R / "stage4_full1062" / f"{d4}20260823_MM" / "records.jsonl",
        }
        m[(mod, "triples")] = {
            "P0": merged,
            "P1": FTS / f"{dC}1_relations1024_MM" / "records.jsonl",
            "P2": FTS / f"{dC}2_relations1024_MM" / "records.jsonl",
            "S1": FTS / f"{dD}20260821_relations1024_MM" / "records.jsonl",
            "S2": FTS / f"{dD}20260822_relations1024_MM" / "records.jsonl",
            "S3": FTS / f"{dD}20260823_relations1024_MM" / "records.jsonl",
        }
    q = "Qwen3-VL-32B-Instruct"
    for task, suf in [("concepts", "concepts512_MM"), ("triples", "relations1024_MM")]:
        m[(q, task)] = {
            "P0": FTS / "merged" / f"{q}.jsonl",
            "P0rep": QAX / f"qwen_P0_repeat_{suf}" / "records.jsonl",
            "P1": QAX / f"qwen_P1_{suf}" / "records.jsonl",
            "P2": QAX / f"qwen_P2_{suf}" / "records.jsonl",
            "S1": QAX / f"qwen_S20260821_{suf}" / "records.jsonl",
            "S2": QAX / f"qwen_S20260822_{suf}" / "records.jsonl",
            "S3": QAX / f"qwen_S20260823_{suf}" / "records.jsonl",
        }
    return m


_CACHE: dict = {}


def load_index(path: Path, mode: str, task: str) -> dict:
    key = (str(path), mode, task)
    if key not in _CACHE:
        if str(path) not in _CACHE:
            _CACHE[str(path)] = read_jsonl(path)
        _CACHE[key] = VM.index_records(_CACHE[str(path)], mode=mode, task=task)
    return _CACHE[key]


def final_idx(model: str, task: str, mode: str) -> dict:
    return load_index(FTS / "merged" / f"{model}.jsonl", mode, task)


# ---------------------------------------------------------------- per-slide metric maps
def jmap(A: dict, B: dict, task: str, universe=None) -> dict:
    """Frozen primary metric per slide: both valid AND union non-empty."""
    out = {}
    for key in (universe or UNIVERSE):
        a, b = A.get(key), B.get(key)
        if not (is_valid(a) and is_valid(b)):
            continue
        j = jacc(item_set(task, a.get("parsed_output")), item_set(task, b.get("parsed_output")))
        if j is not None:
            out[key] = j
    return out


def contain_map(A: dict, B: dict, task: str) -> dict:
    """C(A->B) = |A∩B|/|A|, scored when both valid and A non-empty."""
    out = {}
    for key in UNIVERSE:
        a, b = A.get(key), B.get(key)
        if not (is_valid(a) and is_valid(b)):
            continue
        sa = item_set(task, a.get("parsed_output"))
        if not sa:
            continue
        sb = item_set(task, b.get("parsed_output"))
        out[key] = len(sa & sb) / len(sa)
    return out


# ---------------------------------------------------------------- vectorised cluster bootstrap
def boot_weights(seed: int = SEED, B: int = NBOOT, k: int | None = None) -> np.ndarray:
    """Multinomial cluster weights, shape (B, k). Row b = how many times each lecture is drawn.
    One shared matrix => every statistic in a run uses the SAME resampled cluster sets
    (needed for paired differences and for joint / simultaneous inference)."""
    k = k or len(LECTURES)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    Wm = np.zeros((B, k), dtype=np.float64)
    for j in range(k):
        Wm[:, j] = (draws == j).sum(axis=1)
    return Wm


def lec_sums(m: dict, lectures=None):
    lectures = lectures or LECTURES
    li = {l: i for i, l in enumerate(lectures)}
    S = np.zeros(len(lectures))
    N = np.zeros(len(lectures))
    for (lec, _), v in m.items():
        if lec in li:
            S[li[lec]] += v
            N[li[lec]] += 1
    return S, N


def point(m: dict):
    return statistics.mean(m.values()) if m else float("nan")


def boot_mean(m: dict, Wm: np.ndarray) -> np.ndarray:
    S, N = lec_sums(m)
    num, den = Wm @ S, Wm @ N
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def pct_ci(x: np.ndarray, lo=0.025, hi=0.975):
    x = x[np.isfinite(x)]
    return float(np.quantile(x, lo)), float(np.quantile(x, hi))


def verdict(lo: float, hi: float) -> str:
    if hi < 0:
        return "SOURCE"
    if lo > 0:
        return "MODEL"
    return "UNRESOLVED"


# ---------------------------------------------------------------- misc
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def f4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)
