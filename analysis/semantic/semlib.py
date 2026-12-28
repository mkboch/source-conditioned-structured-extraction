"""Shared helpers for the semantic-agreement robustness analysis (analysis only; no model generation).

Environment variables (no machine paths are stored in the repository):
  SEMANTIC_WS    root of a workspace materialized with tools/setup_workspace.py --records-from (holds the records)
  SEMANTIC_WORK  private working directory (harness scratch, embedding cache, private exports)

The 1,117-slide cohort is loaded through the existing cohort harness (workspace/complete_cohort_extension/scripts/
analysis_harness/xshim.py, XCOHORT=1117), and the existing analysis library cclib (validity rule, item sets,
eligibility in cclib.jmap_sets, lecture-cluster bootstrap with seed 20260821 and B = 10,000) is imported unchanged.
The ONLY new component is the item-matching function, installed in place of cclib.jacc (the set Jaccard that
cclib.jmap_sets calls). Its contract is that of the frozen v3_metrics._jaccard: it returns None when both sets are
empty (co-empty pair: not eligible) and 0 when exactly one set is empty.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

WS = Path(os.environ["SEMANTIC_WS"])
WORK = Path(os.environ["SEMANTIC_WORK"])
HERE = Path(__file__).resolve().parent
EMB_DIR = WORK / "embeddings"
SEED = 20260821
ENCODERS = {  # name -> (Hugging Face repo, pinned commit)
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130"),
    "bge": ("BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09"),
}
PERCENTILES = {"p95": 0.95, "p99": 0.99, "p999": 0.999}
RAW_DOT = os.environ.get("SEMANTIC_RAW_DOT") == "1"  # DEVIATIONS.md D1

_C = None


def harness(xwork: Path | None = None):
    """Import xshim (cohort 1117) and then cclib, exactly as the published 1,117 run does. Returns the cclib module."""
    global _C
    if _C is not None:
        return _C
    os.environ["XCOHORT"] = "1117"
    os.environ["XWORK"] = str(xwork or (WORK / "xwork"))
    sys.path.insert(0, str(WS / "complete_cohort_extension/scripts/analysis_harness"))
    import xshim  # noqa: F401  (patches rlib: 1,117 universe, 23 lectures, Lecture 20 records, bootstrap frames)
    sys.path.insert(0, str(WS / "computational_evidence/scripts"))
    import cclib as C
    assert len(C.UNIVERSE) == 1117 and len(C.LECTURES) == 23
    C.xshim = xshim
    _C = C
    return C


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(WS.resolve()))


def conditions(C):
    """Every condition read by scripts 13 and 11 (the registry of script 11): (analysis, model, task, label, cohort,
    record index, records file)."""
    import rlib
    C.FTS = rlib.FTS
    CP = C.cond_paths()
    S3E = C.S3 / "experiments"
    FULL512 = {"InternVL3-14B": C.V2 / "results_full1062_internvl3_14b/full1062/records.jsonl",
               "Gemma-4-31B": C.V2 / "results_full1062_gemma4_31b/full1062/records.jsonl"}

    conds = []  # (analysis, model, task, condition, cohort, idx, path)
    for m in C.MODELS:
        for t in C.TASKS:
            for s in ("MM", "TX", "IMG"):
                conds.append(("source/model contrasts (13) + factors (11)", m, t, f"{s}|P0|greedy", "1117",
                              C.final_idx(m, t, s), C.FTS / "merged" / f"{m}.jsonl"))
            for p in ("P1", "P2"):
                conds.append(("factors (11)", m, t, f"MM|{p}|greedy", "1117", C.load_index(CP[(m, t)][p], "MM", t), CP[(m, t)][p]))
            for i in (1, 2, 3):
                conds.append(("factors (11)", m, t, f"MM|P0|T0.7|S{i}", "1117", C.load_index(CP[(m, t)][f"S{i}"], "MM", t), CP[(m, t)][f"S{i}"]))
            if "P0rep" in CP[(m, t)]:
                conds.append(("factors (11)", m, t, "MM|P0|greedy|rerun", "1117", C.load_index(CP[(m, t)]["P0rep"], "MM", t), CP[(m, t)]["P0rep"]))
            if t == "triples":
                for s in ("MM", "TX", "IMG"):
                    p = FULL512.get(m) or S3E / f"A_qwen512/{s}/records.jsonl"
                    conds.append(("factors (11), budget block", m, t, f"{s}|P0|greedy|budget512", "1117", C.load_index(p, s, t), p))
            sh = C.SHORT[m]
            for i, sd in ((1, "s20260821"), (2, "s20260822")):
                p = S3E / f"B_temperature/B_T1.0_{sh}_{t}_{sd}/records.jsonl"
                conds.append(("factors (11), Human-100 block", m, t, f"MM|P0|T1.0|S{i}", "Human-100", C.load_index(p, "MM", t), p))

    return conds


# ----------------------------------------------------------------------------- item sets (existing code)
# Item sets are built with cclib.set_index, i.e. the published parsing, validity rule and frozen normalization:
#   N0   frozen v3 item_set (published primary metric; 'term category' / 'subject predicate object' as one string)
#   E1   concepts: frozen-normalized term only (published endpoint variant E1_term_only_concepts_N0)
#   N0c  frozen normalization applied per component with explicit boundaries ('term|category', 's|p|o';
#        published sanity-check variant N0c_componentwise_check)
def make_sets(C, idx: dict, task: str, item_set: str) -> dict:
    if item_set == "N0":
        return C.set_index(idx, task)
    if item_set == "E1":
        assert task == "concepts"
        return C.set_index(idx, task, f=None, term_only=True)
    if item_set == "N0c":
        return C.set_index(idx, task, f=C.frozen_text)
    raise ValueError(item_set)


# Which item set and which matching rule each semantic configuration uses.
#   concepts  primary  : E1 set, cosine on the term
#   concepts  variant  : N0c set ('term|category'), cosine on the term AND identical normalized category
#   relations primary  : N0c set, cosine on 'subject | predicate | object' embedded as one string
#   relations variant  : N0c set, subject, predicate and object must EACH reach their own threshold;
#                        matching weight = mean of the three component similarities
ITEM_TEXT = {("concepts", "primary"): "E1", ("concepts", "variant"): "N0c",
             ("triples", "primary"): "N0c", ("triples", "variant"): "N0c"}


def texts_for_key(task: str, item_set: str, key: str) -> dict:
    """Strings to embed for one item key: {'item': ...} plus components where needed."""
    if task == "concepts":
        if item_set == "E1":
            return {"item": key}
        term, cat = key.split("|")
        return {"item": term, "category": cat}
    s, p, o = key.split("|")
    return {"item": f"{s} | {p} | {o}", "s": s, "p": p, "o": o}


# ----------------------------------------------------------------------------- embeddings
class Emb:
    """L2-normalized embeddings of every string in the vocabulary of one encoder (float64)."""

    def __init__(self, enc: str):
        d = EMB_DIR / enc
        meta = json.loads((d / "meta.json").read_text())
        assert meta["repo"] == ENCODERS[enc][0] and meta["revision"] == ENCODERS[enc][1], meta
        self.vocab = json.loads((d / "vocab.json").read_text())
        X = np.load(d / "embeddings.npy").astype(np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        self.X = X
        self.pos = {s: i for i, s in enumerate(self.vocab)}
        self.enc = enc

    def rows(self, strings):
        try:
            return self.X[[self.pos[s] for s in strings]]
        except KeyError as e:
            raise KeyError(f"string not in the {self.enc} embedding vocabulary: {e}") from None

    def sim(self, a: list, b: list) -> np.ndarray:
        """Cosine similarity matrix. DEVIATIONS.md D1: identical strings get exactly 1 (in float64 the dot product of
        a unit vector with itself is 1 +- 2e-15), and values are clipped to [-1, 1]. RAW_DOT=True restores the
        planned plain dot product (used only to report the planned result for the affected configurations)."""
        ia = np.array([self.pos[x] if x in self.pos else -1 for x in a])
        ib = np.array([self.pos[x] if x in self.pos else -1 for x in b])
        if (ia < 0).any() or (ib < 0).any():
            raise KeyError(f"string not in the {self.enc} embedding vocabulary")
        M = self.X[ia] @ self.X[ib].T
        if RAW_DOT:
            return M
        M = np.clip(M, -1.0, 1.0)
        M[ia[:, None] == ib[None, :]] = 1.0
        return M


# ----------------------------------------------------------------------------- the new component: item matching
def jaccard_from_m(a, b, m):
    n = len(a) + len(b) - m
    return None if not (a or b) else (m / n if n else 0.0)


def exact_jacc(a: set, b: set):
    """Exact string equality through the matching code path (validation check a): 1 if equal, else not allowed."""
    if not (a or b):
        return None
    if not a or not b:
        return 0.0
    A, B = sorted(a), sorted(b)
    allowed = np.array([[x == y for y in B] for x in A])
    return jaccard_from_m(a, b, _match(allowed.astype(float), allowed))


def _match(weight: np.ndarray, allowed: np.ndarray) -> int:
    """One-to-one maximum-weight bipartite matching (Hungarian algorithm, scipy linear_sum_assignment) over the allowed
    pairs; disallowed pairs get weight 0 and are never counted. Returns m = number of matched allowed pairs."""
    if not allowed.any():
        return 0
    w = np.where(allowed, weight, 0.0)
    r, c = linear_sum_assignment(w, maximize=True)
    return int(allowed[r, c].sum())


class SemanticMatcher:
    """J_sem = m / (|A| + |B| - m) with m from the one-to-one maximum-weight matching of pairs with similarity >= tau."""

    def __init__(self, emb: Emb, task: str, text: str, tau: dict, item_set: str, record=None):
        self.E, self.task, self.text, self.tau, self.item_set = emb, task, text, tau, item_set
        self.record = record  # optional callback(A, B, sim, allowed, rows, cols) for near-threshold exports
        self.calls = 0

    def pair_arrays(self, A, B):
        ta = [texts_for_key(self.task, self.item_set, k) for k in A]
        tb = [texts_for_key(self.task, self.item_set, k) for k in B]
        sim = self.E.sim([t["item"] for t in ta], [t["item"] for t in tb])
        if self.task == "concepts":
            allowed = sim >= self.tau["item"]
            if self.text == "variant":
                allowed &= np.array([[x["category"] == y["category"] for y in tb] for x in ta])
            return sim, allowed
        if self.text == "primary":
            return sim, sim >= self.tau["item"]
        comp = {c: self.E.sim([t[c] for t in ta], [t[c] for t in tb]) for c in ("s", "p", "o")}
        allowed = (comp["s"] >= self.tau["s"]) & (comp["p"] >= self.tau["p"]) & (comp["o"] >= self.tau["o"])
        return (comp["s"] + comp["p"] + comp["o"]) / 3, allowed

    def __call__(self, a: set, b: set):
        self.calls += 1
        if not (a or b):
            return None
        if not a or not b:
            return 0.0
        A, B = sorted(a), sorted(b)
        sim, allowed = self.pair_arrays(A, B)
        if not allowed.any():
            m, r, c = 0, np.array([], int), np.array([], int)
        else:
            w = np.where(allowed, sim, 0.0)
            r, c = linear_sum_assignment(w, maximize=True)
            m = int(allowed[r, c].sum())
        if self.record is not None:
            self.record(A, B, sim, allowed, r, c)
        return jaccard_from_m(a, b, m)


def install(C, matcher):
    """Swap the set-Jaccard used by cclib.jmap_sets (and so by cclib.contrasts, script 13 and script 11)."""
    C.jacc = matcher


# ----------------------------------------------------------------------------- partner map (calibration, chance)
def partner_map(C) -> dict:
    """pi(s): one slide drawn uniformly from the other lectures, rng = default_rng(20260821), slides visited in
    manifest order, candidates in manifest order (ANALYSIS_PLAN.md section 4)."""
    rng = np.random.default_rng(SEED)
    U = list(C.UNIVERSE)
    pi = {}
    for s in U:
        cand = [x for x in U if x[0] != s[0]]
        pi[s] = cand[int(rng.integers(len(cand)))]
    return pi


def primary_item_set(task: str) -> str:
    return ITEM_TEXT[(task, "primary")]


def thresholds(enc: str, pct: str) -> dict:
    """tau for one encoder and percentile, from the committed THRESHOLDS.json: {task: {'item': .., 's': .., ...}}."""
    T = json.loads((HERE / "THRESHOLDS.json").read_text())
    return {t: {role: T["encoders"][enc][t][role]["tau"][pct] for role in T["encoders"][enc][t]} for t in ("concepts", "triples")}
