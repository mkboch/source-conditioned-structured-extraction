"""Stage 2 add-on A2: label-free graph-query ANSWER-CONSISTENCY diagnostic (added after the original analysis).

Uses FROZEN extractions only and the query set frozen in addons/A2_graph_query_consistency/QUERY_SET_FROZEN.json.
Three query types per entity q:
  CR  concept retrieval        : slides whose concept set contains a term matching q
  RR  relation retrieval       : slides with a triple whose subject/object matches q
  RN  relation neighbourhood   : set of (slide, predicate, other-entity) for triples touching q
Per configuration pair: answer-set Jaccard per query (only slides valid in BOTH configurations;
queries empty in both skipped), averaged over queries; share of queries with IDENTICAL answers.
Uncertainty: bootstrap over the 30 frozen queries (10,000) - describes query-set sensitivity only.
This measures whether answers DIFFER. It does not say which answer is correct or more useful.
"""
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rlib import *  # noqa

D = W / "addons/A2_graph_query_consistency"
QS = json.loads((D / "QUERY_SET_FROZEN.json").read_text())["queries"]
norm = VM.normalize_text
QN = [norm(q) for q in QS]


def matches(q, ent):
    return re.search(r"(^| )" + re.escape(q) + r"($| )", norm(ent or "")) is not None


def answers(idx, task, keys):
    """dict q -> answer set, restricted to slide keys."""
    out = {q: set() for q in QN}
    for k in keys:
        r = idx[k]
        po = r.get("parsed_output") or {}
        if task == "concepts":
            for it in po.get("concepts", []) or []:
                if isinstance(it, dict):
                    for q in QN:
                        if matches(q, it.get("term")):
                            out[q].add(("CR", k))
        else:
            for it in po.get("triples", []) or []:
                if not isinstance(it, dict):
                    continue
                s, p, o = it.get("subject"), it.get("predicate"), it.get("object")
                for q in QN:
                    if matches(q, s) or matches(q, o):
                        out[q].add(("RR", k))
                        other = o if matches(q, s) else s
                        out[q].add(("RN", k, norm(p), norm(other)))
    return out


def compare(I1, I2, task):
    keys = [k for k in UNIVERSE if is_valid(I1[k]) and is_valid(I2[k])]
    a1, a2 = answers(I1, task, keys), answers(I2, task, keys)
    res = {}
    for typ in (["CR"] if task == "concepts" else ["RR", "RN"]):
        js, ident = [], 0
        for q in QN:
            s1 = {x for x in a1[q] if x[0] == typ}; s2 = {x for x in a2[q] if x[0] == typ}
            if not s1 and not s2:
                continue
            j = len(s1 & s2) / len(s1 | s2)
            js.append(j); ident += s1 == s2
        js = np.array(js)
        rng = np.random.default_rng(20261124)
        bs = js[rng.integers(0, len(js), size=(10000, len(js)))].mean(1) if len(js) else np.array([np.nan])
        res[typ] = {"mean_answer_jaccard": f4(js.mean()) if len(js) else None,
                    "ci_query_bootstrap": [f4(np.quantile(bs, .025)), f4(np.quantile(bs, .975))] if len(js) else None,
                    "n_queries_scored": int(len(js)), "queries_identical": int(ident),
                    "n_slides_both_valid": len(keys)}
    return res


CP = cond_paths()
rows = []
for m in MODELS:
    for t in TASKS:
        F = {s: final_idx(m, t, s) for s in SOURCES}
        comps = [("source", f"{a}-{b}", F[a], F[b]) for a, b in SOURCE_PAIRS]
        I = {c: load_index(CP[(m, t)][c], "MM", t) for c in ["P0", "P1", "P2", "S1", "S2", "S3"]}
        comps += [("prompt", f"{a}-{b}", I[a], I[b]) for a, b in [("P0", "P1"), ("P0", "P2"), ("P1", "P2")]]
        comps += [("stochastic", f"{a}-{b}", I[a], I[b]) for a, b in [("S1", "S2"), ("S1", "S3"), ("S2", "S3")]]
        if m == "Qwen3-VL-32B-Instruct":
            comps += [("deterministic_rerun", "P0-P0rep", I["P0"], load_index(CP[(m, t)]["P0rep"], "MM", t))]
        for axis, lab, A, B_ in comps:
            for typ, v in compare(A, B_, t).items():
                rows.append({"model": m, "task": TL[t], "axis": axis, "comparison": lab, "query_type": typ, **v})
for t in TASKS:
    for m1, m2 in itertools.combinations(MODELS, 2):
        for typ, v in compare(final_idx(m1, t, "MM"), final_idx(m2, t, "MM"), t).items():
            rows.append({"model": f"{SHORT[m1]}-{SHORT[m2]}", "task": TL[t], "axis": "model_at_MM",
                         "comparison": f"{SHORT[m1]}-{SHORT[m2]}", "query_type": typ, **v})
write_csv(OUT / "graph_query_consistency.csv", rows)
for r in rows:
    print(f"{r['model'][:12]:12} {r['task'][:4]} {r['axis']:20} {r['comparison']:9} {r['query_type']} J={r['mean_answer_jaccard']} {r['ci_query_bootstrap']} identical={r['queries_identical']}/{r['n_queries_scored']} slides={r['n_slides_both_valid']}")
