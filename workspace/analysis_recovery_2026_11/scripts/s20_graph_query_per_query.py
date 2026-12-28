"""Item 6: per-query answer changes for the 30 frozen queries (A2). Reuses s11's definitions verbatim
(executes only the part of s11 before its analysis loop). Answer INSTABILITY only; no correctness claim."""
import itertools
import sys
from pathlib import Path

HERE = Path(__file__).parent
src = (HERE / "s11_graph_query_consistency.py").read_text()
exec(compile(src.split("CP = cond_paths()")[0], "s11_head", "exec"))  # defines QN, answers(), etc.

CP = cond_paths()
comps = []
for m in MODELS:
    for t in TASKS:
        F = {s: final_idx(m, t, s) for s in SOURCES}
        I = {c: load_index(CP[(m, t)][c], "MM", t) for c in ["P0", "P1", "P2", "S1", "S2", "S3"]}
        comps += [(m, t, "source", f"{a}-{b}", F[a], F[b]) for a, b in SOURCE_PAIRS]
        comps += [(m, t, "prompt", f"{a}-{b}", I[a], I[b]) for a, b in [("P0", "P1"), ("P0", "P2"), ("P1", "P2")]]
        comps += [(m, t, "stochastic", f"{a}-{b}", I[a], I[b]) for a, b in [("S1", "S2"), ("S1", "S3"), ("S2", "S3")]]
        if m == "Qwen3-VL-32B-Instruct":
            comps += [(m, t, "deterministic_rerun", "P0-P0rep", I["P0"], load_index(CP[(m, t)]["P0rep"], "MM", t))]
for t in TASKS:
    for m1, m2 in itertools.combinations(MODELS, 2):
        comps.append((f"{SHORT[m1]}-{SHORT[m2]}", t, "model_at_MM", f"{SHORT[m1]}-{SHORT[m2]}", final_idx(m1, t, "MM"), final_idx(m2, t, "MM")))

per_q, summ = [], []
for m, t, axis, lab, A, B_ in comps:
    keys = [k for k in UNIVERSE if is_valid(A[k]) and is_valid(B_[k])]
    a1, a2 = answers(A, t, keys), answers(B_, t, keys)
    for typ in (["CR"] if t == "concepts" else ["RR", "RN"]):
        changed = unchanged = empty_both = 0
        for q in QN:
            s1 = {x for x in a1[q] if x[0] == typ}; s2 = {x for x in a2[q] if x[0] == typ}
            st = "empty_in_both" if not s1 and not s2 else ("identical" if s1 == s2 else "changed")
            changed += st == "changed"; unchanged += st == "identical"; empty_both += st == "empty_in_both"
            per_q.append({"model": m, "task": TL[t], "axis": axis, "comparison": lab, "query_type": typ, "query": q,
                          "status": st, "n_answers_left": len(s1), "n_answers_right": len(s2), "n_shared": len(s1 & s2)})
        summ.append({"model": m, "task": TL[t], "axis": axis, "comparison": lab, "query_type": typ,
                     "queries_changed": changed, "queries_identical": unchanged, "queries_empty_in_both": empty_both,
                     "denominator_frozen_queries": len(QN), "changed_over_scored": f"{changed}/{changed + unchanged}",
                     "slides_valid_in_both": len(keys)})
write_csv(OUT / "graph_query_per_query.csv", per_q)
write_csv(OUT / "graph_query_change_counts.csv", summ)
# per query: across how many non-control comparisons did it change?
from collections import defaultdict
qc = defaultdict(lambda: [0, 0])
for r in per_q:
    if r["axis"] != "deterministic_rerun" and r["status"] != "empty_in_both":
        qc[(r["query"], r["query_type"])][1] += 1
        qc[(r["query"], r["query_type"])][0] += r["status"] == "changed"
write_csv(OUT / "graph_query_by_query_totals.csv", [{"query": q, "query_type": ty, "comparisons_changed": a, "comparisons_scored": b} for (q, ty), (a, b) in sorted(qc.items())])
for s in summ:
    print(s["model"][:8], s["task"][:4], s["axis"][:10], s["comparison"], s["query_type"], s["changed_over_scored"], "empty", s["queries_empty_in_both"])
