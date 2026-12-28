#!/usr/bin/env python3
"""Tests of the semantic-agreement analysis (analysis/semantic/).

    python3 tests/run_semantic_tests.py           # S1-S7: no data, no GPU (seconds)
    python3 tests/run_semantic_tests.py --claims-out FILE.csv   # also write the S5 claim-to-evidence table
    SEMANTIC_WS=... SEMANTIC_WORK=... python3 tests/run_semantic_tests.py --full
                                                  # + S8: regenerate every post-run output (scripts 06-13) in a
                                                  #   temporary copy from the committed runs and the private
                                                  #   embeddings, and compare byte for byte

S1  pins: encoder repositories and revisions agree across semlib.py, ENCODERS.json, THRESHOLDS.json and every
    run_info file; thresholds are ordered p95 <= p99 <= p999 and the calibration sample sizes are recorded
S2  matcher unit tests on synthetic unit vectors: identical items -> 1; threshold is ">= tau"; one-to-one
    (Hungarian) matching; J = m / (|A| + |B| - m); co-empty -> None, one empty -> 0; variant concepts require an
    identical category; variant relations require EACH component >= its own tau; exact matching = set Jaccard
S3  tables vs runs: every row of semantic_primary_deltas.csv equals the primary run; every count of
    semantic_robustness_grid.csv and semantic_comparator_sensitivity.csv is recomputed from the runs; the
    like-for-like tables are regenerated from the runs and compared byte for byte
S4  validation flags: check (a) and (b) PASS; variant rules hold with positive controls (variant_checks.json); no
    verdict changes in the tie-at-tau sensitivity and the in-process path reproduces the committed runs
S5  every number stated in SEMANTIC_REPORT.md is recomputed from the result files
S6  privacy: no near-threshold, vocabulary or embedding file is tracked; both worked-example selections (v2, v1) hold numbers
    and identifiers only
S7  the analysis plan is byte-identical to the plan recorded before any semantic result was computed (SHA-256 pinned); with the development history, also committed alone
"""
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEM = ROOT / "analysis" / "semantic"
FULL = "--full" in sys.argv
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def jl(p):
    return json.loads(Path(p).read_text())


AB = {"SOURCE": "S", "MODEL": "M", "UNRESOLVED": "U"}


def runrows(run, comparator="all_pairs_mean"):
    return {(r["source_contrast"], r["cell"]): r for r in rd(SEM / "runs" / run / "results" / "PRIMARY_COMPARATOR_RESULTS.csv")
            if r["comparator"] == comparator}


def smu(rows, key="verdict"):
    c = Counter(AB[r[key]] for r in rows)
    return f"{c['S']}:{c['M']}:{c['U']}"


def by_contrast(rr, sc, key="verdict"):
    return smu([r for (s, _), r in rr.items() if s == sc], key)


# ------------------------------------------------------------------------------------------------------------ S1
os.environ.setdefault("SEMANTIC_WS", str(ROOT))      # semlib needs the variables at import; S1-S7 read no data
os.environ.setdefault("SEMANTIC_WORK", tempfile.gettempdir())
sys.path.insert(0, str(SEM))
import semlib as S  # noqa: E402

ENC = jl(SEM / "ENCODERS.json")
TH = jl(SEM / "THRESHOLDS.json")
ok, why = True, []
for e, (repo, rev) in S.ENCODERS.items():
    ok &= ENC[e]["repo"] == repo and ENC[e]["revision"] == rev and "model.safetensors" in ENC[e]["files_sha256"]
for f in SEM.glob("runs/*/run_info_*.json"):
    d = jl(f)
    if d.get("encoder") and d["encoder"] not in S.ENCODERS:
        ok, _ = False, why.append(str(f))
for e in S.ENCODERS:
    for t, roles in TH["encoders"][e].items():
        for r, v in roles.items():
            tau = v["tau"]
            ok &= tau["p95"] <= tau["p99"] <= tau["p999"] <= 1.0 and v["n_item_comparisons"] > 0
            ok &= v["n_slide_pairs_total"] == sum(v["n_slide_pairs"].values())
ok &= TH["seed"] == S.SEED == 20260821 and TH["quantile_method"] == "numpy.quantile linear"
check("S1 encoder pins and calibration records agree (semlib, ENCODERS.json, THRESHOLDS.json, run_info)", bool(ok), "; ".join(why))


# ------------------------------------------------------------------------------------------------------------ S2
class FakeEmb:
    """Unit vectors with prescribed cosines: strings map to fixed vectors."""

    def __init__(self, vec):
        self.v = {k: np.asarray(x, float) / np.linalg.norm(x) for k, x in vec.items()}
        self.pos = {k: i for i, k in enumerate(self.v)}

    def vec(self, s):
        if s not in self.v:  # joined triple 's | p | o': sum of the component vectors, normalized
            x = sum(self.v[c] for c in s.split(" | "))
            self.v[s] = x / np.linalg.norm(x)
        return self.v[s]

    def sim(self, a, b):
        M = np.array([[float(self.vec(x) @ self.vec(y)) for y in b] for x in a])
        M = np.clip(M, -1, 1)
        for i, x in enumerate(a):
            for j, y in enumerate(b):
                if x == y:
                    M[i, j] = 1.0
        return M


def unit(angle_deg):
    a = np.deg2rad(angle_deg)
    return [np.cos(a), np.sin(a), 0.0]


V = {"alpha": unit(0), "alpha2": unit(25), "beta": unit(90), "gamma": unit(60), "x": unit(0), "y": unit(150)}
E = FakeEmb(V)
cos25 = float(np.cos(np.deg2rad(25)))
mc = S.SemanticMatcher(E, "concepts", "primary", {"item": cos25}, "E1")
t = []
t.append(mc({"alpha", "beta"}, {"alpha", "beta"}) == 1.0)                      # identical sets
t.append(mc({"alpha"}, {"alpha2"}) == 1.0)                                      # cosine exactly tau is matched
t.append(S.SemanticMatcher(E, "concepts", "primary", {"item": cos25 + 1e-9}, "E1")({"alpha"}, {"alpha2"}) == 0.0)
t.append(mc({"alpha", "alpha2"}, {"alpha"}) == 0.5)                             # one-to-one: m = 1, J = 1/(2+1-1)
t.append(mc({"alpha", "beta", "gamma"}, {"alpha2", "y"}) == 1 / 4)              # m = 1 -> 1 / (3 + 2 - 1)
t.append(mc(set(), set()) is None and mc(set(), {"alpha"}) == 0.0 and mc({"alpha"}, set()) == 0.0)
mv = S.SemanticMatcher(E, "concepts", "variant", {"item": cos25}, "N0c")        # term|category
t.append(mv({"alpha|cat1"}, {"alpha2|cat1"}) == 1.0)
t.append(mv({"alpha|cat1"}, {"alpha2|cat2"}) == 0.0)                            # category differs -> no match
t.append(mv({"alpha|cat1"}, {"alpha|cat2"}) == 0.0)                             # even for an identical term
mr = S.SemanticMatcher(E, "triples", "variant", {"item": 0.5, "s": cos25, "p": 0.99, "o": cos25}, "N0c")
t.append(mr({"alpha|x|alpha"}, {"alpha2|x|alpha2"}) == 1.0)                     # every component >= its tau
t.append(mr({"alpha|x|alpha"}, {"alpha2|y|alpha2"}) == 0.0)                     # predicate below its tau
t.append(mr({"alpha|x|alpha"}, {"beta|x|alpha"}) == 0.0)                        # subject below its tau
rng = np.random.default_rng(0)
for _ in range(200):                                                             # exact path == set Jaccard
    a = set(rng.choice(list("abcdefgh"), rng.integers(0, 5), replace=False))
    b = set(rng.choice(list("abcdefgh"), rng.integers(0, 5), replace=False))
    ref = None if not (a or b) else len(a & b) / len(a | b)
    t.append(S.exact_jacc(a, b) == ref)
check("S2 matcher unit tests (threshold, one-to-one Hungarian, J formula, eligibility, variant rules, exact path)",
      all(t), f"{t.count(False)} of {len(t)} failed")

# ------------------------------------------------------------------------------------------------------------ S3
P = runrows("sem_mpnet_p99_primary")
LEX = runrows("exact_N0")
bad = []
for r in rd(SEM / "semantic_primary_deltas.csv"):
    q, lx = P[(r["source_contrast"], r["cell"])], LEX[(r["source_contrast"], r["cell"])]
    for a, b in (("J_source_sem", "J_source"), ("J_model_sem", "J_model"), ("delta_sem", "delta_source_minus_model"),
                 ("ci95_low_sem", "ci95_low"), ("ci95_high_sem", "ci95_high"), ("verdict_sem", "verdict"),
                 ("simul_verdict_sem", "simul_verdict"), ("LOLO_same_verdict_sem", "LOLO_same_verdict")):
        if r[a] != q[b]:
            bad.append((r["cell"], a))
    for a, b in (("delta_lex", "delta_source_minus_model"), ("verdict_lex", "verdict"), ("simul_verdict_lex", "simul_verdict")):
        if r[a] != lx[b]:
            bad.append((r["cell"], a))
pub = {(r["source_contrast"], r["cell"]): r for r in rd(ROOT / "results/cohort_1117/computational_evidence/results/PRIMARY_COMPARATOR_RESULTS.csv")
       if r["comparator"] == "all_pairs_mean"}
bad += [k for k in pub if pub[k] != LEX[k]]
check("S3a semantic_primary_deltas.csv equals the primary run; lexical side equals the published 1,117 results", not bad, str(bad[:5]))

RUNNAME = {"lexical N0 (published)": "exact_N0"}
bad = []
for r in rd(SEM / "semantic_robustness_grid.csv"):
    cfg = r["configuration"]
    if cfg.startswith("lexical"):
        run = "exact_N0"
    else:
        parts = [x.strip() for x in cfg.split("|")]
        run = ("rawdot_" if "plain dot product" in cfg else "sem_") + f"{parts[0]}_{parts[1]}_{parts[2]}"
    rr = runrows(run)
    if by_contrast(rr, r["source_contrast"]) != r["SMU_marginal"] or by_contrast(rr, r["source_contrast"], "simul_verdict") != r["SMU_simultaneous"]:
        bad.append((cfg, r["source_contrast"]))
    s, m, u = map(int, r["SMU_marginal"].split(":"))
    rule = {"MM-TX": m >= 4 and s == 0, "MM-IMG": s >= 1 and m >= 1, "TX-IMG": s >= 4 and m == 0}[r["source_contrast"]]
    if str(rule) != r["rule_holds_marginal"]:
        bad.append((cfg, r["source_contrast"], "rule"))
for r in rd(SEM / "semantic_comparator_sensitivity.csv"):
    rr = runrows("sem_mpnet_p99_primary", r["comparator"])
    rl = runrows("exact_N0", r["comparator"])
    if by_contrast(rr, r["source_contrast"]) != r["semantic_SMU_marginal"] or by_contrast(rl, r["source_contrast"]) != r["lexical_SMU_marginal"]:
        bad.append((r["comparator"], r["source_contrast"]))
check("S3b robustness-grid and comparator-sensitivity counts and pre-specified rules recomputed from the runs", not bad, str(bad[:5]))

with tempfile.TemporaryDirectory() as tmp:
    shutil.copytree(SEM, Path(tmp) / "semantic", ignore=shutil.ignore_patterns("__pycache__"))
    for f in Path(tmp, "semantic").glob("semantic_like_for_like_*.csv"):
        f.unlink()
    subprocess.run([sys.executable, "-B", str(Path(tmp) / "semantic" / "11_like_for_like.py")], check=True, capture_output=True)
    same = all((Path(tmp) / "semantic" / f.name).read_bytes() == f.read_bytes() for f in SEM.glob("semantic_like_for_like_*.csv"))
check("S3c like-for-like tables regenerate byte-identically from the runs", same)

# ------------------------------------------------------------------------------------------------------------ S4
ca, cb, vc, ts = jl(SEM / "check_a.json"), jl(SEM / "check_b.json"), jl(SEM / "variant_checks.json"), jl(SEM / "tie_sensitivity.json")
ok = ca["PASS"] and cb["PASS"] and all(vc["verdict"].values())
for k, v in ts.items():
    for kk, vv in v.items():
        if kk.startswith("tau"):
            ok &= not vv["verdict_changes"]
            if kk.startswith("tau_as_committed"):
                ok &= vv["fields_differing_from_committed_run"] == 0
check("S4 validation: checks (a) and (b) PASS; variant rules hold with positive controls; tie sensitivity changes no verdict", bool(ok))

# ------------------------------------------------------------------------------------------------------------ S5
D = {(r["source_contrast"], r["cell"]): r for r in rd(SEM / "semantic_primary_deltas.csv")}
MP = {(r["task"], r["model_pair"]): r for r in rd(SEM / "semantic_model_pairs.csv")}
FL = jl(SEM / "floor_test.json")["per_model"]
GR = {(r["configuration"], r["source_contrast"]): r for r in rd(SEM / "semantic_robustness_grid.csv")}
CS = {(r["comparator"], r["source_contrast"]): r for r in rd(SEM / "semantic_comparator_sensitivity.csv")}
FA = rd(SEM / "semantic_factor_agreement.csv")
LC = {(r["task"], r["source_contrast"], r["configuration"]): r for r in rd(SEM / "semantic_like_for_like_counts.csv")}
LL = {}
for task in ("concepts", "relations"):
    for r in rd(SEM / f"semantic_like_for_like_{task}.csv"):
        LL[(r["source_contrast"], r["cell"])] = r
TC = rd(SEM / "semantic_topic_control.csv")
CB = rd(SEM / "chance_baseline.csv")
f3 = lambda x: f"{float(x):.3f}".replace("-", "−")


def close(stored, printed):
    """A printed value is consistent with a stored (4-decimal) value if it is the stored value rounded to the printed
    precision. A stored value ending in 5 is ambiguous at one decimal less; such cases were resolved at full precision
    (AUDIT: 0.0445 -> 0.045 and 0.2655 -> 0.266 correct; 0.1065 -> 0.106 and 0.6015 -> 0.601 corrected in the report),
    and the corrected values are hard-coded below with their full-precision value."""
    nd = len(printed.split(".")[1])
    return abs(float(stored) - float(printed.replace("−", "-"))) <= 0.5 * 10 ** -nd + 1e-9
claims = []


SOURCES = [  # claim prefix -> result file and field(s) the claim is checked against
    ("tau", "THRESHOLDS.json: encoders.mpnet.<task>.item.tau.p99"),
    ("13 published", "check_a.json; semantic_model_pairs.csv: J_lex_N0_published"),
    ("unit checks", "check_b.json"),
    ("18-cell table", "semantic_primary_deltas.csv: delta_sem, ci95_low_sem, ci95_high_sem, verdict_sem, simul_verdict_sem, verdict_lex, simul_verdict_lex"),
    ("MM-TX I-relations LOLO", "semantic_primary_deltas.csv: LOLO_same_verdict_sem"),
    ("TX-IMG all", "semantic_primary_deltas.csv"),
    ("verdict counts", "semantic_primary_deltas.csv: verdict columns"),
    ("J_model", "semantic_model_pairs.csv: J_sem, J_lex_N0_published (all-pairs mean)"),
    ("floor", "floor_test.json: per_model"),
    ("TX-IMG rule", "semantic_robustness_grid.csv: rule_holds_marginal"),
    ("TX-IMG 6:0:0", "semantic_comparator_sensitivity.csv: semantic_SMU_marginal"),
    ("LOLO 23/23", "semantic_primary_deltas.csv: LOLO_same_verdict_sem"),
    ("MM-TX rule", "semantic_robustness_grid.csv: SMU_marginal, rule_holds_marginal"),
    ("MM-TX comparators", "semantic_comparator_sensitivity.csv"),
    ("MM-IMG mixed", "semantic_robustness_grid.csv"),
    ("Matched-factor", "semantic_factor_agreement.csv: disagreement_sem, disagreement_lex"),
    ("E1 exact", "runs/exact_E1/results/PRIMARY_COMPARATOR_RESULTS.csv (all_pairs_mean)"),
    ("variant MM-IMG", "semantic_robustness_grid.csv: SMU_marginal"),
    ("like-for-like", "semantic_like_for_like_concepts.csv / semantic_like_for_like_relations.csv"),
    ("matching effect", "semantic_like_for_like_counts.csv"),
    ("MM-TX keeps", "semantic_like_for_like_counts.csv"),
    ("plain dot product", "semantic_robustness_grid.csv"),
    ("topic control", "semantic_topic_control.csv: chance_cross_lecture_model, chance_same_lecture_model, J_model"),
    ("same-lecture", "semantic_topic_control.csv: chance_same_lecture_source, chance_cross_lecture_source"),
    ("all J_source", "semantic_topic_control.csv: J_source_above_same_lecture_chance, model_ci95_low"),
    ("TX-IMG relations minus", "semantic_topic_control.csv: J_source_minus_same_lecture_chance, ci95_low, ci95_high"),
]


def claim(text, ok):
    src = next((s for p, s in SOURCES if text.startswith(p)), "")
    claims.append((text, bool(ok), src))


tau = {t: TH["encoders"]["mpnet"][t]["item"]["tau"]["p99"] for t in ("concepts", "triples")}
claim("tau p99 mpnet = 0.49098 / 0.46883", f"{tau['concepts']:.5f}" == "0.49098" and f"{tau['triples']:.5f}" == "0.46883")
claim("13 published files byte-identical; model-pair means 0.2769 / 0.0790",
      ca["PASS"] and len(ca["byte_identical"]) == 13 and all(ca["byte_identical"].values())
      and float(MP[("concepts", "all-pairs mean")]["J_lex_N0_published"]) == 0.2769 and float(MP[("relations", "all-pairs mean")]["J_lex_N0_published"]) == 0.079)
n_cases = sum(v["sets"] for v in cb["identical_sets_give_1"].values()) + sum(v["slide_pairs"] for v in cb["no_allowed_pair_gives_0"].values()) \
    + sum(v["slide_pairs"] for v in cb["J_sem_ge_J_exact"].values()) + sum(len(v) for v in cb["edge_cases"].values())
claim("unit checks: 0 failures in 599,520 cases", cb["PASS"] and n_cases == 599520)
TABLE = {  # (contrast, cell): (lexical m/s, delta, lo, hi, semantic m/s)
    ("MM-TX", "I-concepts"): ("M/M", "0.042", "0.025", "0.060", "M/M"), ("MM-TX", "G-concepts"): ("M/M", "0.086", "0.063", "0.110", "M/M"),
    ("MM-TX", "Q-concepts"): ("U/U", "0.040", "0.021", "0.061", "M/M"), ("MM-TX", "I-relations"): ("M/M", "0.023", "0.003", "0.045", "M/U"),
    ("MM-TX", "G-relations"): ("M/M", "−0.007", "−0.023", "0.010", "U/U"), ("MM-TX", "Q-relations"): ("M/M", "0.083", "0.067", "0.099", "M/M"),
    ("MM-IMG", "I-concepts"): ("S/U", "−0.151", "−0.176", "−0.127", "S/S"), ("MM-IMG", "G-concepts"): ("M/M", "−0.115", "−0.151", "−0.082", "S/S"),
    ("MM-IMG", "Q-concepts"): ("S/S", "−0.165", "−0.184", "−0.144", "S/S"), ("MM-IMG", "I-relations"): ("U/U", "−0.258", "−0.314", "−0.207", "S/S"),
    ("MM-IMG", "G-relations"): ("M/M", "−0.131", "−0.162", "−0.101", "S/S"), ("MM-IMG", "Q-relations"): ("S/S", "−0.423", "−0.462", "−0.388", "S/S")}
for k, (lx, d, lo, hi, sm) in TABLE.items():
    r = D[k]
    claim(f"18-cell table {k}", f"{AB[r['verdict_lex']]}/{AB[r['simul_verdict_lex']]}" == lx and close(r["delta_sem"], d)
          and close(r["ci95_low_sem"], lo) and close(r["ci95_high_sem"], hi) and f"{AB[r['verdict_sem']]}/{AB[r['simul_verdict_sem']]}" == sm)
claim("MM-TX I-relations LOLO 19/23", D[("MM-TX", "I-relations")]["LOLO_same_verdict_sem"] == "19/23")
tx = [float(r["delta_sem"]) for (s, _), r in D.items() if s == "TX-IMG"]
claim("TX-IMG all S/S, delta from -0.290 to -0.472", all(D[k]["verdict_sem"] == D[k]["simul_verdict_sem"] == D[k]["verdict_lex"] == D[k]["simul_verdict_lex"] == "SOURCE"
                                                          for k in D if k[0] == "TX-IMG") and f"{max(tx):.3f}" == "-0.290" and f"{min(tx):.3f}" == "-0.472")
for sc, (lm, sm_, ls, ss) in {"MM-TX": ("0:5:1", "0:5:1", "0:5:1", "0:4:2"), "MM-IMG": ("3:2:1", "6:0:0", "2:2:2", "6:0:0"),
                              "TX-IMG": ("6:0:0", "6:0:0", "6:0:0", "6:0:0")}.items():
    rows = [r for k, r in D.items() if k[0] == sc]
    claim(f"verdict counts {sc}", smu(rows, "verdict_lex") == lm and smu(rows, "verdict_sem") == sm_
          and smu(rows, "simul_verdict_lex") == ls and smu(rows, "simul_verdict_sem") == ss)
claim("J_model 0.277->0.601 (concepts; full precision 0.60149), 0.079->0.635 (relations)",
      close(MP[("concepts", "all-pairs mean")]["J_lex_N0_published"], "0.277") and close(MP[("concepts", "all-pairs mean")]["J_sem"], "0.601")
      and close(MP[("relations", "all-pairs mean")]["J_lex_N0_published"], "0.079") and close(MP[("relations", "all-pairs mean")]["J_sem"], "0.635"))
claim("floor: lexical 0.0005-0.0022", min(v["J_lex_N0"] for v in FL.values()) == 0.0005 and max(v["J_lex_N0"] for v in FL.values()) == 0.0022)
for m, (js, ch, d, lo, hi) in {"I": ("0.247", "0.009", "0.238", "0.210", "0.266"), "G": ("0.298", "0.008", "0.290", "0.271", "0.310"),
                               "Q": ("0.163", "0.006", "0.157", "0.129", "0.183")}.items():
    v = FL[m]
    claim(f"floor {m}", all(close(a, b) for a, b in zip((v["J_sem"], v["J_sem_chance"], v["difference"], v["ci95"][0], v["ci95"][1]), (js, ch, d, lo, hi)))
          and v["lifted_off_floor"])
grid12 = [c for c, _ in GR if "|" in c and "plain" not in c]
raw4 = sorted({c for c, _ in GR if "plain" in c})
claim("TX-IMG rule holds in all 12 grid configurations and 4 raw-dot runs",
      len(set(grid12)) == 12 and len(raw4) == 4 and all(GR[(c, "TX-IMG")]["rule_holds_marginal"] == "True" for c in set(grid12) | set(raw4)))
claim("TX-IMG 6:0:0 under all 6 comparators; MM-IMG 6:0:0 under all 6",
      len({c for c, _ in CS}) == 6 and all(CS[(c, "TX-IMG")]["semantic_SMU_marginal"] == "6:0:0" and CS[(c, "MM-IMG")]["semantic_SMU_marginal"] == "6:0:0" for c, _ in CS))
claim("LOLO 23/23 for every TX-IMG and MM-IMG cell", all(D[k]["LOLO_same_verdict_sem"] == "23/23" for k in D if k[0] != "MM-TX"))
mmtx_fail = sorted(c for c in set(grid12) if GR[(c, "MM-TX")]["rule_holds_marginal"] != "True")
claim("MM-TX rule holds in 10 of 12; fails at p999 primary, both encoders (0:3:3)",
      mmtx_fail == ["bge | p999 | primary", "mpnet | p999 | primary"] and all(GR[(c, "MM-TX")]["SMU_marginal"] == "0:3:3" for c in mmtx_fail))
claim("MM-TX comparators: holds 4 of 6; pair_IG 1:2:3, pair_IQ 1:4:1 (G-relations SOURCE); lexical pair_IG 1:5:0",
      sum(1 for c, s in CS if s == "MM-TX" and CS[(c, s)]["semantic_SMU_marginal"].startswith("0:") and int(CS[(c, s)]["semantic_SMU_marginal"].split(":")[1]) >= 4) == 4
      and CS[("pair_IG", "MM-TX")]["semantic_SMU_marginal"] == "1:2:3" and CS[("pair_IQ", "MM-TX")]["semantic_SMU_marginal"] == "1:4:1"
      and "SOURCE" in CS[("pair_IG", "MM-TX")]["G-relations: delta [CI] verdict"] and "SOURCE" in CS[("pair_IQ", "MM-TX")]["G-relations: delta [CI] verdict"]
      and CS[("pair_IG", "MM-TX")]["lexical_SMU_marginal"] == "1:5:0")
mixed = sorted(c for c in set(grid12) if GR[(c, "MM-IMG")]["rule_holds_marginal"] == "True")
claim("MM-IMG mixed only at p999 variant (4:2:0, both encoders) and in 3 of 4 raw-dot runs",
      mixed == ["bge | p999 | variant", "mpnet | p999 | variant"] and all(GR[(c, "MM-IMG")]["SMU_marginal"] == "4:2:0" for c in mixed)
      and sum(GR[(c, "MM-IMG")]["rule_holds_marginal"] == "True" for c in raw4) == 3)
def fval(m, t, prefix, col):
    return float(next(r[col] for r in FA if r["model"] == m and r["task"] == t and r["factor"].startswith(prefix)))


models = sorted({r["model"] for r in FA})
sem_img = [fval(m, t, "source: remove transcript", "disagreement_sem") > fval(m, t, "model", "disagreement_sem") for m in models for t in ("concepts", "relations")]
lex_img = {(m, t): fval(m, t, "source: remove transcript", "disagreement_lex") > fval(m, t, "model", "disagreement_lex") for m in models for t in ("concepts", "relations")}
claim("Matched-factor analogue: MM-IMG > model in 6/6 (semantic), 4/6 (lexical, Gemma the exception)",
      all(sem_img) and sum(lex_img.values()) == 4 and not lex_img[("Gemma-4-31B", "concepts")] and not lex_img[("Gemma-4-31B", "relations")])
claim("Matched-factor analogue: MM-TX <= model in 6/6 (semantic)",
      all(fval(m, t, "source: remove image", "disagreement_sem") <= fval(m, t, "model", "disagreement_sem") for m in models for t in ("concepts", "relations")))
claim("Matched-factor analogue: prompt, decoding, seed < model in 6/6 (semantic and lexical)",
      all(fval(m, t, f, c) < fval(m, t, "model", c) for m in models for t in ("concepts", "relations")
          for f in ("prompt wording", "decoding", "seed") for c in ("disagreement_sem", "disagreement_lex")))
E1 = runrows("exact_E1")
claim("E1 exact MM-IMG concepts: G U, I S, Q S", (E1[("MM-IMG", "G-concepts")]["verdict"], E1[("MM-IMG", "I-concepts")]["verdict"], E1[("MM-IMG", "Q-concepts")]["verdict"])
      == ("UNRESOLVED", "SOURCE", "SOURCE"))
claim("variant MM-IMG 4:0:2 at p95 and p99, both encoders", all(GR[(f"{e} | {p} | variant", "MM-IMG")]["SMU_marginal"] == "4:0:2" for e in ("mpnet", "bge") for p in ("p95", "p99")))
LLT = {"concepts": {"G": ["M/M", "U/U", "U/U, U/U", "S/S, S/S"], "I": ["S/U", "S/S", "S/S, S/S", "S/S, S/S"], "Q": ["S/S", "S/S", "S/S, S/S", "S/S, S/S"]},
       "relations": {"G": ["M/M", "U/U, U/U", "M/U, U/U", "S/S, S/S"], "I": ["U/U", "S/S, S/S", "S/S, S/S", "S/S, S/S"], "Q": ["S/S", "S/S, S/S", "S/S, S/S", "S/S, S/S"]}}
COLS = {"concepts": [["lexical N0 (published, term + category exact)"], ["exact E1 (term only)"],
                     ["mpnet p99 variant (term + category exact)", "bge p99 variant (term + category exact)"],
                     ["mpnet p99 primary (term only)", "bge p99 primary (term only)"]],
        "relations": [["exact N0c (s|p|o componentwise)"], ["mpnet p99 variant (component-wise)", "bge p99 variant (component-wise)"],
                      ["mpnet p99 variant, plain dot product (D1)", "bge p99 variant, plain dot product (D1)"],
                      ["mpnet p99 primary (one string)", "bge p99 primary (one string)"]]}
for task, cells in LLT.items():
    for c, want in cells.items():
        r = LL[("MM-IMG", f"{c}-{task}")]
        got = [", ".join(r[f"{x}: verdict marginal/simultaneous"] for x in grp) for grp in COLS[task]]
        claim(f"like-for-like MM-IMG {c}-{task}", got == want)
exN0c_M = LL[("MM-IMG", "G-concepts")]["exact N0c (term + category, componentwise)" + ": verdict marginal/simultaneous"] == "M/M"
claim("like-for-like: exact term+category (N0c) equals lexical for G-concepts", exN0c_M)


def add(*xs):
    return ":".join(str(sum(int(x.split(":")[i]) for x in xs)) for i in range(3))


for e in ("mpnet", "bge"):
    claim(f"matching effect alone: MM-IMG 4:0:2 ({e} p99 variant)",
          add(LC[("concepts", "MM-IMG", f"{e} p99 variant (term + category exact)")]["SMU_marginal"],
              LC[("relations", "MM-IMG", f"{e} p99 variant (component-wise)")]["SMU_marginal"]) == "4:0:2")
    claim(f"MM-TX keeps 0:5:1 ({e} p99 variant)",
          add(LC[("concepts", "MM-TX", f"{e} p99 variant (term + category exact)")]["SMU_marginal"],
              LC[("relations", "MM-TX", f"{e} p99 variant (component-wise)")]["SMU_marginal"]) == "0:5:1")
claim("plain dot product mpnet p99 variant MM-IMG 4:1:1", GR[("mpnet | p99 | variant | plain dot product (planned arithmetic, DEVIATIONS.md D1)", "MM-IMG")]["SMU_marginal"] == "4:1:1")
tc = {c: [r for r in TC if r["configuration"] == f"mpnet | p99 | {c}"] for c in ("primary", "variant")}
want = {("primary", "concepts"): ("0.025", "0.113", "0.601"), ("primary", "relations"): ("0.013", "0.097", "0.635"),
        ("variant", "concepts"): ("0.013", "0.073", "0.405"), ("variant", "relations"): ("0.0001", "0.0012", "0.160")}
for (c, task), (x, s_, jm) in want.items():
    r = next(r for r in tc[c] if r["cell"].endswith(task))
    claim(f"topic control table {c} {task}", close(r["chance_cross_lecture_model"], x) and close(r["chance_same_lecture_model"], s_) and close(r["J_model"], jm))
for c, (lo, hi) in {"primary": ("0.033", "0.132"), "variant": ("0.0002", "0.093")}.items():
    v = [float(r["chance_same_lecture_source"]) for r in tc[c]]
    claim(f"same-lecture source chance range {c}", close(min(v), lo) and close(max(v), hi))
claim("all J_source and J_model above same-lecture chance (CI > 0), both configurations",
      all(r["J_source_above_same_lecture_chance"] == "True" and float(r["model_ci95_low"]) > 0 for c in tc for r in tc[c]) and len(tc["primary"]) == len(tc["variant"]) == 18)
for m, (d, lo, hi) in {"I": ("0.195", "0.173", "0.216"), "G": ("0.241", "0.224", "0.259"), "Q": ("0.130", "0.106", "0.152")}.items():
    r = next(r for r in tc["primary"] if r["source_contrast"] == "TX-IMG" and r["cell"] == f"{m}-relations")
    claim(f"TX-IMG relations minus same-lecture chance {m} (Q lower bound: full precision 0.10648)",
          close(r["J_source_minus_same_lecture_chance"], d) and close(r["ci95_low"], lo) and close(r["ci95_high"], hi))
fold = [float(r["chance_same_lecture_source"]) / float(r["chance_cross_lecture_source"]) for r in tc["primary"]]
claim("same-lecture chance 4.3-7.5 fold (primary)", f"{min(fold):.1f}" == "4.3" and f"{max(fold):.1f}" == "7.5")
failed = [c for c, ok, _ in claims if not ok]
if "--claims-out" in sys.argv:
    with open(sys.argv[sys.argv.index("--claims-out") + 1], "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id", "claim (SEMANTIC_REPORT.md)", "evidence file and field (analysis/semantic/)", "status"])
        for i, (c, ok, src) in enumerate(claims, 1):
            w.writerow([f"S5.{i:02d}", c, src, "VERIFIED" if ok else "MISMATCH"])
check(f"S5 every number in SEMANTIC_REPORT.md recomputed from the result files ({len(claims)} claims)", not failed, "; ".join(failed[:6]))

# ------------------------------------------------------------------------------------------------------------ S6
try:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
except Exception:  # noqa: BLE001  (no git: use the files present)
    tracked = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
leak = [p for p in tracked if any(x in Path(p).name.lower() for x in ("near_threshold", "vocab.json", "embeddings.npy", ".npy", "example.json", "name_tokens"))]
we = [jl(SEM / "WORKED_EXAMPLE_SELECTION.json"), jl(SEM / "WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json")]
allowed = {"rule", "change_from_version_1", "step", "task", "kind", "pair", "model", "source", "lecture", "slide_id", "ocr_engine_at_export", "wordlist_sha256"}


def strings(o, key=None):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from strings(v, k)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v, key)
    elif isinstance(o, str):
        yield key, o


odd = [(k, v) for w in we for k, v in strings(w) if k not in allowed]
check("S6 no private analysis files tracked; worked-example selection holds numbers and identifiers only", not leak and not odd, str((leak + odd)[:5]))

# ------------------------------------------------------------------------------------------------------------ S7
PLAN_SHA256 = "ad0ac8bac7466c9f05cd18612091fc9d7cb167697e23164ca9956478de8a9a04"  # plan of development commit f19d7e0 (docs/CHANGES.md)
plan_ok = hashlib.sha256((SEM / "ANALYSIS_PLAN.md").read_bytes()).hexdigest() == PLAN_SHA256
alone = None
try:
    n_commits = int(subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    if n_commits > 1:  # development history present: the plan was also committed alone and is unchanged since
        plan_commit = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", "analysis/semantic/ANALYSIS_PLAN.md"],
                                     cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        files_in_plan_commit = subprocess.run(["git", "show", "--name-only", "--format=", plan_commit[-1]], cwd=ROOT,
                                              capture_output=True, text=True).stdout.split()
        alone = files_in_plan_commit == ["analysis/semantic/ANALYSIS_PLAN.md"]
except Exception:  # noqa: BLE001  (no git)
    pass
check("S7 ANALYSIS_PLAN.md is byte-identical to the analysis plan recorded before any semantic result was computed (an internal analysis plan, not registered with an external registry); SHA-256"
      + ("" if alone is None else "; committed alone in the development history"), plan_ok and alone is not False)

# ------------------------------------------------------------------------------------------------------------ S8
if FULL:
    for v in ("SEMANTIC_WS", "SEMANTIC_WORK"):
        assert os.environ.get(v) and Path(os.environ[v]).exists(), f"--full needs {v}"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "repo"
        shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        dsem = dst / "analysis" / "semantic"
        out = ["check_a.json", "check_b.json", "chance_baseline.csv", "floor_test.json", "validation_checks.md", "Fig_semantic_vs_lexical.pdf",
               "chance_baseline_same_lecture.csv", "semantic_topic_control.csv", "variant_checks.json", "tie_sensitivity.json"]
        out += [p.name for p in SEM.glob("semantic_*.csv")]
        for f in out:
            (dsem / f).unlink(missing_ok=True)
        okk, log = True, []
        for s in ("06_validate_exact", "07_checks_and_chance", "08_tables", "09_figure", "10_topic_control", "11_like_for_like",
                  "12_verify_variants", "13_tie_sensitivity"):
            r = subprocess.run([sys.executable, "-B", f"{s}.py"], cwd=dsem, capture_output=True, text=True)
            okk &= r.returncode == 0
            log.append(f"{s}:{r.returncode}")
        diff = [f for f in out if not (dsem / f).exists() or (dsem / f).read_bytes() != (SEM / f).read_bytes()]
        check(f"S8 post-run outputs regenerated byte-identically from the runs ({len(out)} files)", okk and not diff, " ".join(log) + " " + str(diff))

n = len(RESULTS)
print(f"\n{sum(RESULTS)}/{n} semantic tests passed")
sys.exit(0 if all(RESULTS) else 1)
