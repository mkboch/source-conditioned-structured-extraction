#!/usr/bin/env python3
"""Result tables, robustness grid, validation report and near-threshold export (ANALYSIS_PLAN.md sections 6-8, 10).

Reads only: runs/*/ (outputs of scripts 13 and 11 per configuration), check_a.json, check_b.json, chance_baseline.csv,
floor_test.json, THRESHOLDS.json, the published 1,117 results (lexical reference) and, for the private export, the
near-threshold pairs collected during the primary run ($SEMANTIC_WORK). No statistic is recomputed here."""
import csv
import json
import os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1] / "results/cohort_1117/computational_evidence"
ENCS, PCTS, TEXTS = ("mpnet", "bge"), ("p95", "p99", "p999"), ("primary", "variant")
PRIMARY = "sem_mpnet_p99_primary"
CONTRASTS = ("MM-TX", "MM-IMG", "TX-IMG")
COMPS = ("extremal_sensitivity", "mean_focal_pairs", "all_pairs_mean", "pair_IG", "pair_IQ", "pair_GQ")
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
key = lambda r: (r["source_contrast"], r["comparator"], r["cell"])


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(HERE / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pcr(run):
    return {key(r): r for r in rd(HERE / "runs" / run / "results/PRIMARY_COMPARATOR_RESULTS.csv")}


def log13(run):
    return json.load(open(HERE / "runs" / run / "logs/13_primary_comparator_log.json"))


LEX = {key(r): r for r in rd(PUB / "results/PRIMARY_COMPARATOR_RESULTS.csv")}
LEXLOG = json.load(open(PUB / "logs/13_primary_comparator_log.json"))
SEM = pcr(PRIMARY)
SEMLOG = log13(PRIMARY)
EX = {"concepts": pcr("exact_E1"), "relations": pcr("exact_N0c")}          # like-for-like exact (primary item sets)
EXLOG = {"concepts": log13("exact_E1"), "relations": log13("exact_N0c")}
CH = rd(HERE / "chance_baseline.csv")
chance = {(r["configuration"], r["kind"], r["task"], r["pair_or_contrast"], r["model"]): r for r in CH}
TAU = json.load(open(HERE / "THRESHOLDS.json"))
task_of = lambda cell: "concepts" if cell.endswith("concepts") else "relations"
cells = sorted({k[2] for k in SEM})

# ------------------------------------------------------------------ primary source-versus-model table analogue
rows = []
for sp in CONTRASTS:
    for c in cells:
        s, l, e = SEM[(sp, "all_pairs_mean", c)], LEX[(sp, "all_pairs_mean", c)], EX[task_of(c)][(sp, "all_pairs_mean", c)]
        m, t = c.split("-")
        rows.append({"source_contrast": sp, "model": m, "task": t, "J_sem": s["J_source"], "N": s["N_source_pair"],
                     "J_sem_chance": chance[("mpnet | p99 | primary", "source contrast", t, sp, m)]["J_chance"],
                     "J_lex_N0_published": l["J_source"], "N_lex": l["N_source_pair"],
                     "J_exact_same_item_set": e["J_source"],
                     "J_exact_chance_same_item_set": chance[("exact | primary item sets", "source contrast", t, sp, m)]["J_chance"],
                     "J_lex_N0_chance": chance[("exact | N0 (published lexical)", "source contrast", t, sp, m)]["J_chance"],
                     "item_set": "E1 (term)" if t == "concepts" else "N0c (s | p | o)"})
write("semantic_source_agreement.csv", rows)

# ------------------------------------------------------------------ model pairs
rows = []
for t, tk in (("concepts", "concepts"), ("relations", "triples")):
    Ns = SEM[("MM-TX", "all_pairs_mean", f"I-{t}")]["N_model_pairs"].split("/")
    for i, p in enumerate(("IG", "IQ", "GQ")):
        rows.append({"task": t, "model_pair": f"{p[0]}-{p[1]}", "J_sem": SEMLOG["model_pair_J_full_cohort"][tk][p], "N": Ns[i],
                     "J_sem_chance": chance[("mpnet | p99 | primary", "model pair (MM, P0)", t, f"{p[0]}-{p[1]}", "")]["J_chance"],
                     "J_lex_N0_published": LEXLOG["model_pair_J_full_cohort"][tk][p],
                     "J_exact_same_item_set": EXLOG[t]["model_pair_J_full_cohort"][tk][p],
                     "J_lex_N0_chance": chance[("exact | N0 (published lexical)", "model pair (MM, P0)", t, f"{p[0]}-{p[1]}", "")]["J_chance"]})
    rows.append({"task": t, "model_pair": "all-pairs mean", "J_sem": SEM[("MM-TX", "all_pairs_mean", f"I-{t}")]["J_model"],
                 "N": "/".join(Ns), "J_sem_chance": chance[("mpnet | p99 | primary", "model pairs, all-pairs mean", t, "all pairs", "")]["J_chance"],
                 "J_lex_N0_published": LEX[("MM-TX", "all_pairs_mean", f"I-{t}")]["J_model"],
                 "J_exact_same_item_set": EX[t][("MM-TX", "all_pairs_mean", f"I-{t}")]["J_model"],
                 "J_lex_N0_chance": chance[("exact | N0 (published lexical)", "model pairs, all-pairs mean", t, "all pairs", "")]["J_chance"]})
write("semantic_model_pairs.csv", rows)

# ------------------------------------------------------------------ primary deltas, side by side with lexical
rows, changed = [], []
for sp in CONTRASTS:
    for c in cells:
        s, l = SEM[(sp, "all_pairs_mean", c)], LEX[(sp, "all_pairs_mean", c)]
        r = {"source_contrast": sp, "cell": c, "J_source_sem": s["J_source"], "J_model_sem": s["J_model"],
             "delta_sem": s["delta_source_minus_model"], "ci95_low_sem": s["ci95_low"], "ci95_high_sem": s["ci95_high"],
             "verdict_sem": s["verdict"], "simultaneous_crit_sem": s["simultaneous_crit"], "simul_low_sem": s["simul_low"],
             "simul_high_sem": s["simul_high"], "simul_verdict_sem": s["simul_verdict"],
             "common_slide_N_sem": s["common_slide_N"], "common_slide_delta_sem": s["common_slide_delta"],
             "common_slide_verdict_sem": s["common_slide_verdict"], "LOLO_same_verdict_sem": s["LOLO_same_verdict"],
             "N_source_pair": s["N_source_pair"], "N_model_pairs": s["N_model_pairs"],
             "delta_lex": l["delta_source_minus_model"], "ci95_low_lex": l["ci95_low"], "ci95_high_lex": l["ci95_high"],
             "verdict_lex": l["verdict"], "simul_low_lex": l["simul_low"], "simul_high_lex": l["simul_high"],
             "simul_verdict_lex": l["simul_verdict"],
             "verdict_changed": s["verdict"] != l["verdict"], "simul_verdict_changed": s["simul_verdict"] != l["simul_verdict"]}
        rows.append(r)
write("semantic_primary_deltas.csv", rows)
PRIM = rows

# ------------------------------------------------------------------ comparator sensitivity (marginal)
smu = lambda vs: f"{sum(v == 'SOURCE' for v in vs)}:{sum(v == 'MODEL' for v in vs)}:{sum(v == 'UNRESOLVED' for v in vs)}"
rows = []
for mk in COMPS:
    for sp in CONTRASTS:
        sv = [SEM[(sp, mk, c)]["verdict"] for c in cells]
        lv = [LEX[(sp, mk, c)]["verdict"] for c in cells]
        r = {"comparator": mk, "source_contrast": sp, "semantic_SMU_marginal": smu(sv), "lexical_SMU_marginal": smu(lv),
             "cells_changed": ";".join(c for c, a, b in zip(cells, sv, lv) if a != b)}
        for c in cells:
            x = SEM[(sp, mk, c)]
            r[f"{c}: delta [CI] verdict"] = f"{x['delta_source_minus_model']} [{x['ci95_low']}, {x['ci95_high']}] {x['verdict']}"
        rows.append(r)
write("semantic_comparator_sensitivity.csv", rows)

# ------------------------------------------------------------------ matched-factor table (factor-agreement analogue)
FL = {(r["block"], r["model"], r["task"], r["factor"]): r for r in rd(PUB / "results/FACTOR_AGREEMENT_FULL.csv")}
rows = []
for r in rd(HERE / "runs" / PRIMARY / "results/FACTOR_AGREEMENT_FULL.csv"):
    l = FL[(r["block"], r["model"], r["task"], r["factor"])]
    rows.append({"block": r["block"], "model": r["model"], "task": r["task"], "factor": r["factor"], "n_pairs_averaged": r["n_pairs_averaged"],
                 "N_common_slides": r["N_common_slides"], "N_common_slides_lex": l["N_common_slides"],
                 "disagreement_sem": r["mean_disagreement_common"], "ci95_low_sem": r["ci95_low"], "ci95_high_sem": r["ci95_high"],
                 "disagreement_lex": l["mean_disagreement_common"], "ci95_low_lex": l["ci95_low"], "ci95_high_lex": l["ci95_high"]})
write("semantic_factor_agreement.csv", rows)
FPL = {(r["block"], r["model"], r["task"], r["factor_a"], r["factor_b"]): r for r in rd(PUB / "results/FACTOR_AGREEMENT_FULL_PAIRWISE.csv")}
rows = []
for r in rd(HERE / "runs" / PRIMARY / "results/FACTOR_AGREEMENT_FULL_PAIRWISE.csv"):
    l = FPL[(r["block"], r["model"], r["task"], r["factor_a"], r["factor_b"])]
    rows.append({**{k: r[k] for k in ("block", "model", "task", "factor_a", "factor_b", "N_common_slides")},
                 "diff_sem": r["diff_disagreement_a_minus_b"], "ci95_low_sem": r["ci95_low"], "ci95_high_sem": r["ci95_high"],
                 "direction_sem": r["direction"], "diff_lex": l["diff_disagreement_a_minus_b"], "direction_lex": l["direction"],
                 "direction_changed": r["direction"] != l["direction"]})
write("semantic_factor_agreement_pairwise.csv", rows)


# ------------------------------------------------------------------ robustness grid + pre-specified conclusion rules
def counts(pc, col):
    return {sp: Counter(pc[(sp, "all_pairs_mean", c)][col] for c in cells) for sp in CONTRASTS}


def rules(cn):
    return {"image_removal_mostly_model": cn["MM-TX"]["MODEL"] >= 4 and cn["MM-TX"]["SOURCE"] == 0,
            "transcript_removal_mixed": cn["MM-IMG"]["SOURCE"] >= 1 and cn["MM-IMG"]["MODEL"] >= 1,
            "unimodal_swap_source": cn["TX-IMG"]["SOURCE"] >= 4 and cn["TX-IMG"]["MODEL"] == 0}


grid = []
configs = [("lexical N0 (published)", None, LEX)] + [(f"{e} | {p} | {x}", f"sem_{e}_{p}_{x}", None) for e in ENCS for p in PCTS for x in TEXTS] \
    + [(f"{e} | {p} | variant | plain dot product (planned arithmetic, DEVIATIONS.md D1)", f"rawdot_{e}_{p}_variant", None)
       for e in ENCS for p in ("p99", "p999")]
for lab, run, pc in configs:
    pc = pc or pcr(run)
    cm, cs = counts(pc, "verdict"), counts(pc, "simul_verdict")
    rm, rs = rules(cm), rules(cs)
    for sp in CONTRASTS:
        chlab = lab.split(" | plain")[0] if run else "exact | N0 (published lexical)"
        ch = [r for r in CH if r["configuration"] == chlab and r["kind"] == "source contrast" and r["pair_or_contrast"] == sp]
        grid.append({"configuration": lab, "primary_configuration": run == PRIMARY, "source_contrast": sp,
                     "SMU_marginal": f"{cm[sp]['SOURCE']}:{cm[sp]['MODEL']}:{cm[sp]['UNRESOLVED']}",
                     "SMU_simultaneous": f"{cs[sp]['SOURCE']}:{cs[sp]['MODEL']}:{cs[sp]['UNRESOLVED']}",
                     "mean_J_source_6_cells": round(sum(float(pc[(sp, 'all_pairs_mean', c)]["J_source"]) for c in cells) / 6, 4),
                     "mean_chance_J_source_6_cells": round(sum(float(r["J_chance"]) for r in ch) / len(ch), 4) if ch else "",
                     "rule_holds_marginal": {"MM-TX": rm["image_removal_mostly_model"], "MM-IMG": rm["transcript_removal_mixed"],
                                             "TX-IMG": rm["unimodal_swap_source"]}[sp],
                     "rule_holds_simultaneous": {"MM-TX": rs["image_removal_mostly_model"], "MM-IMG": rs["transcript_removal_mixed"],
                                                 "TX-IMG": rs["unimodal_swap_source"]}[sp]})
write("semantic_robustness_grid.csv", grid)

# ------------------------------------------------------------------ near-threshold export (private; not version-controlled)
near_n = {}
raw = Path(os.environ["SEMANTIC_WORK"]) / "runs" / PRIMARY / "near_threshold_raw.json"
if raw.exists():
    near = json.load(open(raw))
    out = []
    for t, d in near.items():
        tau = TAU["encoders"]["mpnet"][t]["item"]["tau"]["p99"]
        for kind, rev in (("above", False), ("below", True)):
            seen, sel = set(), []
            for a_, b_, v in sorted(d[kind], key=lambda x: (x[2], x[0], x[1]), reverse=rev):
                u = tuple(sorted((a_, b_)))
                if u in seen or a_ == b_:
                    continue
                seen.add(u)
                sel.append((a_, b_, v))
                if len(sel) == 60:
                    break
            near_n[f"{t}:{kind}"] = len(sel)
            for a_, b_, v in sel:
                out.append({"task": "concepts" if t == "concepts" else "relations",
                            "kind": "matched, just above tau" if kind == "above" else "unmatched best candidate, just below tau",
                            "item_A": a_, "item_B": b_, "cosine": round(v, 6), "tau": round(tau, 6), "cosine_minus_tau": round(v - tau, 6),
                            "note": "for the authors to read; NOT a human annotation and NOT validation"})
    write("near_threshold_examples.csv", out)

# ------------------------------------------------------------------ validation_checks.md
A = json.load(open(HERE / "check_a.json"))
B = json.load(open(HERE / "check_b.json"))
F = json.load(open(HERE / "floor_test.json"))
ok = lambda x: "**PASS**" if x else "**FAIL**"
L = ["# Validation checks", "",
     "All checks are defined in `ANALYSIS_PLAN.md` section 6; the numbers come from `check_a.json`, `check_b.json`, "
     "`chance_baseline.csv` and `floor_test.json`.", "",
     f"## (a) Exact-match reproduction (stop rule): {ok(A['PASS'])}", "",
     "Exact string equality was run through the same Hungarian code path, in place of the cosine rule.", "",
     "- **N0 item sets, scripts 13 and 11:** "
     f"{sum(A['byte_identical'].values())}/{len(A['byte_identical'])} output files are byte-identical to the published "
     "1,117 results. That covers `PRIMARY_COMPARATOR_RESULTS.csv` (the primary source-versus-model table and the contrasts), the script-13 log, all "
     "factor-agreement tables, the other script-11 outputs, and both bootstrap-frame logs.",
     f"- **Model-pair means:** concepts {A['model_pair_means']['concepts'][0]}, relations "
     f"{A['model_pair_means']['relations'][0]} (published: 0.2769 and 0.0790).",
     *[f"- **`{k}` rows of `NORMALIZATION_ROBUSTNESS.csv`:** {v['rows_compared']} rows compared "
       f"({', '.join(v['columns'])}), {len(v['mismatches'])} mismatches."
       for k, v in A["normalization_rows"].items()], "",
     f"## (b) Unit checks: {ok(B['PASS'])}", "",
     "| Check | Configurations | Cases | Failures |", "|---|---|---|---|",
     *[f"| {name} | {len(B[k])} | {sum(list(v.values())[0] for v in B[k].values())} | {sum(v['failures'] for v in B[k].values())} |"
       for k, name in (("identical_sets_give_1", "Identical non-empty sets give J_sem = 1"),
                       ("no_allowed_pair_gives_0", "Different-lecture pairs with no pair at or above τ give 0"),
                       ("J_sem_ge_J_exact", "J_sem ≥ J_exact on the same sets, for every slide pair script 13 evaluates"))],
     f"| Co-empty gives None; one empty gives 0 | {len(B['edge_cases'])} | {2 * len(B['edge_cases'])} | "
     f"{sum(not x for v in B['edge_cases'].values() for d in v.values() for x in d.values())} |", "",
     "## (c) Chance baseline: computed", "",
     "- **Definition.** For every source-contrast cell, the mean J of slide s's set from one source against the set of "
     "its different-lecture partner π(s) from the other source. For every MM model pair, the same with the other model.",
     "- **Coverage.** All 12 semantic configurations, plus exact matching on the N0 sets and on the semantic item sets.",
     "- **Where the values are.** `chance_baseline.csv`. Every agreement value in the result tables has its baseline "
     "next to it.",
     "- **TX–IMG relation floor test.** Primary configuration; `floor_test.json`:", "",
     "| Model | J_lex (N0) | J_sem | J_sem chance | Difference [95% CI] | Off the floor |", "|---|---|---|---|---|---|",
     *[f"| {m} | {v['J_lex_N0']} | {v['J_sem']} | {v['J_sem_chance']} | {v['difference']} [{v['ci95'][0]}, {v['ci95'][1]}] | "
       f"{'yes' if v['lifted_off_floor'] else 'no'} |" for m, v in F["per_model"].items()], "",
     "## (d) Near-threshold examples: exported", "",
     "- **What.** The 60 matched pairs just above τ and the 60 unmatched best candidates just below τ, per task "
     f"(counts exported: {near_n or 'not available in this checkout'}).",
     "- **Source.** The primary run (mpnet, τ = p99, primary item text), over distinct string pairs. Identical-string "
     "pairs are left out, because they are trivially matched.",
     "- **Where.** `near_threshold_examples.csv`. The file holds model-output text, so it is kept out of version "
     "control (ANALYSIS_PLAN.md section 11).",
     "- **Status.** It is for the authors to read. **It is not a human annotation and it is not validation.**", ""]
(HERE / "validation_checks.md").write_text("\n".join(L))
print("tables written; near-threshold:", near_n)
