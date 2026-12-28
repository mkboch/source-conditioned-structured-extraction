# Validation checks

All checks are defined in `ANALYSIS_PLAN.md` section 6; the numbers come from `check_a.json`, `check_b.json`, `chance_baseline.csv` and `floor_test.json`.

## (a) Exact-match reproduction (stop rule): **PASS**

Exact string equality was run through the same Hungarian code path, in place of the cosine rule.

- **N0 item sets, scripts 13 and 11:** 13/13 output files are byte-identical to the published 1,117 results. That covers `PRIMARY_COMPARATOR_RESULTS.csv` (the primary source-versus-model table and the contrasts), the script-13 log, all factor-agreement tables, the other script-11 outputs, and both bootstrap-frame logs.
- **Model-pair means:** concepts 0.2769, relations 0.079 (published: 0.2769 and 0.0790).
- **`E1_term_only_concepts_N0` rows of `NORMALIZATION_ROBUSTNESS.csv`:** 54 rows compared (J_source, J_model, delta_source_minus_model, ci95_low, ci95_high, verdict, N_source_pair, N_model_pairs), 0 mismatches.
- **`N0c_componentwise_check` rows of `NORMALIZATION_ROBUSTNESS.csv`:** 108 rows compared (J_source, J_model, delta_source_minus_model, ci95_low, ci95_high, verdict, N_source_pair, N_model_pairs), 0 mismatches.

## (b) Unit checks: **PASS**

| Check | Configurations | Cases | Failures |
|---|---|---|---|
| Identical non-empty sets give J_sem = 1 | 12 | 222984 | 0 |
| Different-lecture pairs with no pair at or above τ give 0 | 12 | 63000 | 0 |
| J_sem ≥ J_exact on the same sets, for every slide pair script 13 evaluates | 12 | 313512 | 0 |
| Co-empty gives None; one empty gives 0 | 12 | 24 | 0 |

## (c) Chance baseline: computed

- **Definition.** For every source-contrast cell, the mean J of slide s's set from one source against the set of its different-lecture partner π(s) from the other source. For every MM model pair, the same with the other model.
- **Coverage.** All 12 semantic configurations, plus exact matching on the N0 sets and on the semantic item sets.
- **Where the values are.** `chance_baseline.csv`. Every agreement value in the result tables has its baseline next to it.
- **TX–IMG relation floor test.** Primary configuration; `floor_test.json`:

| Model | J_lex (N0) | J_sem | J_sem chance | Difference [95% CI] | Off the floor |
|---|---|---|---|---|---|
| I | 0.0016 | 0.247 | 0.0086 | 0.2384 [0.2097, 0.2655] | yes |
| G | 0.0022 | 0.2984 | 0.0084 | 0.29 [0.2712, 0.3099] | yes |
| Q | 0.0005 | 0.1627 | 0.0057 | 0.1569 [0.1292, 0.1833] | yes |

## (d) Near-threshold examples: exported

- **What.** The 60 matched pairs just above τ and the 60 unmatched best candidates just below τ, per task (counts exported: {'concepts:above': 60, 'concepts:below': 60, 'triples:above': 60, 'triples:below': 60}).
- **Source.** The primary run (mpnet, τ = p99, primary item text), over distinct string pairs. Identical-string pairs are left out, because they are trivially matched.
- **Where.** `near_threshold_examples.csv`. The file holds model-output text, so it is kept out of version control (ANALYSIS_PLAN.md section 11).
- **Status.** It is for the authors to read. **It is not a human annotation and it is not validation.**
