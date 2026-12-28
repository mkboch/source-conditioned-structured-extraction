# Semantic-agreement robustness analysis: report

**Scope.** This analysis uses only the existing generation records; no new model generation was run. The plan
(`ANALYSIS_PLAN.md`) was committed alone before any semantic result was computed, in development commit `f19d7e0`. The calibrated
thresholds were committed before any contrast was computed, in development commit `ba4f426`. This public repository is a
single snapshot without that history; the plan's SHA-256 is pinned in test S7 (`docs/CHANGES.md`, "What changed"). Departures from the plan are
listed in `DEVIATIONS.md`:

- D1 (before any contrast): identical strings get similarity exactly 1, and τ is kept at full precision. The planned
  raw-dot variant is reported alongside.
- D2–D5 (after the results): the same-lecture chance control, the like-for-like tables, the worked-example selection,
  and the verification of the variant rules with the tie-at-τ sensitivity.
- D6 (naming only): venue-independent names for environment variables and tables. No number changes.

`METHODS.md` documents every computation.

**Primary configuration.**

- Encoder all-mpnet-base-v2, with τ at the p99 of the different-lecture null: 0.49098 for concepts, 0.46883 for triples.
- Item text: the concept term, and the relation as "s | p | o".
- Matching: Hungarian one-to-one matching.
- Statistics: the published comparator (all-pairs model mean), 10,000 lecture-cluster bootstrap resamples over 23
  clusters, and the published eligibility rules.

**Validation** (`validation_checks.md`).

- (a) Exact matching through the new code path reproduces all 13 published output files byte for byte. That includes
  the primary source-versus-model table, the contrasts and the model-pair means (0.2769 and 0.0790). It also reproduces the published E1 and N0c
  robustness rows.
- (b) Unit checks: 0 failures in 599,520 cases.
- (c) Chance baselines are in `chance_baseline.csv`.
- (d) Near-threshold pairs were exported for the authors to read. They are not an annotation and are not validation.

## Verdicts, all 18 cells

Read each entry as marginal / simultaneous verdict. M = MODEL, S = SOURCE, U = UNRESOLVED.

| Contrast | Cell | Lexical (published) | Semantic Δ [95% CI] | Semantic | Change |
|---|---|---|---|---|---|
| MM–TX | I-concepts | M / M | 0.042 [0.025, 0.060] | M / M | — |
| MM–TX | G-concepts | M / M | 0.086 [0.063, 0.110] | M / M | — |
| MM–TX | Q-concepts | U / U | 0.040 [0.021, 0.061] | M / M | **U→M** |
| MM–TX | I-relations | M / M | 0.023 [0.003, 0.045] | M / U | **simultaneous M→U** (LOLO 19/23) |
| MM–TX | G-relations | M / M | −0.007 [−0.023, 0.010] | U / U | **M→U** |
| MM–TX | Q-relations | M / M | 0.083 [0.067, 0.099] | M / M | — |
| MM–IMG | I-concepts | S / U | −0.151 [−0.176, −0.127] | S / S | **simultaneous U→S** |
| MM–IMG | G-concepts | M / M | −0.115 [−0.151, −0.082] | S / S | **M→S** |
| MM–IMG | Q-concepts | S / S | −0.165 [−0.184, −0.144] | S / S | — |
| MM–IMG | I-relations | U / U | −0.258 [−0.314, −0.207] | S / S | **U→S** |
| MM–IMG | G-relations | M / M | −0.131 [−0.162, −0.101] | S / S | **M→S** |
| MM–IMG | Q-relations | S / S | −0.423 [−0.462, −0.388] | S / S | — |
| TX–IMG | all 6 cells | S / S | from −0.290 to −0.472 | S / S | — |

**Verdict counts (S:M:U), lexical → semantic.**

| Contrast | Marginal | Simultaneous |
|---|---|---|
| MM–TX | 0:5:1 → 0:5:1 | 0:5:1 → 0:4:2 |
| MM–IMG | 3:2:1 → 6:0:0 | 2:2:2 → 6:0:0 |
| TX–IMG | 6:0:0 → 6:0:0 | 6:0:0 → 6:0:0 |

Semantic matching raises the model-pair agreement far more than most source agreements. J_model goes from 0.277 to
0.601 for concepts and from 0.079 to 0.635 for relations. Under lexical matching, the model-pair relation agreement
sits near the floor, and that made the MM–IMG model disagreement look as large as the source effect.

## TX–IMG relation floor versus chance

The lexical values are 0.0005–0.0022, at the floor. Under semantic matching the relation agreement is well above
chance for all three models (`floor_test.json`). Each line gives J_sem, the chance baseline, and the difference with
its lecture-cluster 95% CI:

- **InternVL3:** J_sem 0.247; chance 0.009; difference 0.238 [0.210, 0.266].
- **Gemma:** J_sem 0.298; chance 0.008; difference 0.290 [0.271, 0.310].
- **Qwen:** J_sem 0.163; chance 0.006; difference 0.157 [0.129, 0.183].

So the unimodal outputs do share relations, which exact strings miss. Even so, TX–IMG remains far below
model-pair agreement, which is 0.635.

## Do the main conclusions hold?

- **TX–IMG is source-dominated: holds.** It holds in all 12 configurations of the grid of
  {mpnet, bge} × {p95, p99, p999} × {primary, variant} item text. It also holds in all 4 raw-dot runs, under all 6
  comparators (`semantic_comparator_sensitivity.csv`), and in leave-one-lecture-out (LOLO: 23/23).
- **MM–TX is mostly model-dominated: holds, less firmly.** The primary result is 0:5:1, simultaneous 0:4:2. The rule
  holds in 10 of 12 grid configurations; it fails at p999 with primary item text, for both encoders (0:3:3). It holds under 4
  of 6 comparators. The single-pair comparators InternVL3–Gemma (1:2:3) and InternVL3–Qwen (1:4:1) each give
  one SOURCE cell, G-relations. The lexical InternVL3–Gemma comparator also gave one SOURCE cell (1:5:0).
- **MM–IMG is mixed: does not hold.** Under the primary configuration all six cells are SOURCE. The finding is
  robust: 6:0:0 under all 6 comparators, and SOURCE in 23/23 leave-one-out refits. In the grid, "mixed" appears only
  at p999 with variant item text (4:2:0 for both encoders), and in 3 of the 4 raw-dot runs.

  The lexical "mixed" verdict therefore depends on exact-string matching. The supported statement is that removing
  the transcript changes the outputs more than switching models does.
- **Matched-factor analogue** (`semantic_factor_agreement.csv`).
  - Under semantic matching, removing the transcript (MM vs IMG) causes more disagreement than switching models, for
    all 3 models × 2 tasks. Under lexical matching this was true for only 4 of 6; Gemma was the exception.
  - Removing the image (MM vs TX) is about equal to or below the model disagreement in all 6.
  - Prompt wording, decoding and seed remain below model disagreement in all 6, as in the lexical analysis.

**Caveat on the concept item text.** The primary semantic concept text is the term only, while the published lexical
N0 sets use term + category. Exact matching on term-only sets (E1, a like-for-like exact baseline) already moves
MM–IMG concepts to: G UNRESOLVED, I SOURCE, Q SOURCE. So part of the G-concepts change comes from dropping the
category, not from semantic matching. The "term + category exact" variant (MM–IMG 4:0:2 at p95/p99) shows that
SOURCE still dominates when the category is kept. The like-for-like tables below separate the two effects.

## Like-for-like tables: item text versus matching rule (D3, added after the results)

These tables lay out results that were already computed. Each entry gives the MM–IMG verdict as marginal /
simultaneous. The full 18-cell tables are in `semantic_like_for_like_concepts.csv`,
`semantic_like_for_like_relations.csv` and `semantic_like_for_like_counts.csv`.

**Concepts**

| Cell | Exact, term + category (= lexical) | Exact, term only | Semantic, term + category (mpnet / bge) | Semantic, term only (mpnet / bge) |
|---|---|---|---|---|
| G | M / M | U / U | U / U, U / U | S / S, S / S |
| I | S / U | S / S | S / S, S / S | S / S, S / S |
| Q | S / S | S / S | S / S, S / S | S / S, S / S |

**Relations**

| Cell | Exact, component-wise | Semantic, component-wise (mpnet / bge) | Same, plain dot product (mpnet / bge) | Semantic, one string (mpnet / bge) |
|---|---|---|---|---|
| G | M / M | U / U, U / U | M / U, U / U | S / S, S / S |
| I | U / U | S / S, S / S | S / S, S / S | S / S, S / S |
| Q | S / S | S / S, S / S | S / S, S / S | S / S, S / S |

- **Matching effect alone.** Keeping the category and the per-component rule, and changing only the match from exact
  to semantic, moves G-concepts and G-relations from MODEL to UNRESOLVED. I-relations moves from UNRESOLVED to SOURCE.
  MM–IMG becomes 4:0:2, with no MODEL cell.
  - The one exception is the planned plain-dot-product result for mpnet (D1), where G-relations stays MODEL on the
    marginal interval (4:1:1).
- **Item-text effect.** Dropping the category, or embedding the triple as one string, moves the remaining
  UNRESOLVED cells to SOURCE.
- **Conclusion.** The loss of the MODEL verdicts in MM–IMG comes mainly from the matching rule. The item text then
  strengthens SOURCE.
- **Other contrasts.**
  - TX–IMG is SOURCE in every column.
  - MM–TX keeps 0:5:1 under both like-for-like variants. Its two primary-configuration changes come from the item
    text:
    - Q-concepts becomes MODEL only once the category is dropped;
    - G-relations becomes UNRESOLVED only under one-string triples.

## Topic-matched chance control (D2, extra analysis added after the results)

The planned chance baseline pairs each slide with a slide from a different lecture. This control pairs each slide
with another slide of the same lecture instead, so both sides cover the same topic. It uses mpnet at p99; τ and all
primary results are unchanged. The values are in `semantic_topic_control.csv` and `chance_baseline_same_lecture.csv`.

| Item text | Cross-lecture chance | Same-lecture chance | Model-pair J (all-pairs mean) |
|---|---|---|---|
| Primary, concepts | 0.025 | 0.113 | 0.601 |
| Primary, relations | 0.013 | 0.097 | 0.635 |
| Variant, concepts | 0.013 | 0.073 | 0.405 |
| Variant, relations | 0.0001 | 0.0012 | 0.160 |

The chance columns are model-pair values. For the source cells, same-lecture chance ranges from 0.033 to 0.132
(primary) and from 0.0002 to 0.093 (variant).

- **Above same-lecture chance.** In both configurations, all 18 J_source values and both J_model values lie above the
  same-lecture chance; every 95% CI is above 0.
- **TX–IMG relations** (primary), J_sem minus same-lecture chance:
  - InternVL3: 0.195 [0.173, 0.216];
  - Gemma: 0.241 [0.224, 0.259];
  - Qwen: 0.130 [0.106, 0.152].
- **Effect on the conclusions.** For the primary item text, the control raises the chance level 4.3–7.5 fold. It does not alter any of the
  conclusions above. The verdicts compare J_source with J_model directly, so they do not use either baseline.

## Environment

- **Analysis interpreter:** Python 3.13.11 with numpy 2.2.6, scipy 1.18.0 and matplotlib 3.11.0. This is the same
  interpreter that reproduced the published results.
- **Encoder interpreter:** Python 3.10.20 with torch 2.6.0+cu124, transformers 4.46.3, sentence-transformers 3.3.1
  and numpy 1.26.4.
- **Encoders:**
  - `sentence-transformers/all-mpnet-base-v2` at `e8c3b32edf5434bc2275fc9bab85f82640a19130` (Apache-2.0);
  - `BAAI/bge-large-en-v1.5` at `d4aa6901d3a41ba39fb536a557fa166f842b0e09` (MIT);
  - both with float32, L2-normalised, no instruction prefix. The SHA-256 of every file is in `ENCODERS.json`.
- **Hardware:** 1 × NVIDIA H100 80GB HBM3 (driver 610.43.02) for embedding; an Intel Xeon Platinum 8468 host with
  192 CPUs.
- **Runtime.** These are the measured wall-clock times of a clean-room reproduction on 2026-12-27: a fresh clone, a
  new workspace and private directory, the encoders re-downloaded, and `run_all.sh` run sequentially. The total was
  17 min.
  - Download both encoders and embed 210,168 unique strings: 134 s. Embedding alone took mpnet 31.7 s and bge
    79.9 s; the original run took 31.7 s and 78.8 s.
  - Inventory and vocabulary: 18 s. Threshold calibration: 13 s.
  - The three exact runs: 96 s. The primary run (scripts 13 and 11): 59 s.
  - The other 15 semantic and plain-dot-product runs: 29–36 s each, 482 s in total.
  - Checks and the cross-lecture chance baseline: 91 s. Tables and figure: 2 s. Same-lecture control: 15 s.
  - Variant verification: 47 s. Tie sensitivity: 44 s. Worked example: 11 s.
- **Clean-room result.** Every committed file of `analysis/semantic/` was reproduced byte for byte. That covers the
  re-downloaded encoder hashes, both embedding matrices, the thresholds, all 19 runs including their bootstrap logs,
  the tables, the figure and the worked-example selection. The only exception is the recorded wall-clock `seconds`
  field in the 19 `run_info` files.
- **Worked example, version 2.** The clean room ran version 1 of the selection rule. Version 2, which drops the
  Lecture 10 exclusion (D4), was run afterwards on the clean room's own OCR and workspace. It reproduced the committed
  `WORKED_EXAMPLE_SELECTION.json` byte for byte.

**Repository.** `SHA256SUMS.txt` lists every file of `analysis/semantic/`. `tests/run_semantic_tests.py` checks this
analysis, including every number in this report. No published 1,117-slide result, table or figure was modified.

## Corrections (post-results verification audit, 2026-12-27)

Two numbers in earlier versions of this report were rounded twice: first to the 4 decimals stored in the result
files, then to 3 decimals. They have been re-rounded from full precision. The stored results are unchanged.

| Where | Was | Corrected | Full precision |
|---|---|---|---|
| Semantic J_model, concepts (all-pairs mean), in the verdict section and the topic-control table | 0.602 | 0.601 | 0.60149 |
| Qwen TX–IMG relations minus same-lecture chance, lower 95% bound | 0.107 | 0.106 | 0.10648 |

Two other values that sit on a stored 4-decimal "…5" were checked at full precision and are correct:

- 0.045, the upper bound of InternVL3 MM–TX relations (full precision 0.044528);
- 0.266, the upper bound of the InternVL3 floor test (full precision 0.265501).

The verdict counts were also re-described as "grid configurations" rather than "grid cells".
