# Semantic-agreement analysis: methods in full

This file documents every computation behind the semantic-agreement results. The analysis plan,
`ANALYSIS_PLAN.md`, was recorded before any semantic result was computed (an internal analysis plan, not registered with an external registry). In the development history the plan was committed alone (development commit `f19d7e0`, 2026-12-23 19:37 UTC−5), before the thresholds and every result, and it has not changed since. Its SHA-256 is `ad0ac8bac7466c9f05cd18612091fc9d7cb167697e23164ca9956478de8a9a04` (checked by test S7; see `docs/CHANGES.md`, "What changed"). Every departure from it is listed in
`DEVIATIONS.md` and summarised in section 9. No model inference was run for this analysis: all agreement values are
computed from the existing 1,117-slide generation records.

## 1. Inputs

- **Records.** The P0 greedy generation records of the three models. For each model there are 1,117 slides × 3
  sources (MM, TX and IMG) × 2 tasks.
  - Concepts use a 512-token budget and relations a 1,024-token budget, as in the published analysis.
  - The records are read through the existing cohort harness (`xshim`, XCOHORT=1117) and the existing analysis
    library (`cclib`, `rlib`), which are imported unchanged.
  - Lecture 20 is added in memory, exactly as in the published 1,117-slide run.
  - `INPUT_FILES.csv` lists the 93 input files and `INPUT_INVENTORY.csv` lists 71 conditions; there are 84,095 records
    in total. The prompt-wording, seed and budget conditions are used only for the matched-factor analogue.
- **Parsing, validity and lexical normalization.** All three are the published code: the frozen `v3_metrics.is_valid`,
  `item_set` and `normalize_text`, and `cclib.set_index`.

## 2. Item sets and item text

Every item set is built by `cclib.set_index` with the arguments that the published normalization variants already use.

| Name | Concepts | Relations | Used for |
|---|---|---|---|
| N0 | `term category`, frozen normalization of the joined string | `subject predicate object`, joined | published lexical results; exact reproduction (check a) |
| E1 | frozen-normalized term only | n/a | semantic primary concept item; like-for-like exact baseline |
| N0c | `term\|category`, each normalized separately | `s\|p\|o`, each normalized separately | semantic primary relation item; both variants; like-for-like exact baseline |

The semantic configurations embed the following text:

- **Concepts, primary:** the E1 term.
- **Concepts, variant:** the N0c term. A pair is allowed only if the normalized categories are identical *and* the
  term cosine is at least τ.
- **Relations, primary:** the N0c triple, embedded as the single string `s | p | o`.
- **Relations, variant (component-wise):** s, p and o are embedded separately. A pair is allowed only if *each*
  component cosine is at least its own τ (τ_s, τ_p, τ_o). The matching weight is the mean of the three component
  cosines.

These rules were verified over every matched pair of the runs (`12_verify_variants.py`, `variant_checks.json`):

- In all six variant configurations, there are 0 concept matches across different categories and 0 matched triples
  with a component below its τ.
- One component, in bge at p95, lies 2×10⁻¹⁶ below τ when recomputed on its own. This is a floating-point tie at τ;
  see section 9, D5.
- **Positive controls.**
  - The category rule blocks 13,177–127,747 concept pairs whose term cosine is at least τ.
  - Under the primary (one-string) triple text, 36,939–48,916 matched triples have at least one component below its
    component τ.
  - So the variant rules are binding, not vacuous.

## 3. Encoders and similarity

| Encoder | Hugging Face repository | Pinned revision | Licence | Pooling | Dimensions |
|---|---|---|---|---|---|
| mpnet (primary) | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | Apache-2.0 | mean | 768 |
| bge (sensitivity) | `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | MIT | CLS | 1,024 |

- **Weights.** `02_download_encoders.py` downloads the weights at the pinned commit, and records the SHA-256 of every
  file in `ENCODERS.json`.
- **Embedding.** Done with `03_embed.py`, using sentence-transformers 3.3.1. Settings: `normalize_embeddings=True`,
  float32, batch size 256, no instruction prefix.
- **Vocabulary.** `01_vocabulary.py` builds it: 210,168 unique strings over all roles (`VOCABULARY_COUNTS.json`). The
  vocabulary and the embeddings are private, because they contain model-output text.
- **Similarity.** The cosine of the re-normalized float64 vectors.
  - D1: identical strings get exactly 1, and all values are clipped to [−1, 1].

## 4. Threshold calibration (`04_calibrate.py`, `THRESHOLDS.json`)

- **Null.** Item pairs from *different-lecture* slides.
  - The partner map π uses `numpy.random.default_rng(20260821)`. Slides are visited in manifest order, and each slide
    s gets one partner π(s), drawn uniformly from the slides of the other 22 lectures (candidates in manifest order).
    The SHA-256 of π is stored in `THRESHOLDS.json`.
  - For each model, the MM P0 greedy item set of s is compared with that of π(s), over every cross pair of items.
- **Sample sizes.** The pooled null covers all three models.

| Task | Slide pairs per model (I / G / Q) | Slide pairs | Item comparisons |
|---|---|---|---|
| Concepts | 1,101 / 1,081 / 1,018 | 3,200 | 307,376 |
| Triples, and each component (s, p, o) | 1,107 / 1,095 / 1,078 | 3,280 | 304,511 |

- **Thresholds.** τ is the p95, p99 or p999 quantile of the null (`numpy.quantile`, linear), kept at full float64
  precision. The primary threshold is p99.
- **Ties at 1.** In the predicate null, 1.36% of comparisons are between identical strings. So τ_p = 1 at p99 and
  p999 for both encoders, and τ_s = 1 at p999 (D1). With τ = 1 only identical normalized strings match.
- **Order.** The thresholds were committed in development commit `ba4f426` (2026-12-23 19:42 UTC−5), before any contrast was computed.

## 5. Matching rule and semantic Jaccard

- For a slide pair with item sets A and B, the allowed pairs are those with cosine ≥ τ (plus the variant rules).
- m is the size of the one-to-one maximum-weight matching over the allowed pairs. It is computed with the Hungarian
  algorithm (`scipy.optimize.linear_sum_assignment`, maximize=True, disallowed pairs given weight 0), counting only
  allowed matched pairs.
- J_sem = m / (|A| + |B| − m).
- With exact string equality in place of the cosine rule, J_sem equals the set Jaccard. Check (a) uses this.

## 6. Eligibility (unchanged from the published analysis)

`cclib.jmap_sets` applies the published rules:

- a slide pair is used only if both records are valid;
- co-empty pairs (both sets empty) are excluded;
- if exactly one set is empty, J = 0.

The semantic matcher keeps the same contract: it returns None for co-empty pairs and 0 when one set is empty. Only the
set-Jaccard function `cclib.jacc` is replaced, and nothing else in the published code path changes
(`05_run_config.py`).

## 7. Contrasts, bootstrap and verdicts (published code: script 13)

- **Contrast.** For each source contrast (MM–TX, MM–IMG, TX–IMG) and cell (model × task):
  Δ = J_source − J_model.
  - J_source is the mean over slides of the per-slide J between the two sources.
  - J_model under the primary comparator ("all-pairs mean") is the mean of the three MM model-pair J values.
  - Five other comparators are reported in `semantic_comparator_sensitivity.csv`.
  - The all-pairs-mean comparator was chosen in the published (lexical) analysis after inspecting the data. It is not
    pre-registered, and the published results label it as such. The semantic plan adopted it as given.
- **Bootstrap.** A lecture-cluster bootstrap with 23 clusters and B = 10,000 resamples.
  - Each resample draws 23 lectures with replacement (multinomial weights from `default_rng(20260821)`).
  - One shared weight matrix is used for every statistic of a run.
  - Each bootstrap mean is a ratio of slide sums (Σ weighted J / Σ weighted N).
  - Confidence intervals are 2.5–97.5% percentile intervals.
- **Verdict.**
  - SOURCE if the upper bound < 0;
  - MODEL if the lower bound > 0;
  - UNRESOLVED otherwise.
- **Simultaneous band.** Computed across the 6 cells of a contrast, for the all-pairs-mean and extremal comparators:
  - crit is the 95% quantile, over resamples, of max over cells of |Δ*_b − Δ| / se, where se is the bootstrap SD;
  - the band is Δ ± crit · se.
- **Common-slide version.** Uses only slides eligible for the source pair *and* all three model pairs.
- **Leave-one-lecture-out (LOLO).** 23 refits, each without one lecture, using 22-lecture weights; the result is the
  count of refits whose verdict equals the full-sample verdict.
- **Matched-factor analogue.** Script 11 is run unchanged, with the same semantic matcher.
- **Configurations.** 2 encoders × 3 thresholds × 2 item texts = 12 semantic runs, plus:
  - 4 plain-dot-product runs (D1);
  - 3 exact-matching runs (N0, E1 and N0c).
  - `runs/<name>/run_info_*.json` records each run, and `run_all.sh` gives the exact commands.

## 8. Chance baselines

- **Cross-lecture (specified in the analysis plan; `07_checks_and_chance.py`, `chance_baseline.csv`).**
  - For a source cell: J(A_a(s), A_b(π(s))), with π the calibration partner map.
  - For a model pair: J(A_m1(s), A_m2(π(s))).
  - Eligibility is as in section 6. The baseline is computed for every configuration, and for exact matching.
  - **Floor test** (TX–IMG relations, primary configuration; `floor_test.json`): J_sem − chance, with a
    lecture-cluster CI (one weight matrix).
- **Same-lecture (D2, added after the results; `10_topic_control.py`).**
  - Each slide gets one partner σ(s), drawn uniformly from the *other slides of the same lecture*. The draw uses a
    fresh `default_rng(20260821)`, with slides and candidates in manifest order.
  - Computation is as in the cross-lecture baseline, for mpnet at p99 with primary and variant item text, and for
    exact N0.
  - J_source − chance and J_model − chance are reported with lecture-cluster CIs (`semantic_topic_control.csv`).

## 9. Deviations from the frozen plan (full text in `DEVIATIONS.md`)

| ID | What | When | Effect on reported results |
|---|---|---|---|
| D1 | Identical strings get similarity exactly 1, values are clipped, and τ is kept at full precision (an earlier pass had rounded it) | before any contrast | The planned plain-dot-product results are also reported for the affected variant configurations (`semantic_robustness_grid.csv`) |
| D2 | Same-lecture chance baseline | after the results | Additional table only |
| D3 | Like-for-like verdict tables | after the results | A presentation of existing runs |
| D4 | Worked-example selection and export (`14_worked_example.py`) | after the results | Public output is numbers only (`WORKED_EXAMPLE_SELECTION.json`); the item text is private. Amended in version 2: the Lecture 10 exclusion, which had no documented justification, is removed. The chosen slide and all its numbers are unchanged (v1 kept as `WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json`) |
| D5 | Variant-rule verification (`12_verify_variants.py`) and tie-at-τ sensitivity (`13_tie_sensitivity.py`) | post-results verification audit | None. Exposure is limited to the p95 component-wise relation variant: 501 (mpnet) and 858 (bge) comparisons within 10⁻¹² of τ. With τ − 10⁻¹² the results are identical; with τ + 10⁻¹², 44 and 33 values change in the 4th decimal and no verdict changes |
| D6 | Venue-independent names (`SEMANTIC_WS`, `SEMANTIC_WORK`, `SEMANTIC_RAW_DOT`; descriptive table names) | 2026-12-27 | None. Naming only; every result file is byte-identical |

## 10. Validation (`validation_checks.md`)

- **(a)** Exact matching through the new code path reproduces all 13 published output files of scripts 13 and 11 byte
  for byte, the published E1 and N0c robustness rows, and the model-pair means 0.2769 and 0.0790.
- **(b)** Unit checks: 0 failures in 599,520 cases.
- **(c)** Chance baselines, as in section 8.
- **(d)** Near-threshold pairs are exported privately for the authors to read. They are not an annotation and not
  validation.
