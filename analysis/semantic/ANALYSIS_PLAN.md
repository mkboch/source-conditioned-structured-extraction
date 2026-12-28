# Semantic-agreement robustness analysis: analysis plan

Status: **fixed before any semantic result was computed.** This file is committed on its own. After that commit it
is not edited. Any departure is recorded in `DEVIATIONS.md`, with its reason, and the result under this plan is
reported as well.

Scope: analysis only. No model generation of any kind. The only inputs are the existing generation records of the
1,117-slide cohort. The only new component is the item-matching function (section 5). Eligibility, the lecture-cluster
bootstrap, the simultaneous bands, the comparator definitions and the factor-agreement code are the existing,
published code, run unchanged.

## 1. Inputs

- **Records.** The generation records listed in `INPUT_FILES.csv` (93 files, 84,095 records). They are read from a
  workspace materialized with `tools/setup_workspace.py --records-from` (303 withheld record files, each checked
  against `RECORDS_MANIFEST.csv`). Per condition, `INPUT_INVENTORY.csv` gives the records, Lecture 20 records, valid
  records and valid-empty records (71 conditions). Both files were produced by `00_inventory.py` before this plan was
  written; they contain counts only.
- **P0, greedy, three sources × three models × two tasks.** Concepts at 512 tokens, relations at 1,024 tokens. Every one
  of the 18 conditions has a record for all 1,117 slides (55 of them from Lecture 20).
- **Matched-factor conditions at MM.** P1 and P2 (greedy), seeds S1–S3 at T = 0.7, the Qwen deterministic rerun, and the
  512-token relation budget. These are all the conditions of script 11. Its Human-100 block (T = 1.0) is also computed
  but is not part of the reported analysis.
- **Cohort.** 1,117 slides in 23 lectures, through the existing cohort harness
  (`workspace/complete_cohort_extension/scripts/analysis_harness/xshim.py`, `XCOHORT=1117`). The harness adds
  Lecture 20 records in memory and draws the 23-lecture bootstrap frame, exactly as in the published 1,117 run.
- **Parsing, validity and normalization.** All come from the published code (`cclib.set_index`, `v3_metrics.is_valid`,
  `cclib.frozen_text`).
- **Execution of scripts 13 and 11.** They run as the published 1,117 run ran them.
  - Copies of `cclib.py`, `13_primary_comparator.py` and `11_factor_sensitivity.py` are prepared with the text
    redirections and the 1,117 label substitutions defined in `workspace/complete_cohort_extension/scripts/
    05_run_analyses.py` (its `PLAN` and `LABELS_1117`, read from that file, not retyped).
  - Each configuration runs in its own process, with `XCOHORT=1117`.
  - The **only** difference from the published run is that `cclib.jacc` is replaced by the matching function before
    the script runs.
  - Script 11's downstream-query table reads the published 1,117 `graph_query_consistency.csv`. That is an output of
    script s11; it is not semantic and is used unchanged.

## 2. Item sets and item texts

Item sets are built with `cclib.set_index`, so they are the published, frozen-normalized sets:

| Name | Definition | Published lexical counterpart |
|---|---|---|
| `N0` | frozen v3 `item_set`: `normalize_text("term|category")` or `normalize_text("s|p|o")`. The separator becomes a space, so component boundaries are not kept | `N0_exact_frozen` (Table I, primary) |
| `E1` | concepts: `frozen_text(term)` only | `E1_term_only_concepts_N0` |
| `N0c` | `frozen_text` applied per component, boundaries kept: `term|category`, `s|p|o` | `N0c_componentwise_check` |

Semantic configurations:

| Task | Item text | Item set | Embedded text | Pair allowed when |
|---|---|---|---|---|
| concepts | **primary** | `E1` | the term | cos(term) ≥ τ_term |
| concepts | variant ("term + category exact") | `N0c` | the term | cos(term) ≥ τ_term **and** identical normalized category |
| relations | **primary** | `N0c` | `"s | p | o"` as one string | cos(triple string) ≥ τ_triple |
| relations | variant (component-wise) | `N0c` | s, p and o separately | cos(s) ≥ τ_s **and** cos(p) ≥ τ_p **and** cos(o) ≥ τ_o |

- **Normalized text.** The encoders see the frozen-normalized strings: lowercase, with runs of non-alphanumerics replaced
  by one space. This is the normalization of the published lexical analysis. A term that normalizes to the empty
  string stays in the set, as in the lexical analysis, and is embedded as the empty string.
- **Lexical reference.** In the lexical-versus-semantic comparison it is the published primary metric `N0`. Its
  item definition differs from the semantic primaries, which are term-only for concepts and component-wise for
  relations. The like-for-like exact-match values (`E1` for concepts, `N0c` for relations) are therefore reported
  alongside, from the exact-match run of check (a).

## 3. Encoders

| Name | Hugging Face repository | Pinned commit | Role |
|---|---|---|---|
| `mpnet` | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` | primary |
| `bge` | `BAAI/bge-large-en-v1.5` | `d4aa6901d3a41ba39fb536a557fa166f842b0e09` | sensitivity |

- **Repositories.** Both were verified to exist through the Hugging Face API before this plan was written. mpnet is
  Apache-2.0 and bge is MIT; neither is gated.
- **Download.** The repository snapshot is downloaded at the pinned commit, without the ONNX and OpenVINO files. The
  SHA-256 of every downloaded weight file is recorded.
- **Encoding.**
  - It uses `sentence-transformers`, loading the repository's own module configuration: pooling and maximum sequence
    length as configured in the repository.
  - Settings: `normalize_embeddings=True`, float32, batch size 256, one GPU.
  - **bge** gets no instruction prefix, because this is symmetric similarity, not query-passage retrieval.
- **Coverage and reuse.** Every unique string of every condition in section 1 is embedded once per encoder. All
  analyses read these stored vectors, so every configuration uses identical vectors.
- **Similarity.** The analysis re-normalizes each vector to unit L2 norm in float64. Similarity is the dot product,
  i.e. the cosine.

## 4. Threshold calibration (label-free)

Calibration is done separately per encoder and per task. For relations it is done separately for the triple string
and for each of the subject, predicate and object components.

1. **Partner map π.**
   - Use `numpy.random.default_rng(20260821)`. Visit the 1,117 slides in the order of the cohort manifest
     (`C.UNIVERSE`).
   - For each slide s, draw one partner π(s) uniformly from the slides of the *other* 22 lectures
     (`rng.integers` over that list in manifest order).
   - π is drawn once and reused for the calibration and for the chance baseline (check c).
2. **Null comparisons.**
   - For each model, take the MM, P0, greedy outputs. For every slide s where both s and π(s) are valid and have
     non-empty item sets (primary item set of the task), collect the similarity of every item of s with every item of
     π(s). Pool the three models.
   - For relations, the same item pairs give the triple-string null and the three component nulls.
   - Concepts use the `E1` term set. The concept variant uses the same τ_term.
3. **Thresholds.**
   - Primary: τ = the 99th percentile of the pooled null, roughly a 1% false-match rate per item comparison.
   - Sensitivity: the 95th and 99.9th percentiles.
   - Percentiles use `numpy.quantile` with its default (linear) method.
   - Identical strings in different lectures are kept in the null, since they are part of the chance-match
     distribution.
4. **Recording.** The τ values, null sizes and the null's summary quantiles are written to `THRESHOLDS.json` and
   committed on their own **before any agreement value or contrast is computed**. They are not changed afterwards.

## 5. Matching rule (the only new component)

For item sets A and B, build the similarity matrix and the allowed-pair mask (table in section 2).

- **Matching.** One-to-one maximum-weight bipartite matching (Hungarian algorithm, `scipy.optimize.linear_sum_assignment`,
  `maximize=True`). Weights: the cosine (concepts; the relation primary) or the mean of the three component cosines
  (relation variant). Disallowed pairs get weight 0 and are never counted.
- **Semantic Jaccard.** m is the number of matched allowed pairs, and **J_sem = m / (|A| + |B| − m)**.
- **Edge cases.** The function keeps the contract of the frozen `_jaccard`: `None` when both sets are empty, 0 when
  exactly one is empty.
- **Installation.** It replaces `cclib.jacc`, the set Jaccard that `cclib.jmap_sets` calls. No other code is changed.
- **Eligibility, unchanged.** Invalid records are excluded. Valid co-empty pairs are excluded. A valid one-empty pair
  gets J = 0. Eligibility is pair-specific.
- **Consequence.** Identical strings have similarity 1 ≥ τ, and every matched pair weighs at most 1. So the matched
  count is at least the exact-match count, and **J_sem ≥ J_exact** on the same sets (checked; see 6b).

## 6. Validation checks (pass/fail, in `validation_checks.md`)

- **(a) Exact-match reproduction (stop rule).** The same pipeline is run with exact string equality instead of cosine:
  an allowed pair is an identical string, through the same Hungarian code path.
  - With `N0` sets, script 13 (via the patched `cclib.jacc`) must reproduce the published
    `results/cohort_1117/computational_evidence/results/PRIMARY_COMPARATOR_RESULTS.csv`, and the J values in
    `13_primary_comparator_log.json`, exactly (byte for byte). This includes Table I and the model-pair means
    (concepts 0.2769, relations 0.0790). Script 11 must likewise reproduce the published `FACTOR_AGREEMENT_FULL.csv`
    and `FACTOR_AGREEMENT_FULL_PAIRWISE.csv`.
  - With `E1` and `N0c` sets, `cclib.contrasts` must reproduce the `E1_term_only_concepts_N0` and
    `N0c_componentwise_check` rows of the published `NORMALIZATION_ROBUSTNESS.csv` (J_source, J_model, Δ, CI,
    verdict).
  - **If any of these fails, the analysis stops and the discrepancy is reported.**
- **(b) Unit checks.**
  - Identical sets give J_sem = 1, for every non-empty P0 item set, under each encoder and item text.
  - Disjoint, dissimilar sets give 0: slide pairs (s, π(s)) in which no cross pair reaches τ.
  - Co-empty gives `None`; one empty gives 0.
  - J_sem ≥ J_exact for every slide pair evaluated in the primary run.
- **(c) Chance baseline.**
  - For every source-contrast cell (model, task, a–b), compute the mean J_sem over slides s of
    J(A_a(s), A_b(π(s))), with the same eligibility.
  - For every model pair at MM, compute the mean of J(A_m1(s), A_m2(π(s))); the all-pairs chance mean is their
    mean.
  - Computed for every encoder × τ × item-text configuration and for exact matching. Every agreement value is
    reported next to its baseline.
- **(d) Near-threshold examples.**
  - Taken from all set comparisons of the primary run (script 13, mpnet, τ = p99, primary item text), separately per
    task, over distinct string pairs.
  - The 60 matched pairs with the smallest similarity ≥ τ.
  - The 60 unmatched best candidates with the largest similarity < τ. For each item left unmatched, its best
    candidate is its most similar item in the other set.
  - Written to `near_threshold_examples.csv` for the authors to read. **This is not a human annotation and is not
    validation.** The file contains model-output text, so it is kept out of version control (section 11).

## 7. Analyses with J_sem (primary: mpnet, τ = p99, primary item text)

1. **Table I analogue, `semantic_source_agreement.csv`.** J_src for MM–TX, MM–IMG and TX–IMG for each model and
   task, with pair-specific eligibility (N), the chance baseline, the published lexical N0 value and the exact-match
   value on the same item set.
2. **Model pairs, `semantic_model_pairs.csv`.** J for I–G, I–Q and G–Q at MM, P0, greedy, and the all-pairs mean,
   with chance baselines and the lexical values.
3. **Primary contrasts, `semantic_primary_deltas.csv`.**
   - Δ = J_src − J_mod for the 18 cells against the all-pairs-mean comparator.
   - All of it comes from script 13, run unchanged with the semantic `cclib.jacc`: 10,000 paired lecture-cluster
     resamples, seed 20260821, 23 clusters; marginal 95% percentile CIs; simultaneous six-cell max-|t| bands; the
     verdict; and the common-slide and leave-one-lecture-out columns.
   - Verdict counts (source : model : unresolved) per contrast, marginal and simultaneous.
4. **Comparator sensitivity, `semantic_comparator_sensitivity.csv`.** For each of the six comparators (extremal,
   mean of focal pairs, all-pairs mean, I–G, I–Q, G–Q): the per-cell Δ with marginal CIs, and the verdict counts per
   contrast. Taken from the same script-13 output.
5. **Matched-factor table (Fig. 2 analogue), `semantic_factor_agreement.csv`.**
   - Script 11 is run unchanged with the semantic `cclib.jacc`, on its own common-slide sets.
   - It reports matched one-factor disagreement (1 − J_sem) for source, model, prompt wording, greedy vs sampled,
     seed, deterministic rerun and relation budget, with lecture-cluster CIs.
   - The paired factor differences go in `semantic_factor_agreement_pairwise.csv`.
6. **Robustness grid, `semantic_robustness_grid.csv`.**
   - Script 13 is run for every configuration in {mpnet, bge} × {p95, p99, p999} × {primary, variant item text}:
     12 configurations, including the primary.
   - Per configuration and contrast: verdict counts, marginal and simultaneous, all-pairs comparator; and the chance
     baseline.

## 8. Pre-specified reading of the results

- **Main conclusions.** They are judged on the all-pairs-mean comparator, for the marginal verdicts (primary) and
  for the simultaneous verdicts (reported too). The published lexical pattern is 0:5:1, 3:2:1 and 6:0:0 (marginal),
  and 0:5:1, 2:2:2 and 6:0:0 (simultaneous).
  - *Image removal (MM–TX) mostly model-dominated:* MODEL in ≥ 4 of 6 cells and no SOURCE cell.
  - *Transcript removal (MM–IMG) mixed:* at least one SOURCE cell and at least one MODEL cell.
  - *Unimodal swap (TX–IMG) source-dominated:* SOURCE in ≥ 4 of 6 cells and no MODEL cell.
  - A conclusion "holds" when its rule is met. Each rule is evaluated for the primary configuration and for every
    configuration of the robustness grid.
- **TX–IMG relation floor.** The lexical value is 0.0005–0.0022.
  - Per model, report J_sem(TX–IMG, relations), its chance baseline, and the difference J_sem − chance, with a 95%
    lecture-cluster CI (same weight matrix, `boot_mean` of each per-slide map).
  - Semantic matching "lifts TX–IMG relation agreement off the floor" for a model only if that CI lies above 0. The
    size is also reported against the MM model-pair J_sem for relations.
- **Changed verdicts.** Each of the 18 cells is listed with its lexical (N0) and semantic verdicts, marginal and
  simultaneous, and every cell whose verdict changes is named.
- **Completeness.** All results are reported, whatever their direction. No threshold, encoder, item text or matching
  rule is chosen or changed after contrast results are seen.

## 9. Figure

`Fig_semantic_vs_lexical.pdf` plots, for the 18 cells, Δ_lex (published N0, all-pairs comparator) against Δ_sem
(primary configuration).
- Error bars are the simultaneous six-cell bands on both axes.
- Marker shape and colour encode the contrast, and there is a legend.
- The y = x line and the zero lines are drawn.
- It is a static vector figure with one axis scale.

## 10. Outputs (all under `analysis/semantic/`)

- **Plan and records.** `ANALYSIS_PLAN.md` (this file), `DEVIATIONS.md` (only if needed), `INPUT_INVENTORY.csv`,
  `INPUT_FILES.csv` and `THRESHOLDS.json`.
- **Result tables.**
  - `semantic_source_agreement.csv`, `semantic_model_pairs.csv`, `semantic_primary_deltas.csv`,
    `semantic_comparator_sensitivity.csv`;
  - `semantic_factor_agreement.csv`, `semantic_factor_agreement_pairwise.csv`;
  - `semantic_robustness_grid.csv`, `chance_baseline.csv`.
- **Checks.** `validation_checks.md` and `near_threshold_examples.csv` (private; section 11).
- **Raw script outputs.** `runs/<configuration>/`: the unchanged output files of scripts 13 and 11 for each
  configuration.
- **Report and figure.** `SEMANTIC_REPORT.md` (one page) and `Fig_semantic_vs_lexical.pdf`.
- **Code.**
  - `semlib.py`;
  - `00_inventory.py` and the numbered scripts that follow it: vocabulary, download, embedding, calibration,
    validation, runs, tables, figure and report.
- **No existing file is modified, overwritten or regenerated.** Script 13 and 11 outputs are redirected to `runs/`
  by setting `cclib.RES` and `cclib.LOGS`.

## 11. Privacy and release

- **Kept out of version control** (they hold model-output text, which is withheld from the public repository):
  the embedding vocabulary and vectors, and `near_threshold_examples.csv`. They stay in the private working
  directory, and the export is ignored through the clone's local exclude file.
- **Committed outputs** contain aggregate values only.
- **Paths.** No machine path is written into a committed file; locations come from `IPM_WS` and `IPM_WORK`.
- **Remote.** Nothing is pushed.

## 12. Environment record

The report gives:
- the Python versions of both interpreters: the analysis interpreter, which is the one that reproduced the
  published results, and the encoder interpreter;
- the numpy, scipy, matplotlib, torch, transformers and sentence-transformers versions;
- the encoder commits and weight-file hashes;
- the GPU and CPU models;
- the wall-clock time of each step.

## 13. Separate licence check (no change to the repository content)

`LICENSE_CHECK.md` summarizes, with quotations:
- the MEDI-SLATE dataset licence: its clause on derived works and outputs;
- the licence or terms in the pinned model cards of the three VLMs: any clause on sharing outputs;
- whether depositing the generation records (for example on Zenodo) appears permitted. Uncertain points are flagged
  for a human decision.
