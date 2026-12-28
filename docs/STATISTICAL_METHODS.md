# Statistical methods

The definitions below are those of the frozen code. Each item names the file that implements it. Paths are
relative to `workspace/`.

## Item sets and normalization

- **Primary rule** (`experiment_v3_main/code/v3_metrics.py`, `normalize_text`, `item_set`). Lower-case the text,
  replace every run of characters outside `[a-z0-9]` by a space, collapse spaces and strip.
  - A concept item is the normalized string `term|category`.
  - A relation item is `subject|predicate|object`.
  - An output is the **set** of its items, so duplicates count once.
- **Robustness variants** (`computational_evidence/scripts/12_normalization_robustness.py`):
  - N0c: a componentwise check of the primary rule.
  - N1: conservative lexical normalization.
  - N2: N1 plus rule-based lemmatization.
  - N3: N2 plus expansion of 23 abbreviations auto-extracted from the transcripts. N3 is exploratory: its dictionary
    is not human-verified.
  - E1: concept identity by term only, ignoring the category.

  None of the variants is a claim of semantic equivalence. The merges each variant makes are listed in
  `NORMALIZATION_MERGE_AUDIT.csv`.

## Validity, yield and agreement

- **Valid record.** The JSON parses and matches the schema, and no generation error occurred. Invalid records are
  never scored as empty outputs.
- **Validity rate** and **yield** (the number of distinct items per valid record) are reported per configuration in
  `CONFIGURATION_ENDPOINTS.csv`.
- **Agreement between two configurations on a slide** is the Jaccard index |A ∩ B| / |A ∪ B| of their item sets.
  - It is computed only when both records are valid and the union is non-empty. Two valid empty outputs are
    excluded rather than counted as agreement.
  - The statistic for a comparison is the mean over eligible slides. The number of eligible slides is reported with
    every statistic (`N_source_pair`, `n` columns).
- **Secondary and sensitivity forms** (`v3_metrics.py` docstring):
  - both outputs non-empty;
  - all slides, with ineligible pairs scored 0.

## Source versus model comparison

For each model and task (6 cells), the source contrast (MM–TX, MM–IMG, TX–IMG) is compared with the model contrast.
The implementation is `computational_evidence/scripts/13_primary_comparator.py` and `cclib.contrasts`.

The statistic is the difference

    delta = J_source − J_model

- **J_source** is the agreement between two evidence sources for one model.
- **J_model** is the agreement between models on MM input. The primary comparator is the mean over all three model
  pairs.
- Sensitivity comparators: the fixed extremal pair (`extremal_sensitivity`; data-informed, because it equals the
  full-sample minimum model-pair J); the mean of the two pairs involving the model; and each pair separately.
- The primary comparator was chosen after data inspection and was not preregistered (`LIMITATIONS.md`).

**Verdict** (`analysis_recovery_2026_11/scripts/rlib.py`, `verdict`), from the 95% bootstrap interval of delta:

| Interval | Verdict | Meaning |
|---|---|---|
| upper bound < 0 | `SOURCE` | changing the evidence source changes the output more than changing the model |
| lower bound > 0 | `MODEL` | changing the model changes the output more |
| contains 0 | `UNRESOLVED` | |

Additional outputs:
- simultaneous max-|t| bands across the 6 cells of a contrast;
- a common-slide version;
- leave-one-lecture-out verdict stability.

## Uncertainty: lecture-cluster bootstrap

Slides from one lecture are not independent, so every interval resamples **lectures**. The implementation is
`rlib.boot_weights`, `rlib.boot_mean` and `rlib.pct_ci`.

- Weights: multinomial lecture weights, B = 10,000, NumPy `default_rng(20260821)`. One weight matrix is shared by all
  statistics of a run, so paired differences use the same resamples.
- Each replicate is the ratio estimator Σ_l w_l S_l / Σ_l w_l N_l. Here S_l is the sum of the slide scores in lecture
  l, and N_l is the number of eligible slides in lecture l.
- The interval is the 2.5% and 97.5% percentile of the finite replicates.

**Bootstrap frame.** The harness `complete_cohort_extension/scripts/analysis_harness/xshim.py` chooses the frame for
each statistic:

| Statistic | Frame | Weight matrix |
|---|---|---|
| Complete-cohort statistics (their items include Lecture 20) | 23 lectures | same seed |
| Fixed-subset experiments (Human-100 temperature and larger model, budget ladder, concept-budget census) | the original 22 lectures | the original matrix, so their intervals equal the original ones |

Mixing the two frames inside one statistic raises an error. `results/bootstrap_frames/` lists the frame of every
experiment and every bootstrap call.

## Factor sensitivity and downstream queries

- **Factor sensitivity** (`computational_evidence/scripts/11_factor_sensitivity.py`). The agreement for each factor
  is computed with the same rules, with lecture-cluster intervals.
- **Directional comparisons.** They are labelled `a > b`, `a < b` or `unresolved`, by whether the interval excludes 0.
- **Graph queries** (`analysis_recovery_2026_11/scripts/`). For each of the 30 frozen queries and each pair of
  configurations, the output records whether the query's answer set changed, and the Jaccard index of the answers.

## Cohorts and denominators

| Aspect | 1,117 cohort | 1,062 cohort |
|---|---|---|
| Statistics | complete-cohort statistics use all 1,117 slides | complete-cohort statistics use all 1,062 slides |
| Results folder | `results/cohort_1117/` | `results/cohort_1062/` (the two recount files with the initial-phase budget checks only) |

- Both folders are produced by the same scripts. For 1,117 the harness adds Lecture 20 in memory and relabels the
  cohort (`full1062` → `full1117`, `subset100` → `Human-100`). These are label-only substitutions.
- Fixed-subset statistics keep their subset denominators (100 slides, or the bounded subsets) in both folders.

## Reproducibility of generation

- **Canary.** 285 historical records were regenerated with byte-identical raw output, prompt and seed. They cover
  every model × runner × condition, on 5 Pilot-100 slides (`results/CANARY_REPRODUCIBILITY.csv`).
- **Final-budget repeatability.** InternVL3-14B and Gemma-4-31B were run on Pilot-100 in two new sessions. They were
  compared with the original records and with each other (`results/repeatability/`).
- These results hold on the hardware and software described in `environment/ENVIRONMENT.md`. Bitwise identity on
  other GPUs, drivers or library versions is not claimed.
