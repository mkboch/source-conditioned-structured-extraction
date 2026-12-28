# What changed

- **Single snapshot.** This public repository is a single snapshot commit. The development history is not
  published here. It is archived by the authors and is available on request (a Git bundle whose tip is development
  commit `f8d4096`, SHA-256 `c55f2befd1dca57d426f0cd58f16db8bc511282b38c1a698917c8e708d6000a1`).
- **Analysis plan.** `analysis/semantic/ANALYSIS_PLAN.md` was recorded before any semantic result was computed (an
  internal analysis plan, not registered with an external registry) and committed alone in the development history
  (commit `f19d7e0`, 2026-12-23 19:37 UTC−5). Its SHA-256 is
  `ad0ac8bac7466c9f05cd18612091fc9d7cb167697e23164ca9956478de8a9a04`; test S7 checks that the file is
  byte-identical to that commit. Development commit `6d12677` holds version 1 of the worked-example rule.
- **Lecture 10.** Version 1 of the worked-example selection excluded Lecture 10 without a documented methodological
  reason. Version 2 removes the exclusion: the candidates rise from 156 to 164, and the chosen slide (Lecture 4,
  Slide 35) and all its numbers are unchanged. Version 1 is kept as
  `analysis/semantic/WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json` (`analysis/semantic/DEVIATIONS.md`, D4).
- **Renamed labels.** Some presentation-level labels and result identifiers were renamed in the analysis scripts
  that write them and in their outputs. No number, interval, denominator, verdict or classification changed, and
  test T7 re-derives the renamed outputs byte for byte. Each edited file is listed with its hashes in
  `REPOSITORY_BUILD_LOG.json` (`repository_transforms`). The environment variables and names of the semantic
  analysis were made venue-independent (`SEMANTIC_WS`, `SEMANTIC_WORK`, `SEMANTIC_RAW_DOT`; mapping in D6).

  | Previous label or identifier | Current |
  |---|---|
  | `PRIMARY (selected during revision; not preregistered)` | `PRIMARY (chosen after data inspection; not preregistered)` |
  | `SENSITIVITY (submitted; data-informed: equals full-sample minimum model-pair J)` | `SENSITIVITY (data-informed; equals full-sample minimum model-pair J)` |
  | `extremal_fixed_submitted`, `extremal_fixed(submitted)` | `extremal_sensitivity` |
  | `PRIMARY (submitted metric)` | `PRIMARY (frozen metric)` |
  | `simultaneous_submitted`, `common_slide_submitted`, `leave_one_lecture_out_submitted` | `simultaneous_extremal`, `common_slide_extremal`, `leave_one_lecture_out_extremal` |
  | `submitted_is_fullsample_min` | `extremal_is_fullsample_min` |
  | `T2_paired_submitted_rule` | `T2_paired_extremal_rule` |
  | `Core recount, submitted comparator + LOLO (07)` | `Core recount, extremal comparator + LOLO (07)` |

- **Scope.** The repository holds only code, instructions and the files needed to rerun the experiments and check
  the reported results. Of the initial 1,062-slide phase it keeps only the two recount files with the budget checks
  (`results/cohort_1062/`). The licence note named in section 13 of the analysis plan is not included; the
  permission status is in [PERMISSIONS.md](PERMISSIONS.md).
