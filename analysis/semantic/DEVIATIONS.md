# Deviations from ANALYSIS_PLAN.md

## D1. Similarity of identical strings and threshold precision

Recorded before any agreement value or contrast was computed: only the threshold null had been computed.

- **What the plan says.** Similarity is the dot product of the float64 re-normalized embeddings (section 3).
- **What happened.**
  - In float64, the dot product of a unit vector with itself is not exactly 1. It ranges from 1 − 1.9×10⁻¹⁵ to
    1 + 2.0×10⁻¹⁵: about 38% of strings fall below 1 and 40% above, for both encoders.
  - The relation-predicate null reaches τ = 1 at p99 and p999, and the subject null at p999. Predicates come from a
    small vocabulary, so identical strings are 1.36% of different-lecture predicate comparisons, and 0.25% of subject
    comparisons.
  - With τ = 1, whether two *identical* predicates match would therefore depend on rounding error.
  - A first calibration pass also rounded τ to 6 decimals when writing it, which would have made the same problem
    worse.
- **Change.**
  - The similarity of two identical strings is set to exactly 1, which is its mathematical value, and all
    similarities are clipped to [−1, 1].
  - τ is stored and used at full float64 precision, not rounded.
  - The calibration was re-run with this rule. The `THRESHOLDS.json` that is committed is that run.
  - The change only matters for pairs of identical strings, and only when τ is within 2×10⁻¹⁵ of 1. In every
    configuration with τ < 1 it gives the same matches as the plain dot product.
- **Planned result also reported.** The configurations with a component τ of 1 are the component-wise relation
  variant at p99 and p999, for both encoders. For these, the result under the plain dot product (`SEMANTIC_RAW_DOT=1`) is
  also reported in the robustness grid, as the planned result.
- **Consequence for the reading.** The component-wise relation variant at p99 and p999 requires an identical
  normalized predicate. A 1% (or 0.1%) false-match rate cannot be reached for predicates without excluding identical
  predicates, which the plan does not do.

## D2. Topic-matched chance baseline (extra analysis, added after the results)

- **What.** This analysis is not in `ANALYSIS_PLAN.md`. It was requested after the results of development commit `7ce4ba6` had been
  seen, and it is reported as an extra analysis, not as part of the plan.
- **Why.** The planned chance baseline pairs each slide with a slide from a different lecture. That partner usually
  covers a different topic, so the baseline may understate how much agreement two unrelated outputs on the same
  topic would show.
- **Definition** (`10_topic_control.py`).
  - Partner: each slide s is paired with σ(s), a different slide of the same lecture. σ(s) is drawn uniformly with a
    fresh `default_rng(20260821)`, visiting slides in manifest order and taking candidates in manifest order.
  - Computation: everything else is as in the planned baseline. That covers the cells and model pairs, the eligibility
    rules and the lecture-cluster bootstrap (one weight matrix).
  - Configurations: mpnet at p99, with primary and with variant item text. Exact matching on the published N0 sets is
    included for reference.
- **What did not change.** τ, every primary result and every planned output, including `chance_baseline.csv`.
- **Output.**
  - `chance_baseline_same_lecture.csv`: the same-lecture baseline, with the cross-lecture value beside it.
  - `semantic_topic_control.csv`: J_source and J_model next to both baselines, with the differences from the
    same-lecture baseline and their 95% CIs.

## D3. Like-for-like verdict tables (a presentation added after the results)

- **What.** `11_like_for_like.py` computes nothing new. It reads per-cell results that had already been produced under
  the plan:
  - the exact E1 and N0c runs (check (a));
  - the semantic primary and variant runs at p99 for both encoders;
  - the raw-dot variant runs of D1.
- **Why.** Laid side by side, these results separate the effect of the item text from the effect of the matching rule.
  For concepts, the item-text effect is whether the category is kept; for relations, it is whether a triple is
  matched as one string or per component. The tables were requested after the results had been seen.
- **Output.** `semantic_like_for_like_concepts.csv`, `semantic_like_for_like_relations.csv` and
  `semantic_like_for_like_counts.csv`.

## D4. Worked-example selection and export (added after the results)

- **What.** `14_worked_example.py` selects one slide for a worked example in written reports of the study, using a fixed rule (written
  in the script's docstring), and exports its items.
- **Rule.**
  - All 18 P0 greedy records are valid and non-empty.
  - Slides are screened out by pattern if they contain e-mail addresses, URLs, phone numbers, copyright or
    permission notices, institution names or course codes.
  - Slides are screened out if they contain person names: names found in the dataset, honorifics, degrees, and
    proper nouns from a fixed word list.
  - Of the remaining slides, the one whose Qwen concept MM–IMG lexical J is closest to the cohort median is taken;
    ties go to the lowest manifest row.
- **Public output.** Numbers only: `WORKED_EXAMPLE_SELECTION.json` (candidate counts per step, the chosen slide, and
  J and match counts per pair).
- **Private output.** Item text and the name list stay under `$SEMANTIC_WORK/private/paper_example/`.
- **Checks.** The per-slide lexical J values equal the published per-slide maps, and those maps reproduce the
  published primary source-versus-model table (`PRIMARY_COMPARATOR_RESULTS.csv`).
- **Amendment: Lecture 10 exclusion removed (version 2, 2026-12-27).**
  - Version 1 of the rule also excluded Lecture 10.
  - The restriction had been specified for the export without a documented methodological reason. No methodological justification for it is
    documented in the plan, the instructions, the logs or the selection records, so it has been removed. All other
    criteria are unchanged.
  - Version 1 is kept as `WORKED_EXAMPLE_SELECTION_v1_L10_excluded.json`; its script is `14_worked_example.py` at
    development commit `6d12677` (development history, see `docs/CHANGES.md`).
  - Candidates per stage:

    | Stage | v1 | v2 |
    |---|---|---|
    | After the record check | 420 | 420 |
    | After the Lecture 10 step | 405 | (no such step) |
    | After the pattern screens | 290 | 302 |
    | After the name screens | 156 | 164 |
    | Tied at the median | 6 | 7 |

  - The chosen slide is the same in both versions: Lecture 4, Slide 35, manifest row 175.
  - One of the new tied candidates comes from Lecture 10 (Slide 24, row 424). The tie-break (lowest manifest row)
    still selects row 175. So the choice now depends on the tie-break, not on the exclusion.
  - Every number of the example is identical in both versions: J values, match counts, item counts and sanity
    checks.

## D5. Verification of the variant rules and tie-at-threshold sensitivity (post-results verification audit)

- **What.**
  - `12_verify_variants.py` re-checks every matched pair of the six like-for-like (variant) configurations against
    the claimed rules: the category must be identical, and every triple component must reach its τ.
  - `13_tie_sensitivity.py` measures how many comparisons sit at τ within 1×10⁻¹².
- **Why.** τ is a linear quantile and can coincide with an observed cosine. A pair exactly at τ is matched, but a
  different floating-point summation order could move it by about 10⁻¹⁶ and flip the decision.
- **Result (`variant_checks.json`, `tie_sensitivity.json`).**
  - The rules hold for every matched pair. One bge p95 component is 2×10⁻¹⁶ below τ when recomputed alone: a tie, not
    a violation.
  - Ties occur only in the p95 component-wise relation variant: 501 comparisons for mpnet and 858 for bge.
  - Recomputed with τ − 10⁻¹², all results are identical.
  - Recomputed with τ + 10⁻¹², 44 (mpnet) and 33 (bge) values change in the 4th decimal and no verdict changes.
  - The same in-process recomputation at τ reproduces the committed runs exactly.
- **What did not change.** No reported value.

## D6. Venue-independent names (naming only; 2026-12-27)

- **What.** Names in the active code and documentation that referred to a publication venue or to one paper's
  numbering were replaced by descriptive names. No computation, setting, threshold, denominator, interval or verdict
  changed, and every result file is byte-identical.
- **Name changes the frozen `ANALYSIS_PLAN.md` still uses.** The plan is kept as committed, so its old names are
  mapped here:

  | Name in the plan | Current name |
  |---|---|
  | environment variable `IPM_WS` | `SEMANTIC_WS` (the materialized workspace) |
  | environment variable `IPM_WORK` | `SEMANTIC_WORK` (the private working directory) |
  | "Table I analogue" (`semantic_source_agreement.csv`) | primary source-versus-model table analogue |
  | "Fig. 2 analogue" (`semantic_factor_agreement.csv`) | matched-factor analogue |

  The planned plain-dot-product switch `IPM_RAW_DOT` (D1) is now `SEMANTIC_RAW_DOT`.
- **Audit name.** The audit of D5 and of the report's Corrections section is now called the *post-results
  verification audit*. It is still dated 2026-12-27 and still disclosed as added after the results.
- **Not renamed.** Frozen experimental code under `workspace/` is released byte for byte, because its hashes are
  recorded in `RELEASE_INVENTORY.csv` and in the generation records. Its docstrings may still name earlier project
  stages (`docs/LIMITATIONS.md`, "Frozen code"). The same applies to `ANALYSIS_PLAN.md`, to
  `REPOSITORY_BUILD_LOG.json`, and to the archived development history.
  - Exception: `workspace/computational_evidence/scripts/cclib.py` is not hash-verified by any runner. Its docstring
    no longer names a venue; the edit and the new hash are recorded in `REPOSITORY_BUILD_LOG.json` and
    `RELEASE_INVENTORY.csv`.
- **Single snapshot.** This public repository is a single snapshot. The plan's separate commit is in the archived development history (available on request); test S7 verifies that the file is byte-identical to that commit.

