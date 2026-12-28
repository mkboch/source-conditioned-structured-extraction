# Limitations and disclosures

## What the measurements mean

- **Agreement, not correctness.** Every outcome compares model outputs with each other. No output is judged against
  a reference, and no human annotation is used. A high agreement can mean that two configurations make the same
  mistakes.
- **Exact matching.** Items match only when their normalized strings are equal. A paraphrased concept or relation
  therefore counts as a disagreement. The normalization variants (N1–N3, E1) bound this effect lexically; they do
  not establish semantic equivalence. The N3 abbreviation dictionary was extracted automatically and is not
  human-verified. `analysis/semantic/` adds embedding-based matching. It is a proxy for semantic agreement, not a
  validated equivalence measure.
- **One domain.** The slides come from one medical-imaging lecture series.
- **Design.** The factors are varied around one base configuration and are not fully crossed (`DESIGN_CROSSING.csv`).
  Several experiments are bounded to fixed subsets of 100 slides or fewer; see
  [STUDY_DESIGN.md](STUDY_DESIGN.md).
- **Subset names.** "Human-100" is the historical name of a stratified 100-slide sample. In this repository no human
  judgement is attached to it.

## How the protocol developed

These points are reported so that readers can judge which choices were fixed in advance.

- **Model admission.**
  - InternVL3-14B and Gemma-4-31B-it were carried over from an earlier project stage, before a technical admission
    gate was defined.
  - The gate required at least 95% valid outputs on Pilot-100. On 2026-08-24 three candidates were evaluated:

    | Candidate | Valid outputs | Result |
    |---|---|---|
    | Gemma-4-E4B | 92.00% | failed |
    | InternVL3-8B | 40.33% | failed |
    | Qwen3-VL-32B-Instruct, at a 512-token relation budget | 91.33% | failed |

  - Qwen3-VL-32B-Instruct was admitted after a re-gate with a 1,024-token relation budget, at 97.83%.
  - MedGemma failed the gate's health check.
- **Qwen axis completion.**
  - The prompt-wording, sampling and repeat conditions for Qwen3-VL-32B-Instruct were added under an internal
    amendment, recorded 2026-09-04T14:32:11Z before their generation started
    ([protocol_records/QWEN_AXIS_COMPLETION_AMENDMENT.md](protocol_records/QWEN_AXIS_COMPLETION_AMENDMENT.md)).
  - The amendment followed an audit of the results of the other two models. It was not registered externally.
- **Comparator.** The primary source-versus-model comparator (the mean over all model pairs) was chosen after the
  data had been inspected; it was not preregistered. The other comparators are reported alongside it. They include
  the fixed extremal pair (`extremal_sensitivity`), which equals the full-sample minimum model-pair J and is
  therefore also data-informed.
- **Graph queries.** The 30 queries were written by an AI agent acting for the authors and frozen before
  evaluation. There is no record of human expert selection, and the queries were not independently annotated.
- **Lecture 20.**
  - The original experiments used 1,062 slides.
  - Lecture 20 (55 slides) was generated in December 2026 with the original runners, checkpoints and settings.
  - The released results are for the 1,117-slide cohort. Of the initial 1,062-slide phase, only the budget checks
    cited in the paper are released (`results/cohort_1062/`).

## Provenance gaps

- **Environment.** The package set of the August 2026 runs was not frozen at the time, and the GPU driver of those
  runs was not recorded. `environment/ENVIRONMENT.md` marks each item as recorded, inferred or verified.
- **v2 records.** The v2-runner records do not store the Transformers version or the runner hash. Byte-identical
  regeneration (canary) supports the documented environment, but does not prove it.
- **Larger model.** The larger-model experiment (Qwen3.5-122B-A10B-FP8) was served through a vLLM nightly build. Its
  records name the serving environment, but not an exact vLLM version.
- **Figure scripts.** The unrecovered scripts belong to earlier figures, not to the paper's. The paper's data figures
  are drawn from the files listed in `docs/PAPER_MAP.md`, and their values also appear in the paper's tables.
  `tools/make_tables_figures.py` produces summary tables and figures from the aggregate results; they are not the
  paper's figures.

## Frozen code

The runners check their own hashes and the prompt hashes, so the frozen code is released byte for byte, as executed.
Docstrings and comments in it can refer to internal project stages, earlier venue workflows and development notes.
These references do not affect execution. They are not statements about the present study.
