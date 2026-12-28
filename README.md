# How Stable Is Structured Multimodal Extraction? A Matched Audit of Vision–Language Models

Code, prompts, configuration and aggregate results for a matched audit of how stable structured extraction by
vision–language models is when the evidence source, model, prompt wording, decoding or output budget changes.
- The 1,117-slide lexical-agreement results are those of the original analysis, and they are unchanged.
- The semantic-agreement analysis in [`analysis/semantic/`](analysis/semantic/) extends them.

**Contributions supported by this repository.**
1. **A matched audit design.** Three vision–language models (InternVL3-14B, Gemma-4-31B-it, Qwen3-VL-32B-Instruct)
   extract concepts and relation triples from 1,117 lecture slides. The extraction configuration is varied one factor
   at a time, with everything else held fixed:
   - evidence source: image, transcript or both;
   - model;
   - prompt wording;
   - decoding;
   - output-token budget.
2. **Lexical agreement analysis.**
   - Validity, yield and set agreement for every factor.
   - Source-versus-model contrasts with a lecture-cluster bootstrap, simultaneous bands, common-slide and
     leave-one-lecture-out checks.
   - Repeatability and canary regeneration checks.
3. **Semantic-agreement robustness analysis.** Its plan, `analysis/semantic/ANALYSIS_PLAN.md`, was recorded before any semantic result was computed (an internal analysis plan, not registered with an external registry).
   This public repository is a single snapshot. The plan's separate commit is in the archived development history (available on request); test S7 verifies that the file is byte-identical to that commit.
   - Items are matched by embedding similarity, with thresholds calibrated on a different-lecture null and one-to-one
     (Hungarian) matching.
   - Cross-lecture and same-lecture chance controls.
   - Encoder and threshold sensitivity.
   - Like-for-like item text (categories and triple components retained).
   - A rule-selected worked example.
4. **A reproducibility package.**
   - Frozen code, prompts, job files, pinned model and encoder revisions, and environment specifications.
   - Checksums and acceptance tests.
   - Instructions to regenerate every statistic from the generation records.

**What this study is.** It measures how much the structured output of vision-language models changes when the
extraction configuration changes:
- the evidence given to the model (slide image, transcript, or both);
- the model;
- the prompt wording;
- the decoding (greedy or sampled);
- the output-token budget.

It also measures how reproducible the outputs are when the same configuration is run again.

**What this study is not.** It does not measure whether any extraction is correct. Every reported number is an
agreement, validity or yield statistic computed between model outputs. No human annotation is used, and no
correctness or accuracy figure is reported or implied.

**Reproducibility at a glance.**
- Publicly reproducible from this repository alone:
  - every aggregate result can be inspected and checked for integrity;
  - the tables and figures can be redrawn;
  - every study configuration can be regenerated with the study's code and settings.
- Not reproducible from this repository alone: re-deriving the statistics from the study's own model outputs needs
  the generation records, which are not distributed ([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)).

## Contents at a glance

| You want to… | Go to |
|---|---|
| understand the design (models, conditions, cohorts, subsets) | [docs/STUDY_DESIGN.md](docs/STUDY_DESIGN.md) |
| understand the metrics, bootstrap and verdict rules | [docs/STATISTICAL_METHODS.md](docs/STATISTICAL_METHODS.md) |
| know what you can reproduce with this repository, and what needs more | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| generate model outputs, including the complete cohort | [docs/GENERATION.md](docs/GENERATION.md) |
| know the licences | [Licence](#licence) and [docs/PERMISSIONS.md](docs/PERMISSIONS.md) |
| read the numbers | `results/` (described [below](#where-the-results-are)) |
| see the prompts | `prompts/templates/` and [prompts/PROMPTS.md](prompts/PROMPTS.md); the P0 (primary) templates are `v2_concepts.txt` and `v2_triples.txt` ([below](#prompt-templates)) |
| see model revisions, decoding settings, seeds and budgets | [models/MODELS.md](models/MODELS.md) |
| set up the software environment | [environment/ENVIRONMENT.md](environment/ENVIRONMENT.md) |
| get the dataset | [dataset/DATASET.md](dataset/DATASET.md) |
| know the limits of the study | [docs/LIMITATIONS.md](docs/LIMITATIONS.md) |
| see what changed since the previous version of this repository | [docs/CHANGES.md](docs/CHANGES.md) |
| read the semantic-agreement analysis (methods, results, deviations, reproduction) | [analysis/semantic/SEMANTIC_REPORT.md](analysis/semantic/SEMANTIC_REPORT.md), [METHODS.md](analysis/semantic/METHODS.md), [DEVIATIONS.md](analysis/semantic/DEVIATIONS.md), [REPRODUCE.md](analysis/semantic/REPRODUCE.md) |

## Quick start

Requirements: Python 3.13 with numpy. The figure script also needs matplotlib. Generation needs the GPU stack in
`environment/`.

**1. Check the repository.** This takes about a minute on a CPU and needs no data.

```bash
python3 tests/run_tests.py
python3 tests/run_semantic_tests.py     # the semantic-agreement analysis (seconds; no data)
```

**2. Verify your copy of the dataset.** You need a checkout of MEDI-SLATE at commit
`30a7e5b0677e95421e4ff56d13ed9a75ac9e4008` (see [dataset/DATASET.md](dataset/DATASET.md)).

```bash
python3 tests/run_tests.py --medislate /path/to/MEDI-SLATE
```

**3. Draw summary tables and figures** from the aggregate results (summary views, not the paper's figures).

```bash
python3 tools/make_tables_figures.py --out /tmp/summary_tables
```

**4. Set up a workspace** (outside the repository). The frozen study code runs inside it.

```bash
python3 tools/setup_workspace.py --medislate /path/to/MEDI-SLATE --root /abs/path/ws \
    --base-python "$(command -v python3)"
```

To generate Gemma-4-31B outputs, also give the separate Gemma environment
([environment/ENVIRONMENT.md](environment/ENVIRONMENT.md)):

```bash
python3 tools/setup_workspace.py --medislate /path/to/MEDI-SLATE --root /abs/path/ws \
    --base-python "$(command -v python3)" --gemma-python /path/to/gemma4_venv/bin/python
```

**5. Generate model outputs (GPU).** Run a job of the study's job files into a new, empty directory. You need the
model checkpoints at the pinned revisions in [models/MODELS.md](models/MODELS.md).

```bash
python3 tools/regenerate.py --jobs /abs/path/ws/complete_cohort_extension/generation/regen_jobs_canary.json \
    --out-root /abs/path/new_output_dir --workdir /abs/path/ws/experiment_v3_main --gpus 0 \
    --only InternVL3-14B__p1_mm --no-reference
```

The canary job above covers 5 slides. [docs/GENERATION.md](docs/GENERATION.md) describes the complete-cohort job
files and the full workflow. `--no-reference` is needed because this repository does not contain the study's
generation records.

**6. Re-derive every reported statistic** from the study's generation records. This needs a local copy of the
records, which are not distributed with this repository
([docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)). With such a copy at `/path/to/records_copy`:

```bash
python3 tests/run_tests.py --medislate /path/to/MEDI-SLATE --records-from /path/to/records_copy --full
```

**7. Re-run the semantic-agreement analysis** from the generation records (one GPU for the two embedding steps):
`bash analysis/semantic/run_all.sh`, with the variables described in
[analysis/semantic/REPRODUCE.md](analysis/semantic/REPRODUCE.md).

## What is included, and what is not

| Included | Not included |
|---|---|
| All generation runners, metric code and analysis scripts, as frozen when the experiments ran | The model generation records (303 files, 91,452 records, 295 MB). They quote lecture-slide text of the dataset, and permission to redistribute them has not been established. Each file is listed with its SHA-256 in `RECORDS_MANIFEST.csv` |
| The complete prompt templates | The dataset (obtain it from its own repository at the pinned commit) |
| The 1,117-slide manifest and the fixed-subset manifests (Pilot-100, Human-100, Lecture 20) | Model weights |
| Job files with the exact interpreter, runner, arguments, seeds and budgets of every regenerable condition | Human annotations of any kind |
| Every analysis output for the 1,117-slide cohort; the initial-phase budget checks; bootstrap-frame logs; repeatability and canary summaries | Run logs (they identify machines) |
| Acceptance tests, and tools for setting up a workspace, regenerating outputs and drawing summary tables and figures | |

## Where the results are

| Path | Contents |
|---|---|
| `results/cohort_1117/` | Every analysis output for the complete 1,117-slide cohort (23 lectures) and for the fixed subsets |
| `results/cohort_1062/` | The two recount files of the initial 1,062-slide phase that hold the budget ladder and the concept-budget census |
| `results/EXPERIMENT_PROVENANCE.csv` | One row per condition: configuration, record counts and validity |
| `results/bootstrap_frames/` | The bootstrap sampling frame used for each experiment and each bootstrap call |
| `results/repeatability/` | Final-budget repeatability: InternVL3-14B and Gemma-4-31B, Pilot-100, two new sessions |
| `results/CANARY_REPRODUCIBILITY.csv` | Per-record regeneration check: 285 historical records regenerated byte-identically |
| `results/analysis_tables/` | Graph-query breakdown, relation agreement under normalization |
| `analysis/semantic/` | Semantic-agreement analysis: `semantic_*.csv` tables, chance baselines, robustness grid, validation checks, `Fig_semantic_vs_lexical.pdf`, per-run outputs in `runs/`, and the report |

The paper's results are in results/cohort_1117/; cohort_1062/ holds only the initial-phase budget checks cited in the paper.

Within `results/cohort_1117/`:
- `computational_evidence/results/` holds the main tables:
  - `CONFIGURATION_ENDPOINTS.csv`: validity and yield per configuration;
  - `FACTOR_AGREEMENT_*.csv`: agreement per factor;
  - `PRIMARY_COMPARATOR_RESULTS.csv`: source vs model;
  - `NORMALIZATION_ROBUSTNESS.csv`;
  - `YIELD_DECOMPOSITION.csv`;
  - `DESIGN_CROSSING.csv`.
- `publication_evidence/results/` holds the core recount.
- `analysis_recovery_2026_11/outputs/` holds the graph-query consistency results.

Statistics of the fixed subsets (Pilot-100, Human-100, the budget ladder and the concept-budget census) were not
extended to Lecture 20. They keep their original subset denominators and the original 22-lecture bootstrap frame, so
the budget-ladder and concept-budget-census values are the same in both cohort directories;
[docs/STATISTICAL_METHODS.md](docs/STATISTICAL_METHODS.md) explains this.

## Repository layout

| Path | Contents |
|---|---|
| `workspace/` | The frozen study tree: runners, metrics, prompts, manifests, configuration and analysis scripts, in the directory layout the code expects. Machine paths are replaced by placeholders that `tools/setup_workspace.py` fills in |
| `workspace/experiment_v2/code/`, `workspace/experiment_v3_main/code/` | Generation runners and metrics |
| `workspace/stage3_expansion_2026_11/` | Runner wrapper and Human-100 manifest of the bounded experiments |
| `workspace/analysis_recovery_2026_11/`, `workspace/publication_evidence/`, `workspace/computational_evidence/`, `workspace/manuscript_checks/` | Analysis scripts |
| `workspace/complete_cohort_extension/` | The 1,117-slide manifest, the regeneration job files, the analysis harness (`scripts/05_run_analyses.py`) and its helper scripts |
| `prompts/` | Prompt templates and their description |
| `models/`, `environment/`, `dataset/` | Model revisions and decoding; software environment; dataset commit and checksums |
| `results/` | Aggregate results (above) |
| `tools/` | `setup_workspace.py`, `regenerate.py`, `make_tables_figures.py` |
| `tests/run_tests.py` | Acceptance tests T1–T9 (the docstring describes each) |
| `analysis/semantic/` | Semantic-agreement analysis: plan, scripts `00`–`14`, `semlib.py`, `run_all.sh`, pinned encoders (`ENCODERS.json`), calibrated thresholds (`THRESHOLDS.json`), results and documentation |
| `tests/run_semantic_tests.py` | Tests S1–S8 of the semantic analysis (the docstring describes each) |
| `RECORDS_MANIFEST.csv` | The withheld generation-record files, with record counts and SHA-256 |
| `RELEASE_INVENTORY.csv`, `REPOSITORY_BUILD_LOG.json`, `SHA256SUMS.txt` | Per-file provenance and checksums |

Why the frozen code lives under `workspace/`: the runners verify their own hashes and the prompt hashes before they
generate. Their files are therefore kept byte for byte as they were run. Several of them still contain internal
project names and development notes in docstrings and comments; these do not affect execution. A few analysis
scripts carry recorded edits that change no computation (for example, the renamed comparator labels and result
identifiers in [docs/CHANGES.md](docs/CHANGES.md)); each edit is listed with its file hashes in `REPOSITORY_BUILD_LOG.json`.

### Prompt templates

The P0 (primary) prompt templates are **`v2_concepts.txt`** (concepts) and **`v2_triples.txt`** (relations). The
`v2_` prefix is the historical name of the prompt set and is part of the frozen files, which the runners verify by
hash; the files are therefore not renamed. P1 and P2 are the paraphrases `p1_*` and `p2_*`. `original_*.txt` and
`p*_relations.txt` are byte-identical aliases that the runners never read. Hashes and assembly:
[prompts/PROMPTS.md](prompts/PROMPTS.md).

## Licence

| Material | Licence |
|---|---|
| Code: runners, metrics, analysis scripts, tools, tests | MIT; see [`LICENSE`](LICENSE) |
| Prompt templates (`prompts/`, `workspace/*/prompts/`) | MIT, as part of the software; see [`LICENSE`](LICENSE) |
| Aggregate results, tables, figures and documentation (`results/`, `docs/`, the other `.md` and `.csv` files) | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |

The dataset, the model weights and the model generation records are not part of this repository and are not covered
by these licences; see [docs/PERMISSIONS.md](docs/PERMISSIONS.md).

## Citation

Citation information will be added when the paper is published.
