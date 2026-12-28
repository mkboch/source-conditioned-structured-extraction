# What you can reproduce, and what you need for it

The study's model generation records are **not in this repository**:
- 303 files;
- 91,452 records;
- 295 MB.

The records quote lecture-slide text of the dataset, and permission to redistribute that text has not been
established (see [PERMISSIONS.md](PERMISSIONS.md)). `RECORDS_MANIFEST.csv` lists every withheld file with its path,
record count and SHA-256, so any copy can be verified exactly. The records are not currently distributed.

**What is publicly reproducible** (levels 1–4) and **what needs the withheld records** (levels 5–6):

| Level | What you can do | What you need | How |
|---|---|---|---|
| 1. Inspect | Read every aggregate result, interval and classification; check file integrity; check the prompts against the hashes frozen in the runner | this repository | `python3 tests/run_tests.py` (T1–T5, T8) |
| 2. Summarize | Draw summary tables and figures from the aggregate results (not the paper's figures) | + matplotlib | `python3 tools/make_tables_figures.py --out DIR` |
| 3. Verify inputs | Confirm that your copy of the dataset is the one the study used, file for file | + MEDI-SLATE at commit `30a7e5b0` | `python3 tests/run_tests.py --medislate DIR` (T6) |
| 4. Generate | Run any condition of the job files with the study's runner, checkpoint, prompt, preprocessing, decoding, seed and budget, into a new directory, with all count, key and error checks | + GPU, the checkpoints at the pinned revisions, the environment in `environment/` | `tools/regenerate.py` with `--no-reference`; complete commands in [GENERATION.md](GENERATION.md) |
| 5. Compare with the study's outputs | Check that regenerated outputs equal the study's outputs record for record | + the generation records | `tools/regenerate.py` with `--expect-identical`; test T9 (`tests/run_tests.py` docstring) |
| 6. Re-derive all statistics | Rerun the complete analysis chain and compare every output byte for byte with `results/cohort_1117/` and `results/cohort_1062/` | + the generation records | `python3 tests/run_tests.py --medislate DIR --records-from RECORDS_DIR --full` (T7) |

## Levels 4 and 5: the job files

They are in `workspace/complete_cohort_extension/generation/`. [GENERATION.md](GENERATION.md) gives the complete
workflow and commands.

| Job file | Jobs | Generations | Content |
|---|---|---|---|
| `regen_jobs_original1062.json` | 41 | 62,658 | every complete-cohort condition on the original 1,062 slides (together with the Lecture 20 file: the complete 1,117-slide cohort) |
| `regen_jobs_canary.json` | 39 | 285 | 5 Pilot-100 slides × every model, runner and condition of the complete cohort |
| `regen_jobs_lecture20.json` | 41 | 3,245 | Lecture 20 for every complete-cohort condition |
| `regen_jobs_repeatability.json` | 8 | 3,600 | final-budget repeatability (InternVL3-14B, Gemma-4-31B; Pilot-100) |

Every job uses the study's runner, interpreter and arguments; only the output location is new.

`tools/regenerate.py` will not write into, or next to, reference records. It refuses:
- a non-empty output directory;
- resuming a v2 job;
- a v3 job that skipped records;
- an incomplete run.

The canary, Lecture 20 and repeatability job files reproduced the study's outputs (see below). The 1,062-slide job
file is derived from them by changing only the slide selection; it has not been run at full scale for this release.

## Levels 5 and 6: the generation records

The records are kept by the authors and are not distributed. In the authors' copy:
- `exact_prompt` is removed from every record (it embeds the transcript);
- paths are dataset-relative;
- e-mail addresses copied from slides are replaced by `[email-redacted-N]`.

`--records-from` takes the root of a copy laid out as `RECORDS_MANIFEST.csv` lists it. `tools/setup_workspace.py
--records-from` and test T4b check every file against the manifest before using it. Whether the records can be
shared depends on redistribution permission, which has not been established ([PERMISSIONS.md](PERMISSIONS.md)).

With the records, the analysis chain reproduces every file under `results/cohort_1117/` (34 files, including the
bootstrap-frame logs) and the two initial-phase recount files under `results/cohort_1062/` byte for byte (test T7).

## What the regeneration evidence shows

- **Canary.** 285 of 285 historical records were regenerated with byte-identical raw output, identical prompt and
  identical seed (`results/CANARY_REPRODUCIBILITY.csv`).
- **Final-budget repeatability.**
  - Design: Pilot-100, MM/TX/IMG, concepts at 512 tokens and relations at 512 and 1,024 tokens, for InternVL3-14B
    and Gemma-4-31B.
  - Result: the original session and two new sessions gave 3,600 of 3,600 regenerated records identical to the
    original (`results/repeatability/`).
- **Smoke test.** The GPU smoke test T9 regenerated one job per runner implementation and matched the reference
  records. Three of those records matched only up to the e-mail redaction described above.

These results were obtained on NVIDIA H100 GPUs with the software in `environment/ENVIRONMENT.md`. On other hardware
or library versions, outputs may differ.
