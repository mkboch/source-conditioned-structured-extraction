# Generating model outputs

Every generation of the study can be repeated with:
- the study's own runners, checkpoints, prompts, preprocessing, decoding settings, seeds and token budgets;
- `tools/regenerate.py`, which writes into a new directory and checks the result.

You need:
- a GPU with enough memory for the model (the study used one NVIDIA H100 80GB per job);
- the environment in [../environment/ENVIRONMENT.md](../environment/ENVIRONMENT.md);
- the checkpoints at the pinned revisions in [../models/MODELS.md](../models/MODELS.md).

## 1. Prepare

Download the checkpoints. The runners load them offline from the local Hugging Face cache:

```bash
huggingface-cli download OpenGVLab/InternVL3-14B --revision 419aa10d2db7da6c64382ad3124f79a60cec42aa
huggingface-cli download google/gemma-4-31b-it --revision 145dc2508c480a64b47242f160d286cff94a2343
huggingface-cli download Qwen/Qwen3-VL-32B-Instruct --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb
```

Then set up a workspace. Gemma-4-31B needs the separate Gemma environment, given with `--gemma-python`:

```bash
python3 tools/setup_workspace.py --medislate /path/to/MEDI-SLATE --root /abs/path/ws \
    --base-python /path/to/env/bin/python3 --gemma-python /path/to/gemma4_venv/bin/python
```

If you will not run Gemma jobs, leave out `--gemma-python`:

```bash
python3 tools/setup_workspace.py --medislate /path/to/MEDI-SLATE --root /abs/path/ws \
    --base-python /path/to/env/bin/python3
```

## 2. The job files

All job files are in `/abs/path/ws/complete_cohort_extension/generation/`. Each job names the interpreter, the runner
script and the complete argument list of one study condition. The arguments include model id, revision, evidence
modes, task, prompt prefix, condition name, token budget, base seed, slide manifest and slide selection. Only the
output directory is filled in at run time.

| Job file | Jobs | Generations | What it covers |
|---|---|---|---|
| `regen_jobs_original1062.json` | 41 | 62,658 | **The complete original cohort**: every complete-cohort condition on all 1,062 slides of Lectures 1–19 and 21–23 |
| `regen_jobs_lecture20.json` | 41 | 3,245 | The same 41 conditions on the 55 slides of Lecture 20 |
| `regen_jobs_canary.json` | 39 | 285 | A check: 5 Pilot-100 slides, every model, runner and condition |
| `regen_jobs_repeatability.json` | 8 | 3,600 | The final-budget repeatability study (InternVL3-14B and Gemma-4-31B, Pilot-100, two sessions) |

**Complete 1,117-slide cohort = `regen_jobs_original1062.json` + `regen_jobs_lecture20.json`.** This is the workflow
the study itself followed: the original runs on 1,062 slides, then Lecture 20. Seeds depend only on the identity of a
record (`models/MODELS.md`), so the two parts together are equivalent to one run over 1,117 slides.

How `regen_jobs_original1062.json` was made:
- it is derived mechanically from the Lecture 20 jobs, by setting the slide manifest and the slide selection to the
  frozen 1,062-slide manifest;
- for the 39 conditions that also have a canary job, the derived job was checked to equal the canary job except for
  the slide selection. The canary jobs reproduced the study's outputs byte for byte;
- the derivation is recorded in `REPOSITORY_BUILD_LOG.json`.

This job file has not itself been run at full scale. It describes how the original runs can be repeated.

The 41 conditions:

| Model | Conditions |
|---|---|
| InternVL3-14B, Gemma-4-31B | P0 concepts and 512-token relations, MM/TX/IMG (v2 runner); P0 1,024-token relations, MM/TX/IMG; P1 and P2 concepts and relations, MM; three sampled seeds (T = 0.7) for concepts and relations, MM |
| Qwen3-VL-32B-Instruct | P0 concepts (512) and relations (1,024), MM/TX/IMG; P1 and P2, MM; three sampled seeds, MM; P0 repeat, MM; P0 512-token relations, MM/TX/IMG |

The bounded experiments listed in [STUDY_DESIGN.md](STUDY_DESIGN.md) use fixed subsets and are not covered by job
files:
- second temperature;
- larger model;
- budget ladder;
- concept-budget census;
- visual resolution.

Their settings are recorded in `results/EXPERIMENT_PROVENANCE.csv`.

## 3. Run

Run one job:

```bash
python3 tools/regenerate.py --jobs /abs/path/ws/complete_cohort_extension/generation/regen_jobs_original1062.json \
    --out-root /abs/path/new_output_dir --workdir /abs/path/ws/experiment_v3_main --gpus 0 \
    --only InternVL3-14B__final_P0_rel1024 --no-reference
```

Run several jobs in parallel. Jobs are distributed over the listed GPUs, one model load per GPU:

```bash
python3 tools/regenerate.py --jobs /abs/path/ws/complete_cohort_extension/generation/regen_jobs_lecture20.json \
    --out-root /abs/path/new_output_dir_l20 --workdir /abs/path/ws/experiment_v3_main --gpus 0,1,2,3 --no-reference
```

Notes:
- `--out-root` must be a new or empty directory.
- `--no-reference` is required because the study's generation records are not distributed with this repository
  ([REPRODUCIBILITY.md](REPRODUCIBILITY.md)).
- With the records available locally, replace `--no-reference` with `--expect-identical`. Each new output is then
  compared with the study's output.
- An interrupted run can be continued with `--resume`, except for the two v2-runner jobs (`*__v2_full1062_P0_512`),
  which must be restarted in a new directory.

After each job, `regenerate.py` checks:
- the number of executed generations;
- that the record keys equal selection × modes × tasks;
- that there are no duplicate keys and no generation errors;
- the runner's exit status.

Results go to `REGEN_REPORT.json` and `REGEN_COMPARISON.csv` in the output directory.

## 4. Analyse new outputs

The analysis harness (`complete_cohort_extension/scripts/05_run_analyses.py`) reads records from the study's directory
layout, the layout listed in `RECORDS_MANIFEST.csv`. To analyse outputs you generated yourself, place each job's
records at the path named in the job's `reference` entries.
- Most jobs map one to one onto a records file.
- For the jobs whose reference names a merged file with a `task` (`final_task_specific/merged/<model>.jsonl`), that
  file must contain the job's records for that task.
- For the Lecture 20 jobs, use the paths of `regen_jobs_lecture20.json`. The harness adds Lecture 20 to each
  condition for the 1,117 cohort.

Then run:

```bash
cd /abs/path/ws/complete_cohort_extension
python3 scripts/05_run_analyses.py 1117
```

The study's outputs were byte-identical across regenerations on its hardware and software (canary: 285/285;
repeatability: 3,600/3,600). Outputs generated on other GPUs or library versions may differ, and so may the
statistics.
