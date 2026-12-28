# Study design

## Question

Structured extraction turns a lecture slide into a set of **concepts** (term plus category) and a set of
**relations** (subject, predicate, object). This study asks which configuration choices change that output, and by
how much. It also asks how reproducible the output is when the same configuration is run again.

The outcome measures compare outputs with each other. Nothing in the study judges whether an output is correct.

## Data

The data are the lecture slides of MEDI-SLATE at commit `30a7e5b0677e95421e4ff56d13ed9a75ac9e4008`: one
medical-imaging lecture series, with an image and a transcript for each slide. See
[../dataset/DATASET.md](../dataset/DATASET.md).

| Cohort or subset | Slides | Lectures | Definition | Manifest |
|---|---|---|---|---|
| Complete cohort | 1,117 | 23 | every slide of Lectures 1–23 | `workspace/complete_cohort_extension/EXPANDED_MANIFEST.csv`; `dataset/MANIFEST_1117_RELEASE_PATHS.csv` |
| Original cohort | 1,062 | 22 | every slide of Lectures 1–19 and 21–23; the original runs did not include Lecture 20 | `workspace/experiment_v3_main/manifests/milu1062_manifest.csv` |
| Pilot-100 | 100 | 21 | rows 1, 11, …, 991 of the original manifest | `workspace/experiment_v3_main/manifests/pilot100_manifest.csv` |
| Human-100 | 100 | 22 | stratified sample of the original cohort. The name is historical: **no human judgement is used with it in this repository** | `workspace/stage3_expansion_2026_11/manifests/HUMAN100_FROZEN_MANIFEST.csv` |

Pilot-100 and Human-100 share 9 slides.

**Names used in the paper.**

| Repository name | Name in the paper | Role in the paper |
|---|---|---|
| Human-100 | the paper's 100-slide subset | Table 3: temperature subset and larger-model check |
| Pilot-100 | the screening pilot | screening pilot |

No human judgement is used anywhere in this repository. "Human-100" is a historical file name only.

## Models

| Model | Revision | Role |
|---|---|---|
| InternVL3-14B | `419aa10d2db7da6c64382ad3124f79a60cec42aa` | main study |
| Gemma-4-31B-it | `145dc2508c480a64b47242f160d286cff94a2343` | main study |
| Qwen3-VL-32B-Instruct | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` | main study, admitted through a technical gate (see [LIMITATIONS.md](LIMITATIONS.md)) |
| Qwen3.5-122B-A10B-FP8 | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` | bounded larger-model experiment on Human-100 only |

Serving, decoding and seeds: [../models/MODELS.md](../models/MODELS.md).

## Factors

| Factor | Levels | Scope |
|---|---|---|
| Evidence source | MM (image and transcript), TX (transcript only), IMG (image only) | complete cohort, all three main models |
| Model | three main models | complete cohort |
| Prompt wording | P0 (primary), P1, P2 (paraphrases) | complete cohort, MM, all three main models |
| Decoding | greedy; sampled at T = 0.7 with three seeds | complete cohort, MM, all three main models |
| Relation output budget | 512 vs 1,024 tokens | complete cohort, MM/TX/IMG, all three main models |
| Repeat run | the same greedy configuration run again | complete cohort, MM, Qwen3-VL (P0 repeat); Pilot-100, MM/TX/IMG, InternVL3 and Gemma-4 (final-budget repeatability, two new sessions) |
| Second temperature | T = 1.0, two seeds | Human-100 (bounded) |
| Larger model | Qwen3.5-122B-A10B-FP8 | Human-100 (bounded) |
| Budget ladder | relations at 1,536 and 2,048 tokens | outputs still invalid at 1,024 (bounded) |
| Concept budget | concepts at 1,024 tokens | outputs invalid at 512 (bounded) |
| Visual resolution | InternVL at most 1 or 6 tiles; Qwen image edge 448 or 896 px | Pilot-100, IMG only (bounded) |

The factors are **not fully crossed**: each factor varies around the P0, greedy, MM configuration.
`results/cohort_1117/computational_evidence/results/DESIGN_CROSSING.csv` lists which combinations exist. Every
condition, with its record counts and validity, is listed in `results/EXPERIMENT_PROVENANCE.csv`. Its `scope` column
says whether the condition covers the complete cohort (`full_cohort_extended`) or a fixed subset
(`bounded_not_extended`).

## Tasks and output schemas

- **Concepts:** `{"concepts": [{"term": ..., "category": ...}]}`
- **Relations:** `{"triples": [{"subject": ..., "predicate": ..., "object": ...}]}`

A record is valid when its JSON parses and matches the schema, and no generation error occurred. Prompt assembly and
validity are described in [../prompts/PROMPTS.md](../prompts/PROMPTS.md).

## Downstream graph queries

A fixed set of 30 queries is asked of the concept and relation graphs built from each configuration's outputs.
Changes in their answers are reported in `analysis_recovery_2026_11/outputs/` and
`results/analysis_tables/QUERY_INVENTORY.csv`. The queries were written by an AI agent acting for the authors and
frozen before evaluation; no human expert selected them, and they were not independently annotated.

## How the study grew

The original experiments ran in August–September 2026 on the 1,062-slide cohort. The bounded experiments followed in
November 2026. In December 2026 Lecture 20 was generated for every complete-cohort condition, with the original
runners, checkpoints and settings, giving the 1,117-slide cohort. The canary and repeatability checks were run at
the same time. The protocol details, including which choices were made after seeing results, are in
[LIMITATIONS.md](LIMITATIONS.md).
