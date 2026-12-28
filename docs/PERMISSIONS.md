# Licences and permissions

## Licences of this repository

| Material | Licence |
|---|---|
| Code: runners, metrics, analysis scripts, tools, tests | MIT License; see [`../LICENSE`](../LICENSE) |
| Prompt templates (`prompts/templates/`, `workspace/experiment_v2/prompts/`, `workspace/experiment_v3_main/prompts/`) | MIT License, as part of the software |
| Aggregate results, tables, figures, manifests, job files and documentation | Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/ |

The results were computed from model outputs on the MEDI-SLATE dataset. The CC BY 4.0 licence covers the authors'
results; it grants no rights in the dataset itself.

## Not in this repository

| Material | Status |
|---|---|
| Model generation records (303 files, listed in `RECORDS_MANIFEST.csv`) | **Not distributed.** The records quote slide text of the dataset, including lecturer names, course codes and course web addresses. The dataset repository has no licence file at the pinned commit, and permission to redistribute text derived from it has not been established. A dataset's public availability is not treated as permission to redistribute it |
| Dataset images and transcripts | Obtain them from the dataset's own repository at commit `30a7e5b0` ([../dataset/DATASET.md](../dataset/DATASET.md)) |
| Model weights | Obtain them from the model repositories at the pinned revisions (below) |

The results contain lists of short technical terms taken from model outputs: `NORMALIZATION_MERGE_AUDIT.csv`,
`ABBREVIATION_DICTIONARY_AUTOEXTRACTED.csv`, and the graph-query terms in `QUERY_INVENTORY.csv` and
`graph_query_*.csv`. They contain generic vocabulary such as "computed tomography" or "fourier transform", with no
personal names, addresses or course codes.

## Model licences at the pinned revisions

These were read from the Hugging Face model-card metadata at each revision.

| Model | Revision | Licence metadata at that revision | Licence file at that revision |
|---|---|---|---|
| InternVL3-14B | `419aa10d2db7da6c64382ad3124f79a60cec42aa` | `apache-2.0`, with `license_name: qwen` and a link to the Qwen2.5-72B licence. The card text says the model is released under the MIT License and uses Qwen2.5 under Apache-2.0 | none |
| Gemma-4-31B-it | `145dc2508c480a64b47242f160d286cff94a2343` | `apache-2.0`; the linked Gemma 4 licence page resolves to the Apache License 2.0 | none |
| Qwen3-VL-32B-Instruct | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` | `apache-2.0` | none |
| Qwen3.5-122B-A10B-FP8 (bounded experiment) | `a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9` | `apache-2.0` | Apache License 2.0 |

The weights are not redistributed. Users of the models are bound by the models' own terms.

## Semantic-agreement analysis

| Material | Status |
|---|---|
| Encoders `sentence-transformers/all-mpnet-base-v2` @ `e8c3b32edf5434bc2275fc9bab85f82640a19130` (Apache-2.0) and `BAAI/bge-large-en-v1.5` @ `d4aa6901d3a41ba39fb536a557fa166f842b0e09` (MIT) | Not redistributed; `02_download_encoders.py` fetches them at the pinned revision and records file hashes |
| Aggregate semantic results (`analysis/semantic/`) | CC BY 4.0, like the other aggregate results |
| Vocabulary, embeddings, near-threshold pairs and worked-example items | **Not distributed.** They contain model-output text derived from the dataset. They are written only to the private working directory, or to a git-ignored file |
| Name list used to screen the worked example | **Not distributed** (personal names) |

Whether the dataset and model terms allow depositing the model outputs is an open question; the outputs stay
withheld.
