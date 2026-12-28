# Prompts

The prompt files are released verbatim under `workspace/experiment_v3_main/prompts/` and `workspace/experiment_v2/prompts/`.
`tests/run_tests.py` checks them against the hashes frozen in `v3_runner.py`. Every v3 record also stores
`prompt_file` and `prompt_sha256`.

| Wording | Concepts file (sha256, first 12) | Relations file (sha256, first 12) | Used by |
|---|---|---|---|
| P0 (primary) | `v2_concepts.txt` (ba990022f281) | `v2_triples.txt` (347f7ba57df6) | all P0 conditions, both runners |
| P1 (paraphrase 1) | `p1_concepts.txt` (b69e893c0782) | `p1_triples.txt` (b391990215bb) | prompt-wording conditions |
| P2 (paraphrase 2) | `p2_concepts.txt` (1d0ae9876419) | `p2_triples.txt` (3f3fca0b19bf) | prompt-wording conditions |

`original_concepts.txt` / `original_relations.txt` are byte-identical to the P0 files. `p1_relations.txt` /
`p2_relations.txt` are byte-identical to the corresponding `*_triples.txt`. The runners read `<prefix>_<task>.txt`
with task `concepts` or `triples`, so the alias files are never read. They are included only because they are part of
the frozen prompt directory.

## Assembly

A template has two placeholders, filled per record by `build_prompt` (identical code in both runners):

| Mode | `<<MODE_DESCRIPTION>>` | `<<INPUT_BLOCK>>` | Image passed |
|---|---|---|---|
| MM | `slide image and transcript` | `Slide image is provided.\n\nTranscript:\n` + transcript | yes |
| TX | `transcript only` | `Transcript:\n` + transcript | no |
| IMG | `slide image only` | `Slide image is provided. No transcript content is provided.` | yes |

The transcript is read with universal newlines and `.strip()`ped, and so is the final prompt. Because of this, the
CRLF line endings in some public MEDI-SLATE transcript files give exactly the same prompt as the LF copies used in
the original runs. This was verified for all 1,062 original slides; see `DATASET_COMPATIBILITY_CHECK.csv`.

The full prompt string of every historical record (`exact_prompt`) is **not** redistributed, because it embeds the
lecture transcript. Rebuild it from the public dataset and the template above. The canary showed that the rebuilt
prompt equals the stored one for 285 of 285 records.

## Output schemas and validity

* Concepts: JSON `{"concepts": [{"term": str, "category": str}, ...]}`.
* Relations: JSON `{"triples": [{"subject": str, "predicate": str, "object": str}, ...]}`.
* A record is *valid* (`v3_metrics.is_valid`) when the JSON parses (`json_parse_success`), matches the schema
  (`schema_valid`) and has no `generation_error`. `degenerate_repetition` is recorded as a diagnostic but does not
  enter the validity rule. Agreement metrics use valid records only.
