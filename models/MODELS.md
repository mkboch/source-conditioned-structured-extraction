# Models, revisions, serving, decoding and seeds

Every generation record stores `model_id` and `model_revision` (RECORDED).

| Model | Hub id | Revision (commit) | Environment | Serving (as implemented in the runners) |
|---|---|---|---|---|
| InternVL3-14B | `OpenGVLab/InternVL3-14B` | `419aa10d2db7da6c64382ad3124f79a60cec42aa` | base (Transformers 4.57.6) | `AutoModel` with `trust_remote_code` and the model's own `chat()`. Conversation template `internvl2_5`; dynamic 448 px tiling, at most 12 tiles plus a thumbnail |
| Gemma-4-31B-it | `google/gemma-4-31b-it` | `145dc2508c480a64b47242f160d286cff94a2343` | Gemma overlay (Transformers 5.14.1) | `AutoModelForMultimodalLM` with `AutoProcessor.apply_chat_template`. The image goes to the processor; no manual resizing |
| Qwen3-VL-32B-Instruct | `Qwen/Qwen3-VL-32B-Instruct` | `0cfaf48183f594c314753d30a4c4974bc75f3ccb` | base (Transformers 4.57.6) | `Qwen3VLForConditionalGeneration` with the processor chat template. Native resolution; no manual resizing |

```bash
huggingface-cli download OpenGVLab/InternVL3-14B --revision 419aa10d2db7da6c64382ad3124f79a60cec42aa
huggingface-cli download google/gemma-4-31b-it --revision 145dc2508c480a64b47242f160d286cff94a2343
huggingface-cli download Qwen/Qwen3-VL-32B-Instruct --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb
```

The runs used `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, so only these revisions were loaded. The weights are
not redistributed. Their licences at the pinned revisions are summarized in `docs/PERMISSIONS.md`.

## Decoding

Every record stores its settings in `generation_config` (RECORDED).

| Setting | Greedy conditions | Sampled conditions |
|---|---|---|
| `do_sample` | false | true |
| `temperature` | 0.0 (not used when not sampling) | 0.7. The bounded Human-100 experiment uses 1.0 |
| `top_p` | 1.0 | 1.0 |
| `top_k` | not set explicitly and not logged in the records; the checkpoint's generation-config default applied | not set explicitly and not logged in the records; the checkpoint's generation-config default applied |
| `max_new_tokens` | Concepts 512. Relations 1,024 in the final runs; 512 in the original P0 runs, used for the budget comparison | same |
| `eos_token_id` | Set to 151645 for InternVL3-14B only. Gemma and Qwen use the checkpoint default | same |
| dtype | bfloat16 | bfloat16 |

`top_k` is not set by the runners and is not stored in the study's `generation_config` records, so the default of
each checkpoint's `generation_config.json` at the pinned revision applied. It matters only for sampled runs; greedy
decoding does not use it.

| Model | Effective `top_k` | Source |
|---|---|---|
| InternVL3-14B | 50 | `generation_config.json` sets no `top_k`, so the Transformers default (50) applies |
| Gemma-4-31B-it | 64 | `generation_config.json` (`top_k: 64`) |
| Qwen3-VL-32B-Instruct | 20 | `generation_config.json` (`top_k: 20`); the Lecture 20 and canary `RESOLVED_GENERATION_CONFIG.jsonl` files record the same value |
| Qwen3.5-122B-A10B-FP8 (vLLM) | -1 (disabled) | served with `--generation-config vllm`, so the checkpoint's file was not used; its records log `top_k = -1` |

## Seeds

- **Base seeds.** `20260815` for greedy runs; `20260821`, `20260822` and `20260823` for sampled runs.
- **v3 runner (and the stage-3 wrapper that loads it).** Before each record the runner reseeds Python `random`,
  `PYTHONHASHSEED`, NumPy, torch CPU, all CUDA generators and `transformers.set_seed`, with

  ```python
  key = f"{base_seed}|{lecture}|{slide_id}|{mode}|{task}".encode()
  record_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**31 - 1)
  ```

  The seed is stored in each record as `record_seed`. For example, (20260815, Lecture1, Slide1, MM, concepts) gives
  1136816555. The seed depends only on the record's identity, so adding Lecture 20 changes no seed of the original
  1,062 slides.
  An earlier draft of this file described the derivation as "first 8 hexadecimal characters"; that was wrong. The
  code above is what the runner executes, and the stored seeds agree with it.
- **experiment_v2 runners** (P0 concepts and 512-token relations of InternVL and Gemma). One global seed per run,
  stored as `random_seed`. Decoding is greedy.

## Model selection

InternVL3-14B and Gemma-4-31B-it were baselines carried over from an earlier stage of the project, before the
technical admission gate was defined. Qwen3-VL-32B-Instruct was admitted through that gate. A further candidate,
MedGemma, failed the gate's health check on one of its six conditions and was not used.

## Bounded larger-model experiment

The Human-100 larger-model experiment (Stage 3 E) used `Qwen/Qwen3.5-122B-A10B-FP8` at revision
`a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9`, served through vLLM rather than Transformers. Each of its records stores:
- the serving description: a vLLM nightly build, `--generation-config vllm`, tensor-parallel 2 × pipeline-parallel 3,
  FP8;
- the request, with thinking disabled;
- the decoding settings: greedy and sampled (T = 0.7) conditions; concepts 512 tokens, relations 1,024 tokens.

The exact vLLM version was not recorded. This experiment is not covered by the regeneration job files.
