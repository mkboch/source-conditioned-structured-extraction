# Software and hardware environment

Each statement carries one of three provenance labels:

- **RECORDED**: written at generation time into every generation record, or into a run-time configuration file.
- **INFERRED**: read from the environment as it exists now (December 2026) or from installation history, and assumed
  to hold for earlier runs. Not historical evidence.
- **VERIFIED (canary / repeatability)**: shown by regenerating historical outputs and obtaining byte-identical raw
  outputs. This is behavioural evidence for the inputs tested; it does not prove that the package set was identical.

## Two Python environments

| Item | Base environment | Gemma overlay | Provenance |
|---|---|---|---|
| Used for | InternVL3-14B, Qwen3-VL-32B-Instruct, all analysis | Gemma-4-31B-it generation only | RECORDED (each record names its model) |
| Python | 3.13.11 | same interpreter (venv with `--system-site-packages`) | INFERRED |
| torch | 2.9.1+cu128 (CUDA 12.8, cuDNN 9.10.2) | inherited | INFERRED |
| transformers | 4.57.6 | 5.14.1 | v3 records: RECORDED (`transformers_version`). v2 records: not recorded; INFERRED |
| huggingface_hub / safetensors / hf-xet | 0.36.2 / 0.7.0 / 1.5.1 | 1.28.0 / 0.8.0 / 1.6.0 | INFERRED |
| accelerate, numpy, pillow, tokenizers | 1.12.0, 2.2.6, 12.1.0, 0.22.2 | inherited | INFERRED |
| flash-attention | not installed | same | INFERRED |
| dtype | bfloat16 | bfloat16 | RECORDED (`model_dtype`) |
| model revisions, decoding settings, token budgets, seeds, prompt hashes, dataset manifest hash | see `models/MODELS.md` | same | RECORDED |

Files:
- `requirements_base_core.txt`: pinned versions of the packages the code imports.
- `requirements_base_full.txt`: the complete package list of the base environment.
- `requirements_gemma_overlay.txt`: the packages that shadow the base inside the Gemma venv.

All three lists were captured on 2026-12-21 (INFERRED for earlier runs).

```bash
conda create -n slides python=3.13.11 && conda activate slides
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1
pip install -r environment/requirements_base_core.txt
python -m venv --system-site-packages gemma4_venv
gemma4_venv/bin/pip install -r environment/requirements_gemma_overlay.txt
```

## Hardware

- **GPU.** One NVIDIA H100 80GB HBM3 per generation job. INFERRED for the August/September 2026 runs; RECORDED in
  run logs from November 2026 on.
- **GPU driver.** 610.43.02 for the November 2026 runs and for the December 2026 extension, canary and repeatability
  runs. The driver used in August 2026 was **not recorded**.

## What the regeneration runs verified

**VERIFIED (canary, December 2026).** 285 of 285 historical records were regenerated with byte-identical raw output,
prompt and seed. They cover 5 Pilot-100 slides, all three models, the v2, v3 and stage-3 code paths, and every
condition. See `results/CANARY_REPRODUCIBILITY.csv`.

**VERIFIED (final-budget repeatability, December 2026).** InternVL3-14B and Gemma-4-31B were rerun on Pilot-100 in
two new independent sessions, at concepts 512 and relations 1,024 and 512, for MM, TX and IMG. The runs were compared
with the original records. See `results/repeatability/`.

**Not verified.**
- That the August 2026 package set was identical. No freeze was saved at the time.
- That outputs would be bitwise identical on other GPU models, drivers or library versions.

**INFERRED, not historical evidence.**
- The December 2026 installation history shows that, after 2026-08-18, only HTTP-client packages changed in the base
  environment.

## Semantic-agreement analysis (`analysis/semantic/`)

The semantic analysis uses two interpreters. Both package lists were captured on 2026-12-27; the runs were made on
2026-12-22 and 2026-12-23 with the same interpreters.

| Item | Analysis interpreter | Encoder interpreter | Provenance |
|---|---|---|---|
| Used for | everything except embedding (scripts 00–02, 04–14) | `03_embed.py` only | RECORDED (`run_all.sh`) |
| Python | 3.13.11 (the base environment above) | 3.10.20 | INFERRED |
| Key packages | numpy 2.2.6, scipy 1.18.0, matplotlib 3.11.0, huggingface_hub 0.36.2 | torch 2.6.0+cu124 (CUDA 12.4, cuDNN 9.1.0), transformers 4.46.3, sentence-transformers 3.3.1, tokenizers 0.20.3, safetensors 0.7.0, numpy 1.26.4 | INFERRED; encoder versions also RECORDED in `$SEMANTIC_WORK/embeddings/*/meta.json` |
| Hardware | Intel Xeon Platinum 8468 host (192 CPUs) | 1 × NVIDIA H100 80GB HBM3, driver 610.43.02 | RECORDED (embedding `meta.json`: device) / INFERRED |
| Encoders | n/a | `sentence-transformers/all-mpnet-base-v2` @ `e8c3b32e…`, `BAAI/bge-large-en-v1.5` @ `d4aa6901…`; SHA-256 of every file in `analysis/semantic/ENCODERS.json` | RECORDED |

Files:
- `requirements_semantic_encoders_core.txt`: pinned versions of the packages the embedding step imports.
- `requirements_semantic_encoders_full.txt`: the complete package list of the encoder environment.
