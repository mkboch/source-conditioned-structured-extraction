# Reproducing the semantic-agreement analysis

The full method is in `METHODS.md`, the analysis plan (recorded before any semantic result was computed (an internal analysis plan, not registered with an external registry)) in `ANALYSIS_PLAN.md`, and the deviations in
`DEVIATIONS.md`.

## What you can do with this repository alone

No generation records, encoder or GPU are needed for these.

```bash
python3 tests/run_semantic_tests.py
```

This runs the following checks:

- the encoder and threshold pins;
- matcher unit tests: threshold, one-to-one Hungarian matching, the Jaccard formula, eligibility, the category rule
  for concepts and the per-component rule for relations;
- consistency of every result table with the per-run outputs in `runs/`;
- the validation flags;
- every number stated in `SEMANTIC_REPORT.md`;
- that no private file is tracked;
- that `ANALYSIS_PLAN.md` is byte-identical to the plan's own commit in the archived development history (SHA-256).

The like-for-like tables (`11_like_for_like.py`) and the figure (`09_figure.py`) can be regenerated from the committed
files.

## What needs the generation records

Everything else does: the vocabulary, the embeddings, threshold calibration, the 19 runs, the checks, the chance
baselines and the controls. The records are withheld (`docs/PERMISSIONS.md`), and the dataset must be obtained from
its own repository (`dataset/DATASET.md`).

With the records:

1. **Workspace.** Materialise it with the records, as for the published analysis (`README.md`, Quick start, step 3):
   `python3 tools/setup_workspace.py --medislate DIR --root WS --records-from RECORDS`.
2. **Environments.**
   - Analysis: `environment/requirements_base_core.txt` (Python 3.13.11, numpy 2.2.6, scipy 1.18.0, matplotlib
     3.11.0, huggingface_hub 0.36.2).
   - Encoders: `environment/requirements_semantic_encoders_core.txt` (Python 3.10.20, torch 2.6.0+cu124,
     transformers 4.46.3, sentence-transformers 3.3.1, numpy 1.26.4); the full list is
     `environment/requirements_semantic_encoders_full.txt`.
3. **Run everything.**

   ```bash
   SEMANTIC_WS=WS SEMANTIC_WORK=/path/to/empty/private/dir \
   PY_ANALYSIS=/path/to/python3.13 PY_ENCODER=/path/to/python3.10 CUDA_VISIBLE_DEVICES=0 \
   bash analysis/semantic/run_all.sh
   ```

   - `02_download_encoders.py` fetches both encoders at their pinned revisions from Hugging Face (about 1.7 GB) and
     rewrites `ENCODERS.json` with the SHA-256 of every file. An unchanged `ENCODERS.json` confirms the weights.
   - The embedding steps run offline on one GPU.
4. **Compare.** Compare with the committed files using `git status` / `git diff`: a faithful reproduction leaves the
   working tree unchanged. Then run `python3 tests/run_semantic_tests.py --full`, which regenerates every post-run
   output (scripts 06–13) from the runs and compares them byte for byte.
5. **Worked example (optional, D4).** It needs the dataset checkout and tesseract OCR of every slide image:

   ```bash
   cd DATASET/Lectures
   for f in Lecture*/Images/Slide*.JPG; do
     o="OCR_DIR/$(echo "$f" | sed 's#/Images/#__#; s#\.JPG##; s# #_#g')"
     tesseract "$f" "$o"
   done
   ```

   Then set `DATASET=... OCR_DIR=...` for `run_all.sh`. The public output is `WORKED_EXAMPLE_SELECTION.json`
   (numbers only). The item text goes to `$SEMANTIC_WORK/private/paper_example/` and must not be redistributed.

## Private by design

- **Kept under `$SEMANTIC_WORK`, never committed:**
  - the vocabulary and the embeddings;
  - the near-threshold pairs;
  - the worked-example items and the name list used to screen the worked example.
- **Excluded by `.gitignore`:** `near_threshold_examples.csv`, which `08_tables.py` writes next to the tables.
  All of these contain model-output text or personal names.

## Determinism notes

- **Runs on the committed embeddings.** All runs, tables and the figure regenerate byte-identically on the committed
  embeddings.
- **Ties at τ.** τ is a linear quantile and can coincide with an observed cosine. In the p95 component-wise relation
  variant, 501 (mpnet) and 858 (bge) comparisons lie within 10⁻¹² of τ. Their decisions depend on floating-point
  summation order (D5).
  - With τ − 10⁻¹² the results are identical; with τ + 10⁻¹², 44 and 33 values change in the 4th decimal.
  - No verdict changes either way (`tie_sensitivity.json`).
- **Other hardware.** Embeddings computed on other GPUs or library versions may differ in the last bits. Thresholds
  and results can then differ slightly from the committed ones; the pinned environment and an H100 reproduced them.
  See `SEMANTIC_REPORT.md`, Environment.
