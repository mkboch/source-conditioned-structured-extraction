#!/usr/bin/env bash
# Full reproduction of the semantic-agreement analysis (analysis/semantic/REPRODUCE.md).
#
# Required environment:
#   SEMANTIC_WS        workspace made by tools/setup_workspace.py --records-from (needs the withheld generation records)
#   SEMANTIC_WORK      empty private working directory (encoder weights, vocabulary, embeddings, run scratch)
#   PY_ANALYSIS   analysis interpreter (environment/requirements_base_core.txt; Python 3.13)
#   PY_ENCODER    encoder interpreter  (environment/requirements_semantic_encoders_core.txt; Python 3.10, CUDA)
# Optional:
#   CUDA_VISIBLE_DEVICES  GPU for the two embedding steps (one GPU; about 2 minutes on an H100)
#   DATASET, OCR_DIR      dataset checkout at 30a7e5b0 and its slide OCR, for the worked example (step 14)
#
# Every step writes into analysis/semantic/ (public aggregates) or $SEMANTIC_WORK (private). Rerunning in a clean clone
# reproduces the committed files byte for byte (tests/run_semantic_tests.py --full compares them).
set -euo pipefail
: "${SEMANTIC_WS:?}" "${SEMANTIC_WORK:?}" "${PY_ANALYSIS:?}" "${PY_ENCODER:?}"
export SEMANTIC_WS SEMANTIC_WORK
cd "$(dirname "$0")"
A() { "$PY_ANALYSIS" -B "$@"; }

A 00_inventory.py                      # INPUT_FILES.csv, INPUT_INVENTORY.csv
A 01_vocabulary.py                     # private vocabulary; VOCABULARY_COUNTS.json
A 02_download_encoders.py              # pinned encoder weights; ENCODERS.json (file hashes)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY_ENCODER" -B 03_embed.py mpnet
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY_ENCODER" -B 03_embed.py bge
A 04_calibrate.py                      # THRESHOLDS.json

# exact matching (validation check a)
A 05_run_config.py exact_N0  --matcher exact --items N0 --scripts 13,11
A 05_run_config.py exact_E1  --matcher exact --items E1
A 05_run_config.py exact_N0c --matcher exact --items N0c
# primary configuration (with script 11 and the private near-threshold collection)
A 05_run_config.py sem_mpnet_p99_primary --matcher semantic --items primary --enc mpnet --pct p99 --scripts 13,11 --near
# robustness grid
for enc in mpnet bge; do
  for pct in p95 p99 p999; do
    for items in primary variant; do
      name="sem_${enc}_${pct}_${items}"
      [ "$name" = sem_mpnet_p99_primary ] && continue
      A 05_run_config.py "$name" --matcher semantic --items "$items" --enc "$enc" --pct "$pct"
    done
  done
done
# planned plain-dot-product results for the configurations affected by D1
for enc in mpnet bge; do
  for pct in p99 p999; do
    SEMANTIC_RAW_DOT=1 A 05_run_config.py "rawdot_${enc}_${pct}_variant" --matcher semantic --items variant --enc "$enc" --pct "$pct"
  done
done

A 06_validate_exact.py                 # check_a.json (stop rule)
A 07_checks_and_chance.py              # check_b.json, chance_baseline.csv, floor_test.json
A 08_tables.py                         # semantic_*.csv, validation_checks.md
A 09_figure.py                         # Fig_semantic_vs_lexical.pdf
A 10_topic_control.py                  # D2: chance_baseline_same_lecture.csv, semantic_topic_control.csv
A 11_like_for_like.py                  # D3: semantic_like_for_like_*.csv
A 12_verify_variants.py                # D5: variant_checks.json
A 13_tie_sensitivity.py                # D5: tie_sensitivity.json
if [ -n "${DATASET:-}" ] && [ -n "${OCR_DIR:-}" ]; then
  A 14_worked_example.py "$DATASET" "$OCR_DIR"   # D4: WORKED_EXAMPLE_SELECTION.json (+ private export)
fi
rm -rf __pycache__
echo "semantic analysis complete"
