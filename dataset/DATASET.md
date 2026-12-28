# Dataset

- **Dataset:** MEDI-SLATE, a public collection of medical-imaging lecture slides (images and transcripts).
- **Commit:** `30a7e5b0677e95421e4ff56d13ed9a75ac9e4008`. The repository address is withheld in this anonymous
  version.
- **Layout used:** `Lectures/Lecture <N>/Images/Slide<k>.JPG` and `Lectures/Lecture <N>/Texts/Slide<k>.txt`, for
  N = 1…23.
- **Cohorts:**
  - the original 1,062-slide cohort: all slides of Lectures 1–19 and 21–23 (22 lectures);
  - the complete cohort: 1,117 slides, which adds the 55 slides of Lecture 20.
- **Files:**
  - `DATASET_CHECKSUMS.csv`: SHA-256 of all 2,234 files (image and transcript of each slide), with a flag for the
    original cohort.
  - `MANIFEST_1117_RELEASE_PATHS.csv`: one row per slide. Its `cohort` column is `initial-1062` or `Lecture20-extension`.

## Agreement with the study's inputs

- All 1,062 original images are byte-identical to the dataset files.
- 39 original transcripts are byte-identical. The other 1,023 differ only in line endings (CRLF in the dataset).
  The runners normalize line endings, so the model input strings are identical for all 1,062 slides.
- The Lecture 20 files were taken directly from the dataset at this commit.

`tests/run_tests.py --medislate DIR` verifies all 2,234 files.

The dataset's own optional model outputs were not used anywhere in this study.

The dataset contains lecturer names, institutional web addresses and contact details printed on slides. Model outputs
can reproduce them. The generation records are therefore not part of
this repository (`docs/REPRODUCIBILITY.md`, `docs/PERMISSIONS.md`).
