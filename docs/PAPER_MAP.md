# Where each table and figure of the paper comes from

This file maps each table and figure of the paper to the repository file(s) that hold its values.

Path conventions:
- `L/` is `results/cohort_1117/computational_evidence/results/`, the 1,117-slide lexical results.
- `S/` is `analysis/semantic/`.

| Paper | Repository file(s) | Notes |
|---|---|---|
| Table 1 | none | Literature summary, no data |
| Table 2 | `models/MODELS.md` | Models, revisions, serving and decoding settings |
| Table 3 | `docs/STUDY_DESIGN.md` (Human-100) | The 100-slide temperature subset and larger-model check; see "Names used in the paper" |
| Tables 4–5 | `S/WORKED_EXAMPLE_SELECTION.json` | Worked example: selection counts, per-pair J values and match counts. The item text is private (`docs/PERMISSIONS.md`) |
| Table 6 | `S/semantic_source_agreement.csv`, `S/semantic_model_pairs.csv` | Source agreement and model-pair agreement (semantic and lexical) |
| Table 7 | `L/CONFIGURATION_ENDPOINTS.csv` | Configuration endpoints. The semantic rerun is in `S/runs/sem_mpnet_p99_primary/results/CONFIGURATION_ENDPOINTS.csv` |
| Table 8 | `S/semantic_comparator_sensitivity.csv`, `L/PRIMARY_COMPARATOR_RESULTS.csv` | Comparator sensitivity (semantic) and the published lexical comparators |
| Table 9 | `L/FACTOR_AGREEMENT_FULL_PAIRWISE.csv`, `L/FACTOR_AGREEMENT_100.csv` | Prompt minus seed (column `diff_disagreement_a_minus_b`, with `ci95_low` and `ci95_high`), in rows with `factor_a` = "prompt wording (P0/P1/P2, greedy)". Full-cohort column: `FACTOR_AGREEMENT_FULL_PAIRWISE.csv`, `factor_b` = "seed at T0.7". Subset columns (n, T = 0.7 and T = 1.0): `FACTOR_AGREEMENT_100.csv`, block `Human-100`, `factor_b` = "seed at T0.7" and "seed at T1.0"; n is `N_common_slides` |
| Table 10 | `results/cohort_1117/publication_evidence/results/EXPERIMENT_RECOUNT.json` | The identical copy in `publication_evidence/derived/` |
| Table 11 | `L/DOWNSTREAM_QUERY_BY_AXIS.csv` | Downstream graph queries by axis |
| Table A.1 | `prompts/` (`prompts/PROMPTS.md`, `prompts/templates/`) | Prompt templates |
| Table B.1 | `S/semantic_primary_deltas.csv`, `L/PRIMARY_COMPARATOR_RESULTS.csv` | Semantic and lexical source-minus-model deltas, CIs and verdicts |
| Table B.2 | `S/semantic_robustness_grid.csv` | Encoder × threshold × item-text grid |
| Figure 1 | none | Schematic, no data |
| Figure 2 | `S/semantic_factor_agreement.csv` | Matched-factor analogue |
| Figure 3 | `L/PRIMARY_COMPARATOR_RESULTS.csv`, `S/semantic_primary_deltas.csv` | Same values as Table B.1 |
| Figure 4 | `results/cohort_1117/publication_evidence/results/EXPERIMENT_RECOUNT.json` | Same values as Table 10 |
| Budget checks of the initial 1,062-slide phase | `results/cohort_1062/publication_evidence/results/EXPERIMENT_RECOUNT.json` (`C_ladder`), `results/cohort_1062/publication_evidence/results/CORE_RECOUNT.json` (`concept_budget_A1`) | Budget ladder and concept-budget census. The same values are in the `results/cohort_1117/` copies of both files |

Per-run copies of the same file names also exist in `S/runs/<configuration>/results/` (the semantic reruns).

The paper uses the files listed above.
