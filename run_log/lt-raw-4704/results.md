# lt-raw-4704 — results

## Fold 0, exploratory (scored 2026-12-25, on the laptop)

**Cohort:** fold 0 held-out, 30 examinations / 29 patients. **Model:** LesionTracer, raw SUV, trainer `autoPET3_Trainer_MANU_e500es`; early stop after epoch 199 (last gain at epoch 91). **Checkpoint rule (pre-declared):** best EMA = primary, final = secondary. **Scoring:** `scripts/evaluate_segmentation.py --manifest` (WSL `~/venvs/autopet3`) on predictions copied from the cluster (72 files, SHA-256 matched). Reports, laptop only: `runs/lesiontracer/lt-e500es-raw-v1/evaluation_f0_{best,final}/`, both `complete`.

Paired comparison with [lt-norm-4705](../lt-norm-4705/results.md) on the same exams, references and PET files. Full tables: `evaluation/lt_raw_vs_norm_fold0/comparison_{best,final}.md` (`compare.py` was written before the raw scores existed).

| Metric | raw best | norm best | raw final | norm final |
|---|---|---|---|---|
| Dice mean / median | 0.689 / 0.780 | 0.660 / 0.724 | 0.710 / 0.819 | 0.682 / 0.769 |
| Recall C1, all | 50.0 % | 50.9 % | 54.8 % | 50.1 % |
| Recall C1, ≥ 0.1 mL | 69.4 % | 71.2 % | 75.8 % | 69.2 % |
| Recall C1, < 1 mL | 24.9 % | 24.5 % | 30.8 % | 26.6 % |
| Precision C1 | 77.9 % | 80.8 % | 73.2 % | 81.4 % |
| FP / FN volume mean (mL) | 2.6 / 4.7 | 3.0 / 5.9 | 4.4 / 4.2 | 2.2 / 8.9 |
| TMTV absolute error mean (mL) | 38.3 | 56.6 | 42.9 | 43.9 |

- Primary (best): norm − raw Dice −0.029, 95 % patient bootstrap [−0.081, +0.018]. Raw better on 16 exams, norm on 11, within 0.01 on 3.
- One exam (`PETCT_bb45bfcffd`, raw 0.767, norm 0.281) supplies over half of the mean difference.
- Pre-declared rule (norm needs Dice +0.02 with no recall drop ≥ 0.1 mL): **not met on fold 0**. One fold, one seed: exploratory. The decision waits for all five folds.
