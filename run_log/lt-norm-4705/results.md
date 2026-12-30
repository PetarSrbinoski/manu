# lt-norm-4705 — results

## Fold 0, exploratory (scored 2026-12-23)

**Cohort:** fold 0 held-out, 30 examinations / 29 patients (autoPET lymphoma, seed-20261006 split). **Model:** LesionTracer, liver-normalized SUV input, trainer `autoPET3_Trainer_MANU_e500es`; early stop after epoch 239 (last gain at epoch 164, best EMA pseudo Dice 0.838). **Checkpoint rule (pre-declared):** best EMA = primary, final = secondary. **Scoring:** `scripts/evaluate_segmentation.py --manifest` against the original SUV reference on the native PET grid; both reports `complete`.

Reports (cluster): `~/runs/lesiontracer/lt-e500es-livernorm-v1/evaluation_f0_best/` and `evaluation_f0_final/` (`per_case.csv`, `reference_lesions.csv`, `metrics.json`, `summary.json`, `manifest.json`). They were run on the login node; the Slurm attempt 4837 on `hpc-queue` failed because those nodes have no Singularity.

| Metric | best (primary) | final |
|---|---|---|
| Dice per exam, mean / median | **0.660** / 0.724 | 0.682 / 0.769 |
| Lesion recall, any overlap (C1), pooled | **50.9 %** (357/702) | 50.1 % (352/702) |
| — large ≥ 10 mL | 97.4 % (76/78) | 93.6 % |
| — medium 1–10 mL | 88.9 % (177/199) | 83.4 % |
| — small < 1 mL | 24.5 % (104/425) | 26.6 % |
| Lesion precision (C1), pooled | 80.8 % (FP 91) | 81.4 % (FP 83) |
| F1 (C1) | 0.624 | 0.621 |
| FP volume per exam, mean / median (mL) | 3.0 / 0.84 | 2.2 / 0.58 |
| FN volume per exam, mean (mL) | 5.9 | 8.9 |
| TMTV absolute error, mean / median (mL) | 56.6 / 26.2 | 43.9 / 19.0 |
| TMTV signed error, mean (mL) | −39.7 (under-segments) | −25.0 |
| SUVmax absolute error, mean / median | 2.1 / 0.0 | 4.3 / 0.0 |

C2 and C3 are the evaluator's stricter matching criteria. Best checkpoint: C2 recall 29.9 %, F1 0.357; C3 F1 0.516.

### Context, not a paired comparison
The U-Net 128³ research baseline (five folds, 145 exams) has mean Dice 0.558, C1 recall 44.4 % (< 1 mL: 19.2 %), C1 precision 44.7 %, mean FP volume 47.7 mL and mean TMTV absolute error 135.9 mL. Those numbers cover different and more patients, and the U-Net fold-0 per-exam report is not available locally or on the cluster. A paired comparison needs the U-Net fold-0 per-case report.

### What this does and does not show
- Exploratory, one fold, 30 exams. Fold-to-fold variation is likely ±0.05 Dice or more.
- It says nothing yet about liver normalization: the raw arm (4704) has no fold 0 result.
- Small lesions (< 1 mL, 61 % of reference lesions) are still mostly missed. Detection of lesions ≥ 1 mL is high.
- The best vs final difference is reported, not used to change the pre-declared rule (best = primary).

## Fold 1, exploratory (scored 2026-12-23, on the laptop)

**Cohort:** fold 1 held-out, 29 examinations / 29 patients. **Model:** same lane; fold 1 early stop after epoch 214 (last gain at epoch 139, best EMA pseudo Dice 0.856). **Checkpoint rule:** best = primary, final = secondary.

**How it was scored:** predictions copied from the cluster (70 files, SHA-256 checked: `heldout_f1.cluster.sha256`) to `runs/lesiontracer/lt-e500es-livernorm-v1/heldout_f1/` on the laptop. The manifests were re-rooted to laptop paths as new `*.local.json` files; the originals are unchanged. Scored with the same `scripts/evaluate_segmentation.py` in WSL (venv `~/venvs/autopet3`; library versions may differ from the cluster env and are recorded in `manifest.json`). Reference data: the laptop `data/autopet-v2-lymphoma`, checksum-matched to the cluster copy on 2026-12-20. Reports (laptop only): `runs/lesiontracer/lt-e500es-livernorm-v1/evaluation_f1_best/`, `evaluation_f1_final/`, both `complete`.

| Metric | best (primary) | final |
|---|---|---|
| Dice per exam, mean / median | **0.762** / 0.861 | 0.772 / 0.848 |
| Lesion recall C1, pooled | **62.9 %** (399/634) | 64.8 % (411/634) |
| — large ≥ 10 mL | 100 % (80/80) | 100 % |
| — medium 1–10 mL | 85.6 % (178/208) | 88.0 % |
| — small < 1 mL | 40.8 % (141/346) | 42.8 % |
| Lesion precision C1, pooled | **56.4 %** (FP 325) | 56.7 % (FP 330) |
| F1 (C1) | 0.595 | 0.605 |
| FP volume per exam, mean / median (mL) | 12.5 / 0.51 | 21.0 / 1.11 |
| FN volume per exam, mean (mL) | 4.6 | 3.7 |
| TMTV absolute error, mean / median (mL) | 99.5 / 26.9 | 107.1 / 28.6 |
| TMTV signed error, mean (mL) | −40.3 | −14.8 |
| SUVmax absolute error, mean | 13.7 | 13.2 |

**False positives are concentrated:** two exams account for 199 of the 325 C1 false positives (61 %). `PETCT_ddbb3c69f0` has 113 FP, 136 mL, Dice 0.69, 74 reference lesions and TMTV 1486 mL. `PETCT_a4ff5d0d9d` has 86 FP, 185 mL, Dice 0.46. Only one exam has Dice < 0.3: `PETCT_0223010e46` (Dice 0, reference 0.1 mL).

## Fold 2, exploratory (scored 2026-12-30, on the laptop)

**Cohort:** fold 2 held-out, 29 examinations / 29 patients. **Model:** same lane (jobs 4705 and 4845); early stop after epoch 233 (last gain at epoch 158, best EMA pseudo Dice 0.861), complete 2026-12-28 15:21. **Checkpoint rule:** best = primary, final = secondary.

**How it was scored:** as fold 1, with predictions copied from the cluster (70 files, SHA-256 matched: `heldout_f2.cluster.sha256`), new `*.local.json` manifests and `~/venvs/autopet3`. The unchanged evaluator ran in three parts per checkpoint; the parts were merged in the original case order with the evaluator's own `summarize` (`merged_from_shards` in `manifest.json`). Reports (laptop only): `runs/lesiontracer/lt-e500es-livernorm-v1/evaluation_f2_{best,final}/`, both `complete`.

| Metric | best (primary) | final |
|---|---|---|
| Dice per exam, mean / median | **0.704** / 0.819 | 0.709 / 0.824 |
| Lesion recall C1, pooled | **50.5 %** (282/558) | 50.0 % (279/558) |
| — ≥ 0.1 mL | 68.7 % (281/409) | 68.2 % |
| — large ≥ 10 mL | 98.5 % (64/65) | 96.9 % |
| — medium 1–10 mL | 85.5 % (153/179) | 83.8 % |
| — small < 1 mL | 20.7 % (65/314) | 21.0 % |
| Lesion precision C1, pooled | **62.8 %** (FP 206) | 72.5 % (FP 129) |
| F1 (C1) | 0.560 | 0.592 |
| FP volume per exam, mean / median (mL) | 8.1 / 1.02 | 5.8 / 0.50 |
| FN volume per exam, mean (mL) | 5.8 | 9.5 |
| TMTV absolute error, mean / median (mL) | 66.5 / 19.8 | 64.6 / 21.0 |
| TMTV signed error, mean (mL) | −39.2 | −37.2 |
| SUVmax absolute error, mean | 1.6 | 1.7 |

**Five exams have Dice < 0.3 (best):** `PETCT_1f6b6b0548` (0.00, reference 1.2 mL), `PETCT_4076ea9a15` (0.00, 4.0 mL), `PETCT_108c1763d4` (0.07, 90.8 mL, only 3.1 mL predicted), `PETCT_ac75e49284` (0.20, 110 mL of false positives) and `PETCT_05808cf24e` (0.23, 237 mL reference, 75 mL predicted).

## Folds 0 + 1 + 2 together (88 exams / 87 patients, exploratory)

| Metric | best (primary) | final |
|---|---|---|
| Dice per exam, mean / median | **0.708** / 0.818 | 0.720 / 0.827 |
| Lesion recall C1, pooled | **54.8 %** (1038/1894) | 55.0 % (1042/1894) |
| — ≥ 0.1 mL | 73.0 % (1012/1387) | 72.6 % |
| — large ≥ 10 mL | 98.7 % (220/223) | 96.9 % |
| — medium 1–10 mL | 86.7 % (508/586) | 85.2 % |
| — small < 1 mL | 28.6 % (310/1085) | 30.1 % |
| Lesion precision C1, pooled | **64.9 %** (FP 622) | 67.7 % (FP 542) |
| F1 (C1) | 0.594 | 0.607 |
| FP / FN volume per exam, mean (mL) | 7.8 / 5.4 | 9.6 / 7.4 |
| TMTV absolute error, mean / median (mL) | 74.0 / 25.3 | 71.6 / 21.5 |

Dice by fold (best): 0.660, 0.762, 0.704. The raw arm has only fold 0 so far, so this says nothing new about whether liver normalization helps.

## Folds 0 + 1 together (59 exams, best checkpoint, exploratory)
Computed from both folds' `per_case.csv` and pooled counts. The fold-0 reports were copied to the laptop next to fold 1.

| Metric | best (primary) | final |
|---|---|---|
| Dice per exam, mean / median | **0.710** / 0.816 | 0.726 / 0.828 |
| Lesion recall C1, pooled | **56.6 %** (756/1336) | 57.1 % (763/1336) |
| — large ≥ 10 mL | 98.7 % (156/158) | 96.8 % |
| — medium 1–10 mL | 87.2 % (355/407) | 85.7 % |
| — small < 1 mL | 31.8 % (245/771) | 33.9 % |
| Lesion precision C1, pooled | **65.8 %** (TP 802, FP 416) | 65.8 % |
| F1 (C1) | 0.609 | 0.612 |
| FP volume per exam, mean / median (mL) | 7.7 / 0.6 | 11.4 / 0.7 |
| FN volume per exam, mean / median (mL) | 5.2 / 0.8 | 6.3 / 0.9 |
| TMTV absolute error, mean / median (mL) | 77.7 / 26.4 | 75.0 / 22.3 |
| TMTV signed error, mean / median (mL) | −40.0 / −6.2 | −20.0 / −7.7 |
| SUVmax absolute error, mean / median | 7.8 / 0.0 | 8.7 / 0.0 |
- Fold-to-fold difference is large (Dice 0.66 vs 0.76, precision 81 % vs 56 %). That is the expected spread from 30-exam folds. It is a reason to wait for all five folds before any claim.

## Small-lesion misses, folds 0+1 (exploratory)
See `evaluation/lt_small_lesion_misses/summary.md`. Recall for components ≥ 0.1 mL (pre-declared): **74.7 %** (best). 57 % of all misses are 1–8-voxel components. The 152 missed isolated 0.1–1 mL lesions are fainter than the found ones (median SUVmax 4.7 vs 7.0).
