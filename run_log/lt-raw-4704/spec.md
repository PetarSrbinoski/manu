# lt-raw-4704 — LesionTracer, 5 folds, raw SUV (no preprocessing)

- **Job:** MANU-lymphoma-raw (id 4704), submitted 2026-12-20
- **Code:** git tag `run/lt-raw-4704` (commit 0b3629e)
- **Status:** running — fold 0 reached epoch 10, then requeued/held by the 2026-12-20 MUNGE-key maintenance; released 2026-12-21, waiting for a GPU. Resumes from the epoch-10 checkpoint.

## Question
The **without-preprocessing** arm of the with/without comparison: does feeding the model raw SUV do better or worse than liver-normalized SUV ([lt-norm-4705](../lt-norm-4705/spec.md)), with everything else held fixed? This run is also, on its own, the automatic LesionTracer baseline on the MANU lymphoma folds.

## Method
LesionTracer (autoPET III winner; fork of nnU-Net v2.5.1 at commit 257afc3). Architecture **ResEncL**, a 3D residual-encoder U-Net (CNN) with an 11-class organ head: 6 stages, features [32,64,128,256,320,320], blocks [1,3,4,6,6,6], 3×3×3 convs, InstanceNorm, LeakyReLU, deep supervision, 102.4 M parameters. Plans `nnUNetResEncUNetLPlansMultiTalent`, config `3d_fullres`, patch 192³, batch 2, trained from scratch. Trainer `autoPET3_Trainer_MANU_e500es` (`methods/lesiontracer/trainer.py`). Lane script `methods/lesiontracer/slurm/fold.sbatch`.

## Data & splits
- `~/data/autopet-v2-lymphoma` (original SUV; 145 exams, 144 patients; CTres/SUV/SEG).
- `~/data/splits.json`, seed 20261006 (identity a506bc34…), the audited manifest; patients kept whole per outer fold.
- Fold 0 = 92 training / 23 inner-validation / 30 held-out exams.

## Settings
- Max 500 epochs; early stopping on EMA pseudo-Dice, min 200 epochs, patience 75, min-delta 0.005.
- Optimizer SGD (Nesterov 0.99), wd 3e-5, lr 1e-2 poly decay; 250 train + 50 val iters/epoch; 33% foreground oversampling.
- Held-out predicted from `checkpoint_best` (primary) and `checkpoint_final`.
- Preprocessing arm: **raw SUV** (`DATA = ~/data/autopet-v2-lymphoma`, no liver normalization).
- Measured speed: ~158 s/epoch → ~9 h/fold (early stop) to ~22 h/fold (full 500).

## Outputs (cluster)
- Run dir `~/runs/lesiontracer/lt-e500es-raw-v1`; per fold `heldout_fK/FOLD_COMPLETE.json` when done.
- Logs `~/manu/logs/MANU-lymphoma-raw_<jobid>.{out,err}`.
- `LANE_STOPPED` in the run dir = the lane halted (read it, fix, delete, resubmit).

## Pre-declared evaluation
- Scoring on the **original SUV**, native PET grid, 18-connectivity.
- Fold 0 (30 held-out): exploratory look only.
- Final: paired across all 5 folds, `checkpoint_best`, reporting Dice with lesion detection.
- Decision rule for the comparison (set before results): liver normalization counts as better only if **Dice improves by ≥ 0.02 with no drop in recall of lesions ≥ 0.1 mL**.
