# lt-norm-4705 — LesionTracer, 5 folds, liver-normalized SUV (preprocessing)

- **Job:** MANU-lymphoma-norm (id 4705), submitted 2026-12-20
- **Code:** git tag `run/lt-norm-4705` (commit 0b3629e)
- **Status:** in progress (2026-12-30): folds 0–2 done and scored ([results](results.md)); fold 3 waits in the queue as job 5009. The first job built the liver-normalized dataset.

## Question
The **with-preprocessing** arm of the with/without comparison: does liver-referenced SUV normalization improve lesion segmentation over raw SUV ([lt-raw-4704](../lt-raw-4704/spec.md)), with everything else identical?

## Method
Identical to [lt-raw-4704](../lt-raw-4704/spec.md): LesionTracer ResEncL, trainer `autoPET3_Trainer_MANU_e500es`, same plans/patch/batch, same lane script. The **only** difference is the model input (see Settings).

## Data & splits
- Model input `~/data/autopet-v2-lymphoma-livernorm`: per exam, **SUV ÷ median SUV in the eroded liver** (TotalSegmentator label 3, erosion 2 voxels, ≥ 5,000 voxels). CT and SEG copied unchanged. Built by this job's first step (`BUILD_LIVERNORM=1`, `methods/lesiontracer/livernorm.py`); carries `DERIVED_DATASET.json` + `liver_reference.csv`. Per-exam only → no fold leakage.
- Scoring data `~/data/autopet-v2-lymphoma` (original SUV), bound as `/data_eval`; the manifest step refuses a derived root, so SUVmax/TMTV stay in SUV units.
- Same `splits.json` (seed 20261006) and fold-0 counts (92/23/30) as the raw arm.

## Settings
- Same as the raw arm (500 epochs, early stopping 200/75/0.005, SGD/poly-lr, best+final checkpoints).
- Preprocessing arm: **liver-normalized SUV** (`DATA = ~/data/autopet-v2-lymphoma-livernorm`, `EVAL_DATA = original`).
- First-job extra step: build the derived dataset (CPU, inside the lane under flock).

## Outputs (cluster)
- Run dir `~/runs/lesiontracer/lt-e500es-livernorm-v1`; `heldout_fK/FOLD_COMPLETE.json` per fold.
- Logs `~/manu/logs/MANU-lymphoma-norm_<jobid>.{out,err}`.
- On first run, review the 145 liver medians and any flagged exams (outside 1.0–3.5) in `liver_reference.csv`.

## Pre-declared evaluation
- Same as the raw arm; the two are compared paired on the same held-out exams.
- Decision rule (set before results): liver normalization counts as better only if **Dice improves by ≥ 0.02 with no drop in recall of lesions ≥ 0.1 mL**.
