# LesionTracer on the MANU folds

The autoPET III winning solution (LesionTracer, MIC-DKFZ) **trained from scratch** on the MANU lymphoma cohort (145 examinations, 144 patients) with the MANU patient-level five-fold split. Decision record: `answers/45-experiment-plan-hpc.md`, Prompt 7 and Prompt 8.

## What is reused unchanged

The nnU-Net v2.5.1 fork at commit `257afc3` (vendored in `autopet-3-submission/`, cloned at the same commit in the container), its `autoPET3_Trainer` and its plans `nnUNetResEncUNetLPlansMultiTalent`:

- ResEncL residual-encoder U-Net with organ head, full-resolution first stage, 192³ patch, batch 2;
- native autoPET grid 3.0 × 2.0364 × 2.0364 mm, so MANU examinations are not resampled; masks are exported on the native PET grid;
- CTNormalization on both channels (0 = CTres, 1 = SUV);
- Dice (smooth 0) + CE with deep supervision, plus the organ loss on the shipped TotalSegmentator labels (all 145 examinations are covered);
- nnU-Net augmentation plus CT/PET misalignment augmentation;
- inference with step 0.5, Gaussian weighting and mirroring TTA, without post-processing.

## What differs, and why

| Setting | Vendored | Here | Reason |
|---|---|---|---|
| Initialization | MultiTalent pretrained | random | The pretraining corpus is not disclosed and could include autoPET. |
| Epochs | 1,500 (final model) | 1,000 | LesionTracer development schedule and the nnU-Net default. |
| Initial LR | 1e-3 (fine-tuning) | 1e-2 | nnU-Net's from-scratch default. |
| `save_every` | 50 | 10 | Resuming within 24 h allocations; no scientific effect. |
| Intensity statistics | DKFZ autoPET III fingerprint | fingerprint of the outer fold's training and inner-validation cases | Held-out lesion intensities must not set normalization constants. |

The changes live in `trainer.py` (subclass `autoPET3_Trainer_MANU`). Nothing in the vendored repository is edited. `run.py` registers the subclass with nnU-Net's class lookup at runtime.

### Variant: 500 epochs with early stopping (`autoPET3_Trainer_MANU_e500es`)

Added 2026-12-20 at the user's request. It is a separate trainer, so runs of the 1,000-epoch recipe above stay reproducible. Everything else is identical.

| Setting | Value |
|---|---|
| Maximum epochs | 500 (250 training + 50 validation iterations each); poly LR from 1e-2 to 0 at epoch 500 |
| Monitored | nnU-Net's EMA pseudo-Dice (0.9 · previous + 0.1 · current) on inner-validation patches |
| Rule (`early_stopping.py`) | never before 200 epochs; stop when the EMA has not beaten its best by ≥ 0.005 for 75 epochs |
| Resume | the decision is recomputed from the logged history, which travels in `checkpoint_latest`, so chained allocations stop at the same epoch as an uninterrupted run |
| Record | `fold_0/early_stopping.json`: rule, epochs finished, last meaningful improvement, best EMA, LR at stop |
| Held-out checkpoints | `CKPTS=checkpoint_best.pth:checkpoint_final.pth`: **best EMA is primary** (`evaluation_inputs.json`), final is also reported (`evaluation_inputs_checkpoint_final.json`) |

A run that stops early ends with a non-zero LR, because the poly schedule assumes 500 epochs. The record states that LR. `autoPET3_Trainer_MANU_e500es_smoke` checks the stopping path only (it stops after epoch 1 of 5).

### With/without preprocessing: liver-referenced SUV (`livernorm.py`)

The "with" arm feeds the model SUV divided by the median SUV in that examination's eroded liver (shipped TotalSegmentator label 3, eroded 2 voxels, ≥ 5,000 voxels required). CTres and SEG are copied unchanged. The derived dataset is built once (`slurm/livernorm.sbatch`, CPU) into a new directory carrying `DERIVED_DATASET.json` and `liver_reference.csv`. Training points `DATA` at it. Scoring always reads the original data (`EVAL_DATA`), and `run.py manifest` refuses a derived root, so SUVmax and TMTV stay in SUV units. Rationale and alternatives: `answers/47`.

## Fold protocol

For outer fold *k*, a separate nnU-Net dataset `Dataset50k_MANULymphomaFk` contains **only** the fold's training cases (92) and inner-validation cases (23). The organ twin `Dataset51k` has the same cases. Held-out examinations (29 or 28) are linked to `heldout_fk/images`, outside any nnU-Net dataset.

nnU-Net fold 0 of that dataset is the MANU inner split, written to `splits_final.json`. Training therefore uses the same 92 cases as the MANU research baseline. At the end of training, nnU-Net predicts the 23 inner-validation cases (`fold_0/validation`), which can be used for later tuning. Held-out cases are predicted with `checkpoint_final` and nothing is selected on them.

The final LesionTracer checkpoint (Zenodo 14007247) was trained on all 145 examinations. It must never be scored inside this cross-validation.

## Commands

```bash
# CPU tests
python -m pytest tests/test_lesiontracer.py -q
# Local pipeline smoke (WSL, ~/venvs/autopet3; 4 examinations, 64^3 patch, a few iterations)
WORK=$HOME/manu-runs/lesiontracer-smoke-N SPLITS=$HOME/manu-runs/full-training/splits.json \
  bash methods/lesiontracer/smoke_local.sh
# HPC (needs approval): one self-resubmitting lane per run, folds trained one after another
sbatch -J lt-raw --export=ALL,RUN=lt-e500es-raw-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,CKPTS=checkpoint_best.pth:checkpoint_final.pth methods/lesiontracer/slurm/fold.sbatch
sbatch -J lt-livernorm --export=ALL,RUN=lt-e500es-livernorm-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,CKPTS=checkpoint_best.pth:checkpoint_final.pth,DATA=$HOME/data/autopet-v2-lymphoma-livernorm,BUILD_LIVERNORM=1 methods/lesiontracer/slurm/fold.sbatch
# Evaluation of the held-out predictions with the shared evaluator
python scripts/evaluate_segmentation.py --manifest heldout_f0/evaluation_inputs.json --output <new dir>
```

Stages and their order are listed in `run.py --help` and in `slurm/fold.sbatch`. The container is `hpc/lesiontracer.def`.

## Lanes on the cluster

The openlab QOS allows **5 submitted jobs per user** (waiting + running; every array task counts) and 24 h per job. `slurm/fold.sbatch` therefore runs a *lane*: one run over `FOLDS`, one fold after another on one GPU, holding one queue slot.
- A job starts at the first fold without `heldout_fK/FOLD_COMPLETE.json`. That marker is written only after training, inner validation and every held-out checkpoint. When a fold completes, the job **goes straight on to the next fold in the same allocation**.
- Training checkpoints every 10 epochs and every stage is idempotent, so whatever is running at the limit resumes in the next job.
- The lane resubmits itself only at the 24 h limit: on `USR1` 10 minutes before it, with `afterany`. After that warning, no new fold is started in the job.
- A job that ended during nnU-Net's inner validation is followed by `train --validation-only`.
- **Stops**, writing `LANE_STOPPED` (delete it to restart after fixing the cause): a failed job, more than `MAX_ALLOCS_PER_FOLD` (4) allocations for one fold, more than `MAX_LANE_JOBS` (20) jobs, or three failed resubmissions.
- `torch.compile` is off by default (`COMPILE=f`): it is untested on this cluster and affects speed only.

## Resources

ResEncL at 192³ needs about 23 GB of GPU memory (nnU-Net ResEnc preset table). If the cluster GPU is smaller, switch to the ResEncM plans as a documented, separately named run. Do not shrink the patch silently. On the RTX 5060 (8 GB), only the 64³ smoke configuration runs.
