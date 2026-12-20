# LesionTracer training on the FINKI HPC: two runs (December 2026)

Status as of **2026-12-20, 21:50 CET**.

## In short

The same model is trained twice on all 5 patient folds of the autoPET lymphoma cohort (145 exams, 144 patients). Only the PET input changes:

| | **Run A: without preprocessing** | **Run B: with preprocessing** |
|---|---|---|
| Slurm job name | `MANU-lymphoma-raw` | `MANU-lymphoma-norm` |
| First job id | 4704 | 4705 |
| PET input | raw SUV | SUV ÷ median SUV in the patient's liver |
| CT input | CTres (unchanged) | CTres (unchanged) |
| Run directory | `~/runs/lesiontracer/lt-e500es-raw-v1` | `~/runs/lesiontracer/lt-e500es-livernorm-v1` |
| Input data | `~/data/autopet-v2-lymphoma` | `~/data/autopet-v2-lymphoma-livernorm` (built by the job's first step) |

`~` on the cluster is `/home/hpc/users/eva.knezhevikj`.

**Question being answered:** does liver-referenced SUV normalization improve lesion segmentation over raw SUV, with everything else held fixed?

## Model

- **LesionTracer**, the autoPET III winner. It is a fork of nnU-Net v2.5.1 (commit `257afc3`), set up on the cluster at `~/envs/autopet-3-submission`.
- **Architecture:** ResEncL, a 3D residual-encoder U-Net (a CNN), with an organ head of 11 classes (10 organs plus background).
  - 6 stages with features [32, 64, 128, 256, 320, 320] and residual blocks per stage [1, 3, 4, 6, 6, 6].
  - 3×3×3 convolutions, InstanceNorm and LeakyReLU, with deep supervision.
  - 102.4 M parameters.
- **Plans:** `nnUNetResEncUNetLPlansMultiTalent`, configuration `3d_fullres`.
- **Patch and batch:** 192³ patches, batch size 2.
- **Spacing:** 3.0 × 2.036 × 2.036 mm.
- **Inputs:** 2 channels (CT and PET), both with nnU-Net "CTNormalization".
- **Initialization:** trained from scratch, with no pretrained weights.
- **Organ labels:** TotalSegmentator masks shipped with LesionTracer, merged in as an auxiliary target.
- **Trainer:** `autoPET3_Trainer_MANU_e500es`, in `methods/lesiontracer/trainer.py`.

## Training settings

| Setting | Value |
|---|---|
| Optimizer | SGD, Nesterov momentum 0.99, weight decay 3e-5 |
| Learning rate | 1e-2, polynomial decay |
| Iterations per epoch | 250 training, 50 validation |
| Foreground oversampling | 33 % |
| Max epochs | **500** |
| Early stopping | monitors nnU-Net's EMA pseudo-Dice on inner-validation patches; never before epoch **200**; stops after **75** epochs with no gain of at least **0.005**. Decision recorded in `early_stopping.json` |
| Checkpoints | `checkpoint_latest` every 10 epochs, `checkpoint_best` (best EMA pseudo-Dice), `checkpoint_final` |
| torch.compile | off |
| Mixed precision | on (nnU-Net default) |

## Data and splits

- **Split manifest:** `~/data/splits.json`, seed 20261006, SHA-256 `cb1485d5…`. It is the same audited manifest used for the MANU U-Net baseline, and every visit of a patient stays in one outer fold.
- **Fold 0 as an example:** 92 training exams, 23 inner-validation exams and 30 held-out exams.
  - Inner validation drives early stopping and checkpoint selection.
  - Held-out exams are used for final evaluation only.
- **Original data:** `~/data/autopet-v2-lymphoma` (CTres, SUV and SEG for each exam), checked by SHA-256 against the local copy.

## The preprocessing in Run B (liver normalization)

- **Per exam:** PET input = SUV ÷ median SUV inside the liver.
  - Liver: TotalSegmentator organ label 3, eroded by 2 voxels, at least 5,000 voxels required.
  - CT and the reference mask are copied unchanged.
- **No fold leakage:** each exam is normalized only with its own values.
- **Outliers:** liver medians outside 1.0–3.5 are flagged in `liver_reference.csv` for review. They are not dropped.
- **Scoring always uses the original SUV and masks.** The job binds the original data for evaluation, and the manifest step refuses the derived folder. SUVmax and TMTV therefore stay in SUV units.
- **Code:** `methods/lesiontracer/livernorm.py`, with the rationale in `answers/47`.

## How the jobs run (a "lane")

- **Limits:** the cluster allows **5 submitted jobs per user** and **24 h per job**. Each run is therefore one self-resubmitting job that trains folds 0 → 4 one after another on 1 GPU.
- **Per fold:** prepare, then fingerprint, plans, preprocess with the organ merge, and splits. Then train (or resume), run inner validation, and predict the held-out exams with `checkpoint_best` (primary) and `checkpoint_final`. Then write the evaluation manifest, and finally `FOLD_COMPLETE.json`.
- **At the 24 h limit:** 10 minutes before the end, the job queues its own continuation with the same name. The continuation resumes from the last checkpoint.
- **Safety stops:** the lane stops and writes `LANE_STOPPED` in the run directory if:
  - a job fails;
  - a fold needs more than 4 jobs;
  - the lane goes past 20 jobs in total;
  - resubmission fails.
- **Resources per job:** `openlab-queue`, node `gpgpu01`, 1 GPU, 16 CPUs, 96 GB RAM, 24 h.
- **Code:** `methods/lesiontracer/slurm/fold.sbatch` and `slurm/livernorm.sbatch`.

Submit commands (from `~/manu`):

```bash
sbatch -J MANU-lymphoma-raw --export=ALL,RUN=lt-e500es-raw-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,CKPTS=checkpoint_best.pth:checkpoint_final.pth methods/lesiontracer/slurm/fold.sbatch
sbatch -J MANU-lymphoma-norm --export=ALL,RUN=lt-e500es-livernorm-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,CKPTS=checkpoint_best.pth:checkpoint_final.pth,DATA=$HOME/data/autopet-v2-lymphoma-livernorm,BUILD_LIVERNORM=1 methods/lesiontracer/slurm/fold.sbatch
```

**Do not resubmit these.** They continue on their own.

## Current status (2026-12-20, 21:50)

- **Run A (4704)** started at 20:34 and trained epochs 0–9 of fold 0.
  - Each epoch took about **158 s**.
  - Inner-validation pseudo-Dice rose from 0.31 to 0.73–0.78; the EMA pseudo-Dice was 0.51.
  - At 21:13 the admins took gpgpu01 out of service for *"Security maintenance – MUNGE key rotation"*. Slurm put the job back in the queue **on hold** (`job requeued in held state`).
  - The epoch-9 checkpoint is saved, so the job resumes from epoch 10.
  - **It needs releasing** once the node is back: `scontrol release 4704`, or ask the admins.
- **Run B (4705)** is still waiting in the queue and hasn't started yet.
- **No held-out results yet.** Pseudo-Dice is measured on inner-validation patches and is not a held-out metric.

## Time estimate

- **Speed:** about 158 s per epoch.
- **Per fold:** about 9 h if early stopping ends it at epoch 200, up to about 22 h at 500 epochs.
- **All 5 folds, both runs in parallel:** about **2–5 days of GPU time**, plus queue waits between the 24 h jobs.

## How to check progress

```bash
squeue -u eva.knezhevikj                                   # job state (continuations keep the name, new id)
tail ~/manu/logs/MANU-lymphoma-raw_<jobid>.out             # logs: ~/manu/logs/<name>_<jobid>.{out,err}
tail ~/runs/lesiontracer/lt-e500es-raw-v1/results/*/*/fold_0/training_log_*.txt
ls ~/runs/lesiontracer/*/heldout_f*/FOLD_COMPLETE.json     # finished folds
ls ~/runs/lesiontracer/*/LANE_STOPPED                      # lane halted: read it, fix, delete, resubmit
```

## After training: how the two runs will be compared

- **Fold 0 (30 held-out exams):** an early, exploratory look.
- **Main comparison:** paired across all 5 folds, using `checkpoint_best`. It reports Dice together with lesion detection.
- **Decision rule, fixed in advance:** "with preprocessing" counts as better only if **Dice improves by at least 0.02** and **recall of lesions ≥ 0.1 mL does not drop**.

More details: `methods/lesiontracer/README.md` and change logs `answers/46`–`answers/50`.
