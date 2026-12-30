# medsam2-f0 — MedSAM2 zero-shot PET-preprocessing screen, fold 0 inner validation

- **Job:** MANU-medsam2-f0 (id 4806), submitted 2026-12-22; time limit 8 h per job
- **Code:** commit `c347fac` (`core.py` there differs from the copy that ran only in line endings). The cluster copy matches the laptop by SHA-256 (see Code identity). Tag `run/medsam2-f0` not created yet.
- **Status:** done, COMPLETED 2026-12-28 ([results](results.md))

## Question
Which PET preprocessing should MedSAM2 use in the click-prompted study ([promptable-fm-lymphoma](../../experiments/promptable-fm-lymphoma/README.md), run plan step 2)? This is a **selection run**, not a result: the winner is locked in the study README before any held-out or fine-tuning run. The final comparable 5-fold numbers come later (steps 3–4) and need their own run logs.

## Method
MedSAM2 (bowang-lab code at commit `332f30d`, weights `wanglab/MedSAM2` `MedSAM2_latest.pt`, snapshot `e4a6f35`, config `sam2.1_hiera_t512`), **zero-shot, no fine-tuning**. A simulated user clicks each reference lesion; the model draws it slice by slice. Click modes: `one_click_propagate`, `click_every_slice` (oracle upper bound), `memory_propagate` (MedSAM2 3D tracking; ignores the PET window).

Command per candidate (inside `~/containers/python311.sif`, venv `~/envs/fm`, weights offline from `~/hf`):
```
python -m methods.promptable_click.run --model medsam2 --fold 0 --data-root /data --eval-data-root /data_eval \
  --pet-window <cand> --splits /splits.json --eval-role validation --zero-shot --skip-finetune --output <dir>
```

## Data & splits
- `~/data/splits.json` (sha256 `cb1485d5…`, seed 20261006), checked against the seed rebuild by the runner.
- Fold 0 **inner validation only: 23 exams**. Training (92) and held-out (29) patients are not touched.
- Scoring always against the original SUV `~/data/autopet-v2-lymphoma` (`EVAL_DATA`).

## Settings
Candidates `CANDS=suv:p99:liver`, run in that order:

| cand | model input | PET window (R / B) |
|---|---|---|
| `suv` | original SUV | fixed 5 / 20 (baseline) |
| `p99` | original SUV | per exam 0.25·p99 / p99 (body only) |
| `liver` | `~/data/autopet-v2-lymphoma-livernorm` (built by job 4705) | fixed 2.5 / 10 |

Seed 20261006. Slurm: 1 A100, 8 CPUs, 48 GB, `--time=08:00:00` via `SBATCH_TIMELIMIT` (inherited by continuations). If the time runs out, the lane requeues itself 10 min before the limit and resumes (max 20 jobs, else `LANE_STOPPED`).

Submit command (from `~/manu` on the cluster):
```
SBATCH_TIMELIMIT=08:00:00 sbatch -J MANU-medsam2-f0 --export=ALL,MODEL=medsam2,FOLD=0,RUN=medsam2-f0 \
  methods/promptable_click/slurm/fm_select.sbatch
```

## Code identity (SHA-256, cluster = laptop, checked 2026-12-22)
| File | SHA-256 |
|---|---|
| methods/promptable_click/core.py | `b7166e96…` |
| methods/promptable_click/backends.py | `8b26f2f7…` |
| methods/promptable_click/run.py | `95380462…` |
| methods/promptable_click/__init__.py | `63a11c74…` |
| methods/promptable_click/slurm/fm_select.sbatch | `9ce9868a…` |
| scripts/segmentation_metrics.py | `3e6bb654…` |

## Outputs (cluster)
- Run dir `~/runs/promptable_click/promptable-fm-lymphoma/medsam2-f0/`, one subdir per candidate `medsam2-f0-val-<cand>/` with `comparison.csv`, `summary.json`, `per_case.csv`, `lesions.csv`, `run.json`, `COMPLETE`.
- `SELECTION.md` in the run dir when all three are done.
- Logs `~/manu/logs/MANU-medsam2-f0_<jobid>.{out,err}`; GPU use in `gpu_<jobid>.csv`.

## Pre-declared evaluation
- Rank by **mean per-lesion Dice (lesions ≥ 0.1 mL) at `one_click_propagate`**, tie-broken by mean exam Dice (study README, selection protocol).
- Clicks come from the reference masks: report delineation only (Dice, per-lesion Dice, TMTV error), not detection or false positives.
- With 23 exams, a close result is not a real difference. If the top two are close, screen fold 1 inner validation as well before locking (decision noted here, made before results).
- Label everything as exploratory, zero-shot, fold-0 inner validation.

## Reproducing for the final comparison
Same command with another `FOLD` and `RUN` (e.g. `FOLD=1,RUN=medsam2-f1`) repeats the screen. The held-out runs use `methods/promptable_click/slurm/fm_lane.sbatch` with the locked preprocessing.
