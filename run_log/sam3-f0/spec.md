# sam3-f0 — SAM 3 zero-shot PET-preprocessing screen, fold 0 inner validation

- **Job:** MANU-sam3-f0 (id 4807), submitted 2026-12-22; time limit 12 h per job
- **Code:** not yet tagged. `methods/promptable_click/` is uncommitted; same files and SHA-256 as [medsam2-f0](../medsam2-f0/spec.md#code-identity-sha-256-cluster--laptop-checked-2026-12-22). Tag `run/sam3-f0` once the code is committed.
- **Status:** queued (Priority)

## Question
Which PET preprocessing should SAM 3 use in the click-prompted study ([promptable-fm-lymphoma](../../experiments/promptable-fm-lymphoma/README.md), run plan step 2)? This is a **selection run**, not a result. The winner is locked in the study README before any held-out or fine-tuning run. It is chosen per model, so it may differ from MedSAM2's ([medsam2-f0](../medsam2-f0/spec.md)).

## Method
SAM 3 through transformers 5.27.1 (`Sam3TrackerModel` + `Sam3TrackerProcessor`, 458 M parameters), weights `facebook/sam3` at revision `3c879f39826c281e95690f02c7821c4de09afae7` in `~/hf` (offline; `sam3.pt` not downloaded), **zero-shot, no fine-tuning**. A simulated user clicks each reference lesion and the model draws it slice by slice. Click modes: `one_click_propagate` and `click_every_slice` (oracle upper bound); `memory_propagate` is MedSAM2-only.

Command per candidate (inside `~/containers/python311.sif`, venv `~/envs/fm`):
```
python -m methods.promptable_click.run --model sam3 --fold 0 --data-root /data --eval-data-root /data_eval \
  --pet-window <cand> --splits /splits.json --eval-role validation --zero-shot --skip-finetune --output <dir>
```

## Data & splits
- `~/data/splits.json` (sha256 `cb1485d5…`, seed 20261006), checked against the seed rebuild by the runner.
- Fold 0 **inner validation only: 23 exams**. Training (92) and held-out (29) patients are not touched.
- Scoring always against the original SUV `~/data/autopet-v2-lymphoma`.

## Settings
Candidates `CANDS=suv:p99:liver`, in that order:

| cand | model input | PET window (R / B) |
|---|---|---|
| `suv` | original SUV | fixed 5 / 20 (baseline) |
| `p99` | original SUV | per exam 0.25·p99 / p99 (body only) |
| `liver` | `~/data/autopet-v2-lymphoma-livernorm` | fixed 2.5 / 10 |

Seed 20261006. Slurm: 1 A100, 8 CPUs, 48 GB, `--time=12:00:00` via `SBATCH_TIMELIMIT`, which continuations inherit. 12 h rather than 8 h because SAM 3 is about 10× larger than MedSAM2 and its run time is unknown. If the time runs out, the lane requeues itself 10 min before the limit and resumes (max 20 jobs, else `LANE_STOPPED`).

Submit command (from `~/manu` on the cluster):
```
SBATCH_TIMELIMIT=12:00:00 sbatch -J MANU-sam3-f0 --export=ALL,MODEL=sam3,FOLD=0,RUN=sam3-f0 \
  methods/promptable_click/slurm/fm_select.sbatch
```

## Outputs (cluster)
- Run dir `~/runs/promptable_click/promptable-fm-lymphoma/sam3-f0/`, one subdir per candidate `sam3-f0-val-<cand>/` with `comparison.csv`, `summary.json`, `per_case.csv`, `lesions.csv`, `run.json`, `COMPLETE`; `SELECTION.md` when all three are done.
- Logs `~/manu/logs/MANU-sam3-f0_<jobid>.{out,err}`; GPU use in `gpu_<jobid>.csv`.

## Pre-declared evaluation
- Rank by **mean per-lesion Dice (lesions ≥ 0.1 mL) at `one_click_propagate`**, tie-broken by mean exam Dice.
- Clicks come from the reference masks: delineation only (Dice, per-lesion Dice, TMTV error), not detection.
- If the top two are close, screen fold 1 inner validation too before locking (decided before results).
- Label as exploratory, zero-shot, fold-0 inner validation.

## Reproducing for the final comparison
Same command with another `FOLD`/`RUN` repeats the screen. Held-out runs use `methods/promptable_click/slurm/fm_lane.sbatch` with the locked preprocessing.
