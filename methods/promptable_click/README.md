# Click-prompted foundation models (SAM 3, MedSAM2)

This method delineates lymphoma lesions with promptable foundation models. A simulated user clicks each reference lesion and the model draws it slice by slice. The image encoder is frozen. Only the prompt encoder and mask decoder are fine-tuned, on training patients of one outer fold, and the checkpoint is selected on that fold's inner-validation patients. Masks are exported on the native PET grid.

It is a script port of the supervisors' Colab notebooks (`sam3_click_finetune.ipynb` and `medsam2_click_finetune.ipynb`, not in this repository). The scientific rules are unchanged; Colab-only parts (Drive, downloads, display) are removed, and the project's own [segmentation_metrics.py](../../scripts/segmentation_metrics.py) is imported instead of copied.

**Caveat for every comparison:** clicks come from the reference masks. Recall and false-positive numbers are therefore not comparable with automatic models such as [MANU U-Net](../manu_unet/README.md). Compare delineation only (Dice, per-lesion Dice, TMTV error) against the clicks needed.

## Files

| File | Owns |
|---|---|
| [core.py](core.py) | Settings, fold rebuild and checks, RGB slice encoding, simulated clicks, propagation, slice cache, fine-tuning loop, 3D evaluation, comparison table, run record |
| [backends.py](backends.py) | `Sam3Backend` (transformers `Sam3TrackerModel`, `facebook/sam3`) and `MedSam2Backend` (bowang-lab/MedSAM2 at commit `332f30d`, `MedSAM2_latest.pt`, 3D memory tracking) |
| [run.py](run.py) | Command line: one model, one fold, one run directory |
| [slurm/run.sbatch](slurm/run.sbatch) | SLURM + Singularity wrapper for the FINKI cluster |
| [../../hpc/manu_fm.def](../../hpc/manu_fm.def), [../../hpc/probe_gpu.sbatch](../../hpc/probe_gpu.sbatch) | Container definition and first probe job |

Regression tests: [tests/test_promptable_click.py](../../tests/test_promptable_click.py). They run on CPU with a fake backend and synthetic volumes. They check that the folds equal the U-Net split, the click counts, the propagation stop rule, native-grid export, evaluation resume and training resume. They do not measure model quality.

## Protocol (defaults = notebooks)

| Setting | SAM 3 | MedSAM2 |
|---|---|---|
| Input | RGB slice: R = SUV 0–5, G = CT −154…325 HU, B = SUV 0–20 | same |
| Trained parts | `prompt_encoder`, `mask_decoder` | `sam_prompt_encoder`, `sam_mask_decoder` (memory modules frozen) |
| Steps | 8000 (also run 4000 for the equal-budget comparison) | 4000 |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, cosine schedule; loss BCE + soft Dice | same |
| Sampler | uniform over lesions; up to 8 lesions per slice; 50% random click inside lesion, else centre click | same |
| Selection | best 2D click Dice on 200 fixed inner-validation samples, checked every 250 steps | same |
| Click modes | `one_click_propagate`, `click_every_slice` | also `memory_propagate` |
| Seed | 20261006 | 20261006 |

Click modes:
- `one_click_propagate`: one human click per lesion, at the centre of its largest slice. Neighbouring slices are re-clicked automatically at the hottest PET voxel under the previous mask. Propagation stops below 30% of the start SUVmax, on a negative object score or on an empty mask. Each step may grow by at most 5 px.
- `click_every_slice`: one click on every slice of the lesion (oracle upper bound).
- `memory_propagate` (MedSAM2 only): one click, then MedSAM2's own video memory tracks up and down. The largest 3D component is kept.

## Run

Check inputs and print the plan, without loading a model:

```bash
python -m methods.promptable_click.run --model medsam2 --fold 0 --data-root data/autopet-v2-lymphoma \
  --output runs/promptable_click/promptable-fm-lymphoma/medsam2-f0-quick --quick --dry-run
```

Pass `--splits runs/patch-comparison/splits.json` when you have the U-Net project's audited manifest. The run refuses a manifest that differs from the seed-20261006 rebuild. Without it, folds are rebuilt from the patient IDs, which gives the same assignment.

Outputs in `--output`:
- `run.json`: settings, split source, roles, source hashes, git revision and library versions.
- `model.json`, `sanity_check.json`, `run.log`.
- `trainable_best.pt`, `train_last.pt` (resume state) and `train_history.json`.
- `<zero_shot|finetuned>/<mode>/` with `per_case.csv`, `lesions.csv`, `summary.json`, `predictions/<patient>/<exam>/SEG_pred.nii.gz`, and `inputs.json` for `scripts/evaluate_segmentation.py --manifest`.
- `comparison.csv`, and `COMPLETE` when the run has finished.

Rerun the same command to resume. A run directory refuses different settings or a different split. It also refuses changed source files unless you pass `--accept-source-change`.

## On the FINKI cluster (SLURM + Singularity)

Approval rules in [AGENTS.md](../../AGENTS.md) apply: get the team's OK before transferring data or launching GPU jobs.

1. **Probe:** run `sbatch hpc/probe_gpu.sbatch` and read `probe_<job>.out`. It reports the GPU model, driver, time limits and disk quota. The container below needs a driver that supports CUDA 12.4.
2. **Container:** run `singularity build --fakeroot manu_fm.sif hpc/manu_fm.def`. Then run `singularity test manu_fm.sif`.
   - *Without building an image:* `singularity pull base.sif docker://pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`. Then install the pip packages from the `.def` file into a `--system-site-packages` venv in `$HOME`, and clone MedSAM2 at the pinned commit. Set `MEDSAM2_REPO` to that clone.
3. **Copy code and data:** use `rsync -a --exclude data --exclude runs --exclude .venv ./ <user>@<cluster>:manu/` for the code. Copy `data/autopet-v2-lymphoma` (about 16 GB) to `~/data/`. Copy `splits.json` and the U-Net `patch128/fold_*/predictions` too if you have them.
4. **Hugging Face:** SAM 3 is gated. Accept the licence on its model page, then put a read token in `~/.hf_token` (`chmod 600`). The MedSAM2 weights are public: CC BY-SA 4.0, research and education only.
5. **Jobs:** always use `--nv`; the wrapper does. Run the quick test first:

```bash
mkdir -p logs
sbatch --export=ALL,MODEL=medsam2,FOLD=0,RUN_ID=medsam2-f0-quick,EXTRA="--quick" methods/promptable_click/slurm/run.sbatch
sbatch --export=ALL,MODEL=sam3,FOLD=0,RUN_ID=sam3-f0-quick,EXTRA="--quick" methods/promptable_click/slurm/run.sbatch
```

In a container run, `inputs.json` records container paths (`/data`, `/runs`). Re-root them before scoring elsewhere.

## With and without preprocessing (liver-normalized SUV)

The "with preprocessing" arm feeds the model the **liver-normalized** SUV (SUV ÷ the exam's median liver SUV, the same dataset `methods/lesiontracer/livernorm.py` builds and the norm training lane produces at `~/data/autopet-v2-lymphoma-livernorm`). Only the model input changes; **scoring always uses the original SUV**.

- `--data-root` is the model input (raw or liver-normalized). `--eval-data-root` is the original data used for SUVmax/TMTV and for `inputs.json`; it defaults to `--data-root`.
- `run.py` **refuses a derived dataset as the scoring root** (it carries `DERIVED_DATASET.json`), so a liver-normalized `--data-root` must be paired with `--eval-data-root` on the original data.
- `--pet-window` sets the RGB PET windows: `suv` = 0–5 / 0–20 (raw), `liver` = 0–2.5 / 0–10 (the raw windows ÷ ~2, the cohort median liver SUV, so an exam at the median liver looks like the raw image). The window is part of the run identity, so the two arms cannot share an `--output`. `p99` = 0.25·p99 / p99, where p99 is the 99th percentile of SUV inside that exam's body (CT > −300 HU and SUV > 0.1; air is left out). Confirm the divisor from `liver_reference.csv` before the real runs. (Note: `memory_propagate` builds RGB inside the backend and does not yet honour `--pet-window`; it is scale-invariant for propagation but its encoding is not re-windowed.)

### Lane: both arms in one queue slot

`slurm/fm_lane.sbatch` runs the raw then the liver arm for one model and fold in a single self-resubmitting job (one queue slot; the openlab QOS allows 5 submitted jobs per user). It carries the corrected cluster header (`gpgpu01`, `gpu:standard:1`, account/partition/mem/time, `--signal=B:USR1@600`) and the `python311.sif` + `~/envs/fm` runtime, like the LesionTracer lanes. Each arm resumes from its own `--output`; the lane resubmits itself ~10 min before the 24 h limit and stops (writing `LANE_STOPPED`) on any arm failure.

```bash
cd ~/manu && mkdir -p logs
# pipeline check (both arms, 3 cases, 200 steps):
sbatch -J MANU-fm-medsam2 --export=ALL,MODEL=medsam2,FOLD=0,RUN=fm-medsam2-f0-quick,EXTRA="--quick --zero-shot" methods/promptable_click/slurm/fm_lane.sbatch
# zero-shot only (cheap):
sbatch -J MANU-fm-medsam2 --export=ALL,MODEL=medsam2,FOLD=0,RUN=fm-medsam2-f0-zs,EXTRA="--zero-shot --skip-finetune" methods/promptable_click/slurm/fm_lane.sbatch
# zero-shot + fine-tune:
sbatch -J MANU-fm-medsam2 --export=ALL,MODEL=medsam2,FOLD=0,RUN=fm-medsam2-f0-v1,EXTRA="--zero-shot" methods/promptable_click/slurm/fm_lane.sbatch
```

Set up MedSAM2 once on the login node with `bash methods/promptable_click/slurm/setup_medsam2.sh`. It needs the finished `~/envs/fm` environment. The lanes read weights offline from `~/hf`, so SAM 3 weights must also be downloaded there before a SAM 3 lane.

The liver arm needs `~/data/autopet-v2-lymphoma-livernorm` to exist (the norm LesionTracer lane builds it). `slurm/run.sbatch` remains the single-arm wrapper; prefer the lane for the paired comparison.
