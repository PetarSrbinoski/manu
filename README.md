# MANU lymphoma PET/CT segmentation

Train and evaluate research models that segment lymphoma lesions in PET/CT scans. The baseline adapts [Microsoft’s MIT-licensed implementation](https://github.com/microsoft/lymphoma-segmentation-dnn/tree/81129243db3c868370a7664c9adc2ad52609484f).

Start with [AGENTS.md](AGENTS.md) for project goals and working rules. The [method index](methods/README.md) lists implementations. The [experiment index](experiments/README.md) lists studies and their evidence. The commands here are for [MANU U-Net](methods/manu_unet/README.md).

The earlier 10-epoch Microsoft baseline (unmodified upstream code) and the pretrained autoPET III comparison, with their scripts and evaluation, are documented separately in [BASELINE_AND_AUTOPET3.md](BASELINE_AND_AUTOPET3.md).

## Data

The local [autoPET v2 cohort](https://doi.org/10.57754/FDAT.8f14a-pf846) contains **145 lesion-positive examinations from 144 patients**, under `data/autopet-v2-lymphoma/`. Each examination has:

- `CTres.nii.gz`: CT anatomy aligned to PET.
- `SUV.nii.gz`: quantitative PET uptake.
- `SEG.nii.gz`: reference lesion mask used for supervision, not as an input channel.

Original images stay unchanged. Both visits of the repeated patient stay in the same fold.

## Setup

Use Python 3.12. Run the module commands below from the project root. Existing file commands such as `python scripts/train.py` still work. Relative data, output, split and cache paths for the trainer resolve from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

For an existing environment, just activate it with `source .venv/bin/activate`.

## Run

Read the [research and data rules](AGENTS.md#research-and-data-rules) before starting training or GPU work.

```bash
# Audit the data and save patient splits; no training.
python -m methods.manu_unet.train --prepare

# Small execution check in a separate output directory.
python -m methods.manu_unet.train --smoke --output runs/manu_unet/smoke/example

# Train one fold, or all five sequentially.
python -m methods.manu_unet.train --fold 0
python -m methods.manu_unet.train --fold all

# Continue the existing experiment from its last saved epoch.
python -m methods.manu_unet.train --fold all --resume
```

Running without arguments prints help. The smoke run uses two training examinations and one separate validation examination; it does not produce held-out results.

## Patch comparison

Use the existing trainer through the comparison launcher. It runs **all five folds
at 96³, then all five at 128³**, sequentially on the selected GPU. Each size starts
from scratch, with its own checkpoints and predictions. Both share the same
patient and inner-validation splits. The launcher uses a smaller inference batch than the trainer default to limit memory with the larger patches.

```bash
# From the project root; no environment activation needed.
# Preview the commands without auditing data or launching training.
.venv/bin/python -m methods.manu_unet.train_patch_comparison

# Optional capacity check on your hardware, not a quality evaluation.
.venv/bin/python -m methods.manu_unet.train_patch_comparison --smoke

# Train BOTH sizes, five folds each (10 fold runs in total).
.venv/bin/python -m methods.manu_unet.train_patch_comparison --run

# Continue after interruption; verify/skip completed folds, resume partial folds.
.venv/bin/python -m methods.manu_unet.train_patch_comparison --run --resume

# Alternatively, run one size at a time.
.venv/bin/python -m methods.manu_unet.train_patch_comparison --run --patch 96
.venv/bin/python -m methods.manu_unet.train_patch_comparison --run --patch 128
```

Outputs are under `runs/patch-comparison/`: shared `splits.json`, separate
`smoke96/` and `smoke128/` diagnostics, and full `patch96/` and `patch128/` runs.
Each full run has its own `run.json`, `logs/`, five fold directories and final
`metrics.json`. The original `runs/full-training/` is preserved. The first launch
audits the data and prepares splits if needed; auditing can take several minutes.

The launcher stops on any failed child command. It does not silently reduce patch
size or change the recipe after an out-of-memory error. Smoke checks are a separate
command, not automatically launched by `--run`. Repeating smoke checks requires a
fresh `--output-root`, since completed diagnostics are protected from overwrite.
For full runs, use the same output root and unchanged settings when resuming.
An interruption before the first checkpoint may require a new output root; the
trainer will report that explicitly. Do not run the two sizes simultaneously on
the laptop GPU. Keep the terminal/WSL session alive, or resume after interruption.

Comparison defaults live in `config.py` under `PATCH_COMPARISON_*`; the remaining
settings come from the existing trainer defaults. Do not edit them between folds.
After both experiments finish, compare held-out results descriptively; use inner
validation, not repeated outer-fold inspection, to choose further changes.

## Configuration and resume

[config.py](config.py) owns defaults for the training recipe, early stopping, resources and cache. Use CLI flags for experiment-specific overrides where available. Resume preserves early-stopping history and the original learning-rate schedule. The best checkpoint is selected on every score improvement.

Keep the same scientific and resource settings across all five folds and on resume. Use a new output directory for changed settings. To pause at a chosen epoch without changing the schedule or running held-out inference:

```bash
python -m methods.manu_unet.train --fold 0 --resume --stop-after-epoch 100
```

Resume rejects changes to settings, data and software versions that make a run incompatible. [training_runtime.py](methods/manu_unet/training_runtime.py) allows only explicitly recognized source migrations and writes `*-resume-migration.json` records when it applies one to the run. The [pilot launcher](methods/manu_unet/train_sampling_pilot.py) separately checks its frozen protocol. See the [persisted boundaries](docs/code-map.md#persisted-boundaries) before changing a file that participates in either identity check.

## Results

Outputs default to `runs/full-training/`:

| File | Contents |
|---|---|
| `run.json`, `splits.json` | Configuration, provenance and patient assignments |
| `logs/` | Live progress, timings, memory and errors |
| `fold_N/history.json` | Training loss and inner-validation Dice by epoch |
| `fold_N/last.pt`, `fold_N/best.pt` | Resume state and selected checkpoint |
| `fold_N/predictions/`, `fold_N/metrics.json` | Native-grid held-out masks and per-case Dice |
| `fold_N/complete.json` | Fold completion record |
| `metrics.json` | Summary after all five folds, with one prediction per examination |

Check these files for current progress. Inner-validation Dice selects checkpoints; it is not the final held-out score or the percentage of lesions detected. The [experiment summary](docs/architecture-cleanup-and-pilot-results-summary.md) records the completed 128³ research baseline and the later sampling/loss pilot. Use the recorded settings to reproduce that baseline. The trainer's defaults are not the baseline recipe.

## Research notes

The residual 3D U-Net takes CT and PET as inputs. It uses one random patch per training examination per epoch, preserves quantitative PET values and the full field of view, and exports masks in the original scan geometry. Patient-level five-fold splitting, separate inner validation and smaller patches are adaptations of the upstream baseline, not an exact paper reproduction.

Mixed-precision recovery skips overflowing gradient updates and retries overflowing forward passes in float32 after restoring model buffers and random state. Persistent invalid results stop training. Reproduction evidence is saved locally under `runs/amp-reproduction/` and `runs/loss-reproduction/`; the pilot review is under `runs/pilot-review/`.

See the [analysis guide](docs/analysis.md) for lesion detection, TMTV and SUVmax metrics, native-grid evaluation and other analysis tools. See the [research backlog](docs/TODO.md) for future work.

## Verification

```bash
python -m pip install pytest==9.1.1 mypy==2.1.0
python -m pytest -q
python -m methods.manu_unet.train --help
```

The CPU regression suite covers patient splits, geometry, caching, numerical recovery, resume, held-out routing, evaluation and opt-in sampling. These checks do not establish segmentation quality. CUDA multi-GPU execution remains unverified. Use `--help` for optional DDP and resource settings.

For type checks, run `python -m mypy --check-untyped-defs --follow-imports=skip --ignore-missing-imports methods/manu_unet scripts config.py`. The repository-wide command has existing diagnostics in analysis modules. Compare with the base revision or target the files you changed.
