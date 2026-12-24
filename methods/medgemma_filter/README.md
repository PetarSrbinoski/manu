# Second-stage judge on LesionTracer candidates (MedGemma)

LesionTracer proposes, a judge decides. The candidates are LesionTracer's own lesions plus weaker regions it rejected. The judge keeps or drops each one, so it can remove false positives **and** recover missed lesions.

**Status:** pilot code, CPU-tested on synthetic examinations. No cluster run, and MedGemma itself has not been loaded yet. Fine-tuning (LoRA) and the SAM refiner are not implemented.

## Stages (`python -m methods.medgemma_filter.run <stage> --help`)

| Stage | Output | Needs |
|---|---|---|
| `probabilities` | lesion probability per voxel, native PET grid | GPU, finished LesionTracer fold |
| `candidates` | `candidates.csv`, label maps, `threshold_sweep.csv` | CPU |
| `baselines` | scores from the LesionTracer probability, logistic regression and gradient boosting | CPU, scikit-learn |
| `medgemma` | zero-shot P(lesion) per candidate | GPU, `transformers`, gated weights |
| `evaluate` | `REPORT.md`, `report.json`, one curve per judge | CPU |

- **Candidates:** components of p > 0.5 (exactly LesionTracer's mask), plus components of p > `t_low` (0.1) that never reach 0.5 and are at least 0.1 mL.
- **Features:** original SUV, liver ratio, probability, volume, position, organ overlap and distances. The reference mask only fills label columns.
- **MedGemma input:** one picture with a whole-body PET projection, axial PET, axial CT and coronal PET, plus the measurements as text. The score is the probability of the answer letter, averaged over both answer orders.
- **Preprocessing menu:** `--pet-mode suv | liver | p99` changes the PET display range; `liver` also gives uptake as multiples of the liver.

## Evaluation

Patients are split into five groups. The simple judges are fitted, and every threshold is chosen, on the other groups. Two operating points are reported against LesionTracer alone:

- `fp_matched`: most lesions found with no more false-positive volume than LesionTracer;
- `recall_matched`: least false-positive volume with at most 2 points of recall lost.

Recall counts reference lesions of at least 0.1 mL. Scores computed from the table equal `scripts/segmentation_metrics.py` on the real mask (tested). The default role is inner validation; held-out examinations need `--role held_out --final`. LesionTracer's best checkpoint was selected on the same inner-validation patients, so the pilot is exploratory.

## Cluster job

[`slurm/pilot.sbatch`](slurm/pilot.sbatch) runs all stages for one fold and one LesionTracer arm. It refuses to start before `FOLD_COMPLETE.json` exists, uses one queue slot, and skips finished work when resubmitted. Submitting needs approval ([AGENTS.md](../../AGENTS.md)).

```bash
# Part 1: uses the existing LesionTracer environment
sbatch -J MANU-judge --export=ALL,FOLD=0,ARM=raw methods/medgemma_filter/slurm/pilot.sbatch
# Part 2: adds MedGemma; needs ~/envs/fm and the downloaded weights in ~/hf
sbatch -J MANU-judge --export=ALL,FOLD=0,ARM=raw,MEDGEMMA=1 methods/medgemma_filter/slurm/pilot.sbatch
```

Tests: `pytest tests/test_medgemma_filter.py`
