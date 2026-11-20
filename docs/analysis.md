# Segmentation analysis

Run the examples from the repository root with the environment from the [README](../README.md). Install the optional analysis dependencies with `python -m pip install -r requirements-analysis.txt` if needed. These tools preserve their inputs and require fresh output directories. See [AGENTS.md](../AGENTS.md) before starting GPU work.

## Evaluate saved predictions

```bash
python scripts/evaluate_segmentation.py \
  --run runs/patch-comparison/patch128 \
  --splits runs/patch-comparison/splits.json \
  --data-root data/autopet-v2-lymphoma \
  --output runs/manu_unet/patch-comparison/evaluation128
```

`--run` reads MANU U-Net's completed held-out predictions. Use `--fold 0` to select a single fold. The evaluator checks split identity, patient routing and prediction inventory. It does not certify how the checkpoint was trained. This command evaluates saved masks without training or running inference.

To score masks from another workflow, use `--manifest inputs.json` instead of `--run`. Supply a JSON list of records with `case_id` (`patient/examination`), `patient`, `reference`, `pet` and `prediction`. File paths can be absolute or relative to the input manifest. The caller is responsible for verifying patient routing and checkpoint provenance when using this mode.

The report contains `per_case.csv`, `reference_lesions.csv`, `metrics.json`, `summary.json` and `manifest.json`. The manifest records input checksums, source and dependency versions, and completion status. Use only completed reports for comparisons. An interrupted report is not complete. Retry in a new output directory.

## Interpret the metrics

[segmentation_metrics.py](../scripts/segmentation_metrics.py) defines the metrics. [test_analysis_tools.py](../tests/test_analysis_tools.py) covers key conventions and upstream comparison fixtures.

- Evaluation uses the native PET grid. PET and binary masks must have matching shapes and affines. The evaluator does not resample. Voxel volume in mL is the absolute determinant of the spatial affine divided by 1,000.
- Foreground Dice measures overlap, not the fraction of detected lesions. Two empty masks have Dice 1. TMTV is segmented volume in mL. SUVmax is peak PET SUV within the mask. An empty mask has zero TMTV and SUVmax.
- A lesion is an 18-connected component. C1 counts any overlap. C2 requires IoU of at least 0.5 with the best-overlapping reference component. C3 uses the best-IoU reference and checks whether its peak-SUV voxel is inside the prediction. C2 and C3 count a reference as matched at most once.
- FPV/FNV count whole unmatched components. Voxelwise FP/FN volumes also include delineation errors in matched lesions. Report which definition you use.
- Reference bins are <1 mL, 1 to <10 mL, and ≥10 mL. These are exploratory volume bins, not clinical categories. Pooled recall weights lesions rather than patients. Report the split role; held-out evaluation and pilot inner validation are not interchangeable.

## Inspect MANU U-Net checkpoints, errors and sampling

Run these tools with `python -m methods.manu_unet.<module> --help` to see their options.

| Task | Entry point | Boundary |
|---|---|---|
| Export inner-validation predictions | [predict_inner_validation.py](../methods/manu_unet/predict_inner_validation.py) | Preview by default. Use only a trusted local checkpoint and its audited split. Evaluate the exported `evaluation_inputs.json` with `--manifest`. |
| Review paired 96³ and 128³ errors | [review_patch_errors.py](../methods/manu_unet/review_patch_errors.py) | Pass `--evaluation96`, `--evaluation128`, `--data-root` and a new `--output`. Requires matched completed reports. The tool rechecks the stored PET, reference and prediction hashes before plotting. CT comes separately from the data root and is checked for geometry. |
| Audit patch coverage | [audit_sampling.py](../methods/manu_unet/audit_sampling.py) | Preview by default. Reads training cases only. Measures lesion visibility on the preprocessing grid, not native-grid detection quality. |
| Check patch memory or throughput | [benchmark_patches.py](../methods/manu_unet/benchmark_patches.py) | Preview by default. `--execute` starts a bounded GPU workload. Results do not estimate segmentation quality. |

See the [experiment summary](architecture-cleanup-and-pilot-results-summary.md) for the completed patch comparison and sampling/loss pilot.
