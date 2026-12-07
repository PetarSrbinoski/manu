# Legacy 10-epoch study: results summary

This summary records the completed [legacy 10-epoch study](../../experiments/legacy-10-epoch/README.md). It covers the 145-examination comparison of A and B, the 10-examination orientation against autoPET III (C), and the false-positive anatomy review. All values are copied from records at commit `42131e24c78e69fe2afa027317c68499605be6c7`; nothing was recomputed for this summary. Source paths below are relative to that commit, not to this checkout.

**Review status:** pending project review.

**B is not the current MANU baseline.** B is the historical `testTraining` run with seed-20261006 folds and 64³ patches. The current research baseline is the completed 128³ [MANU U-Net](../../experiments/manu-unet/README.md) run. These results do not establish a matched comparison with it.

## Cohort and data

- autoPET FDG-PET-CT-Lesions (autoPET v2, NIfTI), lymphoma examinations selected by `diagnosis == LYMPHOMA`: 145 examinations from 144 patients. One patient has two examinations; both are always in the same fold.
- Every examination has at least one reference lesion. There are no negative examinations, so patient-level specificity cannot be estimated.
- Inputs per examination: CT resampled to the PET grid, PET in SUV, and the reference mask. A and B were scored on byte-identical CT, SUV and reference files (SHA-256).

## Models

| | Model | Folds and checkpoint |
|---|---|---|
| **A** | [Microsoft lymphoma U-Net](../../methods/microsoft_lymphoma_unet/README.md), upstream `81129243db3c868370a7664c9adc2ad52609484f`, unmodified code except `--epochs 10`. Residual 3D U-Net, CT + PET input, 192³ patches, Dice loss, AdamW, cosine schedule over 10 epochs. | Five patient-grouped folds, seed 42. The scored fold was also the validation set used to choose the checkpoint (see limitations). Epoch 10 was selected in all five folds. |
| **B** | Historical `testTraining` pipeline: the same network family with 64³ patches, no foreground crop, mixed precision, 500-epoch budget with early stopping. | Five patient-grouped folds, seed 20261006. Checkpoint chosen on an inner validation split of the training patients. Training stopped at 150 / 116 / 180 / 272 / 112 epochs; selected epochs 100 / 66 / 130 / 222 / 62. These training details come from the historical report and were not verified against B's original training logs. |
| **C** | Official [autoPET III](../../methods/autopet3/README.md) checkpoint (MIC-DKFZ winning submission): 5-fold ensemble, mirroring test-time augmentation, run unmodified. | Not trained in this project. **Its training data include all ten evaluated examinations.** |

The A and B folds differ: only 35 of 144 patients share a fold index. Per-fold numbers are therefore not comparable between A and B. Every examination was scored with the prediction of the model that held its patient out, so predictions are paired by examination and the comparison is made per examination rather than per fold. This pairing does not make A's scores independent: A's checkpoint was selected on the scored fold (limitation 1), so the paired results are descriptive, not a comparison of two independent held-out estimates.

## Metrics

Definitions follow Microsoft's unmodified `metrics/metrics.py` on the native PET grid. Lesions are 18-connected components.

- **Dice** on binary masks. No examination had an empty reference or prediction.
- **FPV / FNV (mL):** volume of predicted components touching no reference voxel / reference components touched by no prediction. These are component-level, so a partly segmented lesion has FNV 0.
- **Detection:** C1 any overlap; C2 best-IoU match with IoU ≥ 0.5; C3 the prediction contains the matched reference lesion's SUVmax voxel. Recall is the share of reference lesions found; precision is TP / (TP + FP) over predicted components.
- **TMTV** (mask voxels × voxel volume), **SUVmax** (one value per examination), **TLG**.
- Dmax was not computed; Microsoft's implementation needs hundreds of GiB for these masks.

The faster contingency-table implementation was checked against Microsoft's original functions: 176/176 values matched on 8 examinations. The autoPET III evaluation reused the same code; recomputing all 20 A/B evaluations reproduced 480/480 stored values, and all 40 masks were verified on the SUV grid.

## A vs B: 145 examinations, out-of-fold

| Metric (per examination) | A | B |
|---|---|---|
| Dice, mean ± SD | 0.301 ± 0.237 | 0.277 ± 0.215 |
| Dice, median [IQR] | 0.267 [0.078, 0.471] | 0.259 [0.079, 0.463] |
| FPV, median [IQR] (mL) | 471 [240, 1050] | 291 [182, 455] |
| FNV, median [IQR] (mL) | 0.49 [0, 2.38] | 1.80 [0.02, 7.99] |
| TMTV absolute error, mean / median (mL) | 751.8 / 572.5 | 329.6 / 264.1 |
| TMTV signed relative error, median | +3.69 | +1.37 |
| SUVmax absolute error, mean / median | 51.06 / 21.77 | 51.57 / 25.72 |
| Predicted lesions, median [IQR] | 68 [42, 130] | 39 [27, 59] |

Reference: median TMTV 163 mL [46.5, 340]; median 9 lesions [3, 21].

**Pooled lesion detection** (3,304 reference lesions; 95% patient-bootstrap CI, 2,000 resamples):

| Criterion | A recall | A precision | A F1 | B recall | B precision | B F1 |
|---|---|---|---|---|---|---|
| C1 any overlap | 0.493 (0.439–0.560) | 0.093 (0.065–0.127) | 0.156 (0.114–0.200) | 0.405 (0.351–0.467) | 0.293 (0.238–0.351) | 0.340 (0.303–0.376) |
| C2 IoU ≥ 0.5 | 0.172 (0.142–0.209) | 0.029 (0.021–0.039) | 0.049 (0.037–0.064) | 0.143 (0.114–0.178) | 0.068 (0.054–0.084) | 0.093 (0.075–0.109) |
| C3 SUVmax voxel | 0.371 (0.332–0.419) | 0.062 (0.044–0.083) | 0.106 (0.080–0.136) | 0.350 (0.304–0.402) | 0.168 (0.135–0.200) | 0.227 (0.195–0.255) |

**Paired differences** (Δ = B − A per examination; Wilcoxon signed-rank with Holm adjustment over 15 metrics; 95% CI from 10,000 patient-bootstrap resamples):

| Metric | Mean Δ (95% CI) | B better / A better / ties | Holm-adjusted p |
|---|---|---|---|
| Dice | −0.024 (−0.049 to −0.001) | 69 / 74 / 2 | 0.51 |
| FPV (mL) | −306 (−392 to −225) | 100 / 45 / 0 | 9.2 × 10⁻⁹ |
| FNV (mL) | +7.8 (3.9 to 13.4) | 13 / 77 / 55 | 1.3 × 10⁻¹⁰ |
| TMTV absolute error (mL) | −422 (−521 to −327) | 108 / 37 / 0 | 4.4 × 10⁻¹² |
| SUVmax absolute error | +0.51 (−1.90 to 2.88) | 41 / 40 / 64 | 1.0 |
| TLG absolute error | −3,386 (−4,045 to −2,759) | 115 / 30 / 0 | 3.9 × 10⁻¹⁵ |
| Recall C1 | −0.092 (−0.124 to −0.064) | 16 / 69 / 60 | 4.4 × 10⁻⁹ |
| Recall C2 | −0.062 (−0.115 to −0.010) | 35 / 68 / 42 | 0.019 |
| Recall C3 | −0.028 (−0.066 to 0.008) | 45 / 44 / 56 | 1.0 |
| FP lesions C1 | −90.9 (−123.7 to −61.9) | 107 / 37 / 1 | 1.8 × 10⁻¹³ |
| Precision C1 | +0.115 (0.090 to 0.141) | 116 / 26 / 3 | 7.8 × 10⁻¹⁴ |
| Precision C3 | +0.036 (0.020 to 0.053) | 99 / 42 / 4 | 1.7 × 10⁻⁵ |

The FP-lesion counts and precision under C2 and C3, and precision C2, are in `paired_tests.csv`.

**Interpretation.** Neither arm is better overall. A finds more reference lesions and misses less volume. B produces about a quarter of A's false-positive lesions, about half its FPV and less than half its TMTV error, and roughly doubles pooled F1 under C1 and C3. The Dice difference is small: the bootstrap CI of the mean lies just below zero, and the Holm-adjusted Wilcoxon test is not significant. These tests reflect case sampling only: each arm was trained once, so training variance is unknown and p-values are descriptive.

## Orientation against autoPET III: 10 examinations

Ten patients were drawn from the 144 sorted lymphoma patients with `random.Random(42).sample`, taking the first examination of each. The subset has 348 reference lesions (median 8.5 per examination, reference TMTV 6.7–2,481 mL, median 206 mL vs 163 mL in the full cohort). A and B are their stored out-of-fold predictions.

**C was trained on these ten examinations and their reference masks. Its scores are an optimistic orientation, not an independent generalization result or a fair competitor to A and B.** No statistical tests were run (n = 10, confounded exposure).

| Metric (per examination) | A | B | C |
|---|---|---|---|
| Dice, mean | 0.354 | 0.333 | 0.924 |
| Dice, median [IQR] | 0.261 [0.149, 0.616] | 0.362 [0.163, 0.452] | 0.930 [0.914, 0.949] |
| FPV, median [IQR] (mL) | 590 [340, 983] | 184 [106, 280] | 0.14 [0, 1.37] |
| FNV, median [IQR] (mL) | 0.42 [0.003, 1.71] | 1.26 [0.087, 8.3] | 0.11 [0.003, 0.42] |
| TMTV absolute error, median (mL) | 626 | 259 | 10.4 |
| Predicted SUVmax equals reference (exams) | 1/10 | 1/10 | 8/10 |

| Pooled detection (348 lesions), recall / precision / F1 | A | B | C |
|---|---|---|---|
| C1 any overlap | 0.52 / 0.13 / 0.21 | 0.39 / 0.45 / 0.42 | 0.74 / 0.89 / 0.81 |
| C2 IoU ≥ 0.5 | 0.24 / 0.05 / 0.09 | 0.13 / 0.09 / 0.10 | 0.53 / 0.62 / 0.57 |
| C3 SUVmax voxel | 0.44 / 0.10 / 0.16 | 0.36 / 0.25 / 0.29 | 0.68 / 0.78 / 0.72 |
| False-positive lesions (C1), total | 1,355 | 278 | 33 |

The gap between A/B and C is driven mainly by false-positive volume (about three orders of magnitude in median FPV); median FNV is below 1.5 mL for all three. On this subset, A median Dice (0.26) matches its full-cohort value (0.27), while B scores higher (0.36 vs 0.26).

## False-positive anatomy: same 10 examinations

Every false-positive component of at least 20 mL from A and B (48 components, 24 each) was reviewed visually on axial CT, axial SUV and coronal CT through its centroid. A structure was named only when clearly recognizable: 42 assignments are high confidence, 5 medium and 1 unassigned. **This is a visual assessment, not an organ segmentation or a radiological read.**

| Structure | A volume (share) | B volume (share) |
|---|---|---|
| Brain | 2,853 mL (44.1%), 7 exams | 957 mL (42.8%), 8 exams |
| Urinary bladder | 2,222 mL (34.3%), 9 exams | 531 mL (23.7%), 6 exams |
| Heart (left-ventricular myocardium) | 608 mL (9.4%), 3 exams | 98 mL (4.4%), 2 exams |
| Kidneys / renal region | 336 mL (5.2%), 4 exams | 329 mL (14.7%), 4 exams |
| Unassigned (≥ 20 mL) | 0 mL | 24 mL (1.1%) |
| Components < 20 mL, not reviewed | 454 mL (7.0%) | 299 mL (13.4%) |
| **All false-positive volume** | **6,472 mL** | **2,237 mL** |

About 93% (A) and 86% (B) of false-positive volume lies in four structures with normally high FDG uptake. C has 9.4 mL of false-positive volume across all ten examinations. The predicted SUVmax voxel lies outside the reference in 9/10 examinations for A and B and in 2/10 for C; among reviewed components it lies in the bladder (A 4, B 4) or brain (A 2, B 1). A single physiological false positive therefore sets the whole examination's SUVmax error.

## Limitations

1. **Checkpoint selection in A used the scored fold.** Microsoft's inference picks the checkpoint with the best validation Dice, and in this run the validation set was the held-out fold itself: the recorded validation Dice of the selected checkpoints (0.271, 0.294, 0.331, 0.184, 0.434 for folds 0–4) closely tracks the native-grid scored Dice of the same folds (0.271, 0.292, 0.332, 0.184, 0.433). Epoch 10, the last epoch, was selected in all five folds, so the outcome coincides with a fixed last-epoch rule, but the procedure is not independent. **A's scores are not independent held-out estimates.**
2. **autoPET III training-data overlap.** C was trained on all ten evaluated examinations. Its results cannot separate method quality from exposure.
3. **A and B differ in many settings at once** (patch size, crop, training patients per fold, checkpoint rule, stopping, schedule, precision and folds). Differences cannot be attributed to one cause.
4. **One training run per arm.** Training variance is unknown; A was not seeded.
5. **Short or interrupted training.** A trained for 10 epochs (upstream default 500). B stopped at 112–272 epochs with the learning rate still high.
6. **Lesion-positive cohort only.** No false-positive rate on negative scans.
7. **Small, descriptive subsets.** The autoPET III orientation and the anatomy review use ten examinations; the anatomy labels are visual and exclude components under 20 mL.
8. **B's training details are unverified.** B's epochs, selected checkpoints, inner validation split and fold agreement with A are taken from the historical report (`REPORT_MK.md`, sections 4–5). They have not been independently checked against B's original training logs, which are not in the repository. B's scores themselves come from the recorded per-examination evaluation.

## Source records

Paths are relative to commit `42131e24c78e69fe2afa027317c68499605be6c7` (branch `baseline-10-epoch-runv`). Do not run the archived scripts in place; follow the reproduction precautions in the [study record](../../experiments/legacy-10-epoch/README.md).

| Result | Record |
|---|---|
| A cross-validation, fold checkpoints and selected epochs | `experiments/unet_10ep/manifest.json`, `experiments/unet_10ep/summary/index.csv`, `experiments/unet_10ep/light_eval/light_summary_all_folds.md` |
| A vs B metrics, pooled detection, paired tests | `evaluation/a_vs_b_full_metrics/README.md`, `results_tables.md`, `aggregate_by_experiment.csv`, `detection_pooled.csv`, `paired_tests.csv` |
| Metric implementation and its validation | `evaluation/a_vs_b_full_metrics/evaluate_a_vs_b.py`, `validation_against_microsoft.csv`, `compute_manifest.json` |
| autoPET III subset, inference and comparison | `experiments/autopet3_subset10/manifest.json`, `autopet_run_subset.py`, `evaluation/autopet3_vs_a_b/REPORT.md`, `results_tables.md`, `consistency_check.csv`, `geometry_check.csv`, `compute_manifest.json` |
| False-positive anatomy and SUVmax source | `evaluation/visual_analysis_and_report/REPORT_MK.md` (Macedonian), `fp_anatomy_review.csv`, `fp_anatomy_summary.csv`, `suvmax_source.csv` |
| B training details (epochs, inner validation, fold overlap with A) | `evaluation/visual_analysis_and_report/REPORT_MK.md`, sections 4–5. Not verified against B's original training logs; B's run directory is not in the repository. |

Predictions, checkpoints, case-level outputs and scan-derived figures stay outside `main`.
