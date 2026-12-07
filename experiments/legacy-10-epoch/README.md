# Legacy 10-epoch baseline

This is the archived [Microsoft lymphoma U-Net](../../methods/microsoft_lymphoma_unet/README.md) experiment from `baseline-10-epoch-runv` at `42131e24c78e69fe2afa027317c68499605be6c7`. It used 192³ patches, ten epochs per fold, and five patient-grouped folds with seed 42. It is not the [current MANU baseline](../manu-unet/README.md). The legacy run excluded the scored fold from gradient training but used it to select the checkpoint. Its scores are **not independent held-out estimates**. The archived logs record epoch 10 as the selected checkpoint in all five folds.

A results summary, pending review, is in [docs/research-results/2026-10-19-legacy-10-epoch.md](../../docs/research-results/2026-10-19-legacy-10-epoch.md). It copies values from the records below and states their limitations; it does not include the records themselves.

| Record | What it contains |
|---|---|
| `experiments/unet_10ep/light_eval/light_summary_all_folds.md` | Historical scores on the folds used for checkpoint selection. The original upstream pin is `81129243db3c868370a7664c9adc2ad52609484f`. |
| `evaluation/a_vs_b_full_metrics/README.md` | A is the 10-epoch Microsoft run. B is the historical `testTraining` run with seed-20261006 folds, not today's 128³ run. The shared cases do not make this a matched training comparison. |
| `evaluation/autopet3_vs_a_b/REPORT.md` | C is the official [autoPET III](../../methods/autopet3/README.md) checkpoint. All ten evaluated examinations overlap its training data. Its scores are not independent generalization results. |
| `evaluation/visual_analysis_and_report/REPORT_MK.md` | Historical examples, component analysis and figures for the original comparisons. |
| `README.md` | Original workflow and environment. Its autoPET III status is superseded by the later comparison. Follow current project rules, not the archived Git instructions. |

## Source records and reproduction

The paths above are relative to the pinned historical commit, not this checkout. Only this study summary is included here. The historical branch and its records remain separate; do not merge its raw logs, case-level outputs or scan-derived figures into `main`.

Do not run the archived scripts in place. They use historic environments, machine-specific paths and outputs that can overwrite records. For an approved reproduction, start from a separate checkout of the recorded commit, review and redirect every write destination, including absolute paths, and use a fresh `runs/microsoft_lymphoma_unet/legacy-10-epoch/<run-id>/` output location. A separate checkout alone does not isolate writes. Follow [AGENTS.md](../../AGENTS.md) before downloading dependencies, accessing patient data or launching a run.
