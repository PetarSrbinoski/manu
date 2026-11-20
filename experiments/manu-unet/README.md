# MANU U-Net

These studies use [MANU U-Net](../../methods/manu_unet/README.md). They compare patch sizes and screen sampling and loss changes using patient-grouped splits. The completed 128³ run is the research baseline, not the trainer's default configuration.

| Find | Location |
|---|---|
| Training and launch commands | [MANU setup and commands](../../README.md#setup), [patch comparison](../../README.md#patch-comparison) |
| Source and regression tests | [MANU U-Net implementation](../../methods/manu_unet/README.md) and [code map](../../docs/code-map.md). |
| Completed 96³ and 128³ runs and the subsequent sampling/loss pilot | [Experiment record](../../docs/architecture-cleanup-and-pilot-results-summary.md). The patch comparison is held-out; the pilot used fold-0 inner validation only. Neither pilot candidate passed its screen. |
| Metric definitions and report generation | [Analysis guide](../../docs/analysis.md) |

Existing runs retain their recorded paths, including `runs/patch-comparison/` and `runs/sampling-loss-pilot/`. Do not move them or change their frozen protocol to follow the folder convention for new experiments. Use the actual split manifest, run configuration and completion records to reproduce or resume a run.

The [legacy experiment](../legacy-10-epoch/README.md) is a separate study. Its arm B (`testTraining`) is not this 128³ baseline, and its scores do not establish a matched comparison to this run.
