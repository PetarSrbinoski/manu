# MANU experiments

This directory contains only README files. Start here to find a study's protocol and evidence. The [method index](../methods/README.md) owns implementation links. The [research backlog](../docs/TODO.md) lists work that has not started.

| Experiment | Scope | Status |
|---|---|---|
| [MANU U-Net](manu-unet/README.md) | The shared PyTorch/MONAI pipeline, the 96³ and 128³ comparison, and the 128³ sampling/loss pilot | The completed 128³ five-fold run is the current research baseline. |
| [Whole-volume preprocessing](whole-volume-preprocessing/README.md) | Matched native whole-volume training with as-distributed CT vs. windowed CT | Scripts checked on synthetic data; no cohort training yet. |
| [Legacy 10-epoch baseline](legacy-10-epoch/README.md) | The earlier Microsoft U-Net run and its historical comparisons | Archived. Its comparator B is not the current MANU baseline. |
| [Promptable foundation models](promptable-fm-lymphoma/README.md) | SAM 3 and MedSAM2 with simulated clicks against the U-Net; planned MedGemma arm | Planned. No run yet. |

## Start a new experiment

Use the [placement guide](../docs/work-placement.md) to decide whether the work needs a new study.

1. Choose a stable lower-case, hyphenated study ID. Add `experiments/<study-id>/README.md` and register it in the table above. Record the research question, inputs, methods or analysis workflow, comparator, metrics, and code or model revisions. Record split roles, checkpoint selection and any known training overlap where they apply; say why if they do not.
2. Describe the protocol and overrides in the study README. Put reusable training, inference, preprocessing, prompts and dependencies in `methods/<method_id>/`. A cross-method study links to each method instead of copying its code.
3. Send generated outputs to a fresh `runs/<method_id>/<study-id>/<run-id>/` directory. For study-level analysis with no single method owner, use `runs/analysis/<study-id>/<run-id>/`. Record resolved settings, input identities, source revisions and generated artifacts; include split and model provenance where applicable. Keep variants in separate run directories. Resume an existing run only if its recorded settings and identities still match.
4. Put approved, lightweight summaries in `docs/research-results/YYYY-MM-DD-<study-id>.md` and link them from the study README. State the cohort, split role, metrics and limitations. Keep raw logs, scans, masks, checkpoints and credentials out of Git. Check `git diff --cached --name-only` before committing to catch files that ignore rules miss. Do not overwrite historical records or relocate existing runs to fit the new convention.
