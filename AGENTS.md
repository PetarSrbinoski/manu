# Working on MANU

MANU is a research codebase for segmenting lymphoma lesions in PET/CT. Its goal is to learn which methods improve lesion segmentation over a reproducible baseline. It does not establish patient-level diagnosis or clinical performance. The completed 128³ run in the [MANU U-Net experiment](experiments/manu-unet/README.md) is the research baseline. That is not the trainer's default recipe.

## Where to start

- Adding work or unsure where it belongs? Use the [placement guide](docs/work-placement.md) to decide whether it needs a separate method, study, run, or documentation entry.
- Setting up or running a command? Use the [README](README.md).
- Changing code? Use the [code map](docs/code-map.md) to find the owner and its tests. Read [config.py](config.py) for actual defaults and the command's `--help` for overrides.
- Working on a model or inference workflow? Start with the [method index](methods/README.md). Working on a study? Use the [experiment index](experiments/README.md) for its protocol and evidence. Do not run archived commands in place.
- Evaluating results? Use the [analysis guide](docs/analysis.md) for shared input, metric and report conventions. Check the experiment's split manifest, run metadata, epoch histories and completion records for actual settings and status.
- Planning research? Read [docs/TODO.md](docs/TODO.md). An entry there is not authorization to execute it.

This file is the canonical guide for project intent and ways of working. Old local prompts and plans are historical notes, not session instructions.

## Research and data rules

- Keep all visits from one patient in the same outer fold. Use inner validation for tuning, checkpoint selection and promotion decisions. Reserve held-out folds for final evaluation. Do not treat overlapping training and test cohorts as independent evidence.
- Keep CT and PET aligned, quantitative SUV values intact and the full field of view available for inference. Produce binary masks on the native PET grid. Reference masks are targets, not model inputs.
- Keep original data, splits, checkpoints and completed reports intact. Give changed scientific settings a new run directory. Resume only with compatible settings and known provenance. Load only trusted local checkpoints.
- Report results with the cohort, split role, checkpoint rule and metric definitions. Report lesion detection alongside overlap when judging a detection claim. Label exploratory results and distinguish recorded results from checks performed this session.
- Get explicit approval before launching training, fine-tuning, GPU workloads, large downloads or installs, or transferring data or artifacts to a cluster or external service. CPU tests on synthetic fixtures and command previews are the default checks.

## School cluster

- Read the school's [Singularity images guide](docs/Singularity%20images%20guide.pdf) before preparing or running anything on the cluster. Confirm the current partition, scheduler limits, GPU resources, storage quotas and approved paths with the operator; treat the guide's job values as examples.
- Use an approved Singularity image. Submit compute workloads through Slurm, not from a login shell. Request only the resources the job needs and use `singularity exec --nv` inside the allocation for GPU jobs. Do not install packages on the host or modify a shared image. Get explicit approval before submitting jobs, pulling/building images, or transferring data.
- Use approved mounts: source code and original data read-only, and separate writable storage for caches, outputs and logs. Keep datasets, `.sif` images, environments, Slurm logs, caches and generated run artifacts out of Git and outside the cluster checkout.

## Making changes

1. Check `git status`, preserve existing work and fetch the latest `origin/main`. Make changes on a clearly named branch based on up-to-date `main`, never directly on `main`. After explicit approval, merge that branch into `main`; do not merge or push before approval. Trace the CLI or test to the module that owns the behavior before adding another helper or configuration value.
2. Keep behavior-preserving refactors separate from scientific changes. Check whether a touched file contributes to a trainer or frozen-protocol hash. Do not bypass identity checks or silently approve an older source revision.
3. Add a focused regression test for changed behavior and run the CPU suite when practical. For documentation-only edits, check the affected links and examples. Follow the [README verification commands](README.md#verification) for code changes. Report checks you could not run and do not treat a smoke test as evidence of model quality.
4. On handoff, state what changed, what was verified and what is still open.
