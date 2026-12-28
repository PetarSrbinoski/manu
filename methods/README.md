# Segmentation methods

Start here to find the implementation. Use the [experiment index](../experiments/README.md) to find a study's protocol and evidence. Multiple studies and runs can use the same method.

| Method | Implementation | Status |
|---|---|---|
| [MANU U-Net](manu_unet/README.md) | Local PyTorch/MONAI trainer, inference and method-specific tools | Active. The completed 128³ run is the research comparator. |
| [Microsoft lymphoma U-Net](microsoft_lymphoma_unet/README.md) | Archived upstream workflow and original comparison snapshot | Historical only. |
| [autoPET III](autopet3/README.md) | Archived official-checkpoint inference workflow | Historical only. Its evaluated cases overlapped its training data. |
| [LesionTracer on MANU folds](lesiontracer/README.md) | autoPET III winning solution (nnU-Net ResEncL + organ head), trained from scratch per outer fold; resumable SLURM job | New, primary model line. CPU-tested and smoke-tested locally; no HPC run yet. |
| [Click-prompted foundation models](promptable_click/README.md) | SAM 3 and MedSAM2 fine-tuning and simulated-click evaluation, ported from the supervisors' notebooks; SLURM wrapper | New. CPU-tested; no GPU run yet. |
<<<<<<< Updated upstream
| [Second-stage judge (MedGemma)](medgemma_filter/README.md) | Keeps or drops LesionTracer candidates; compared with simple classifiers; SLURM pilot | New. CPU-tested; no GPU run yet. |
| [MedGemma → SAM 3](medgemma_sam3/README.md) | Zero-shot axial PET/CT localization followed by point-prompted 3D masks; standalone GPU handoff | CPU-tested; real-model CUDA smoke pending. |
=======
| [MedGemma 2 localization probe](medgemma_localization/README.md) | Gated MedGemma 2 26B MoE (8-bit) free-detection bbox probe on full PET slices, ported from the official CXR localization notebook; one-click SLURM runner | Exploratory. CPU-tested; no GPU run yet. |
| [MedGemma-box SAM 3 probe](medgemma_sam3/README.md) | SAM 3 point-click segmentation driven by MedGemma localization boxes, with an oracle-click control arm; consumes a completed localization run | Exploratory. CPU-tested; no GPU run yet. |
>>>>>>> Stashed changes

## Add a method

Use the [placement guide](../docs/work-placement.md) to decide whether the work needs a new method.

Use a stable `snake_case` ID and create `methods/<method_id>/README.md`. Keep the implementation and its method-specific settings, prompts and dependency files together. Document the inputs, native-grid outputs, code or model revision, and how to preview and verify commands. Register the method here. Add studies and generated outputs using the [experiment layout](../experiments/README.md#start-a-new-experiment).

Reuse the [saved-mask manifest contract](../docs/analysis.md#evaluate-saved-predictions) for evaluation. Keep a method's model, preprocessing and checkpoint assumptions in its own code. Follow [AGENTS.md](../AGENTS.md) before downloading models, moving data or starting a run.
