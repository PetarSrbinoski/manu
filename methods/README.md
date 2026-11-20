# Segmentation methods

Start here to find the implementation. Use the [experiment index](../experiments/README.md) to find a study's protocol and evidence. Multiple studies and runs can use the same method.

| Method | Implementation | Status |
|---|---|---|
| [MANU U-Net](manu_unet/README.md) | Local PyTorch/MONAI trainer, inference and method-specific tools | Active. The completed 128³ run is the research comparator. |
| [Microsoft lymphoma U-Net](microsoft_lymphoma_unet/README.md) | Archived upstream workflow and original comparison snapshot | Historical only. |
| [autoPET III](autopet3/README.md) | Archived official-checkpoint inference workflow | Historical only. Its evaluated cases overlapped its training data. |

## Add a method

Use a stable `snake_case` ID and create `methods/<method_id>/README.md`. Keep the implementation and its method-specific settings, prompts and dependency files together. Document the inputs, native-grid outputs, code or model revision, and how to preview and verify commands. Register the method here. Add studies and generated outputs using the [experiment layout](../experiments/README.md#start-a-new-experiment). A change in seed, patch size, sampler, loss or checkpoint does not by itself need another method folder.

Reuse the [saved-mask manifest contract](../docs/analysis.md#evaluate-saved-predictions) for evaluation. Keep a method's model, preprocessing and checkpoint assumptions in its own code. Follow [AGENTS.md](../AGENTS.md) before downloading models, moving data or starting a run.
