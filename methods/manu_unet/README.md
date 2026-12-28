# MANU U-Net method

The active method adapts Microsoft's residual 3D U-Net to aligned PET SUV and CT. It audits patient-grouped splits, uses inner validation to select checkpoints, and exports binary masks on the native PET grid.

- [train.py](train.py) owns training and held-out inference. [training_data.py](training_data.py), [training_runtime.py](training_runtime.py) and [training_options.py](training_options.py) own data, checkpoint identity and the resolved recipe. Defaults still live in [config.py](../../config.py).
- [train_patch_comparison.py](train_patch_comparison.py) and [train_sampling_pilot.py](train_sampling_pilot.py) launch studies of this method. The [experiment record](../../experiments/manu-unet/README.md) points to their protocols and results.
- [preprocess_whole_volume.py](preprocess_whole_volume.py) and [train_whole_volume_comparison.py](train_whole_volume_comparison.py) implement the [whole-volume CT comparison](../../experiments/whole-volume-preprocessing/README.md) separately from the patch trainer.
- [The code map](../../docs/code-map.md) links the regression tests. [The analysis guide](../../docs/analysis.md) covers saved-mask scoring and method-specific analysis.

Run `python -m methods.manu_unet.train --help` from the repository root. Use `-m` for method commands rather than invoking these source files directly. The [project README](../../README.md#run) has command examples. Old `scripts/train.py`-style commands and `scripts.*` imports still delegate here. The frozen pilot keeps its original child command paths and source checks. Do not change adapters or source identity rules without checking the [persisted boundaries](../../docs/code-map.md#persisted-boundaries).
