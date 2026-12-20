"""Command line for LesionTracer on the MANU patient folds.

Stages per outer fold (see hpc/lesiontracer_fold.sbatch for the full order):
  prepare  -> raw lesion + organ datasets (train + inner validation) and the held-out image folder
  [nnUNetv2_extract_fingerprint on the lesion dataset]
  plans    -> LesionTracer plans with this fold's intensity statistics, into both preprocessed folders
  [nnUNetv2_preprocess for both datasets; nnUNetv2_merge_lesion_and_organ_dataset]
  splits   -> splits_final.json (nnU-Net fold 0 = MANU train vs inner validation)
  train    -> autoPET3_Trainer_MANU, resumable with --continue
  predict  -> held-out examinations with checkpoint_final (or --checkpoint), native PET grid
  manifest -> input list for scripts/evaluate_segmentation.py --manifest

nnUNet_raw, nnUNet_preprocessed and nnUNet_results must be set in the environment.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from methods.lesiontracer import dataset as ds  # noqa: E402


def _env(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f'{name} is not set')
    return Path(value)


def _allow_checkpoint_numpy_types() -> None:
    """nnU-Net 2.5.1 checkpoints hold numpy scalars (logging, EMA Dice). torch >= 2.6 loads with
    weights_only=True; allow exactly these types instead of disabling the safe loader."""
    import numpy as np
    import torch
    scalar = getattr(getattr(np, '_core', np.core), 'multiarray').scalar
    dtypes = [np.dtype] + [type(np.dtype(t)) for t in ('float16', 'float32', 'float64', 'int32', 'int64', 'bool')]
    torch.serialization.add_safe_globals([scalar, *dtypes])


def _register_trainers() -> None:
    """Make our trainer subclasses visible to nnU-Net's class lookup without editing the vendored repo."""
    from nnunetv2.inference import predict_from_raw_data
    from nnunetv2.run import run_training
    from methods.lesiontracer.trainer import TRAINERS
    _allow_checkpoint_numpy_types()
    for module in (run_training, predict_from_raw_data):
        original = module.recursive_find_python_class
        if getattr(original, '_manu', False):
            continue

        def lookup(folder, name, current_module, _original=original):
            return TRAINERS[name] if name in TRAINERS else _original(folder, name, current_module)
        lookup._manu = True
        module.recursive_find_python_class = lookup


def _record(fold: int, base: int) -> dict:
    path = _env('nnUNet_raw') / ds.dataset_name(fold, base=base) / 'manu_fold.json'
    return json.loads(path.read_text())


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f'wrote {path}')


def cmd_prepare(a):
    manifest = ds.load_manifest(a.splits)
    limit = json.loads(a.limit) if a.limit else None
    rec = ds.write_raw_datasets(manifest, a.fold, a.data_root, _env('nnUNet_raw'), a.heldout_dir,
                                base=a.base, mode=a.mode, limit=limit)
    print({r: len(c) for r, c in rec['roles'].items()}, rec['lesion_dataset'], rec['organ_dataset'])


def cmd_plans(a):
    pre = _env('nnUNet_preprocessed')
    lesion = ds.dataset_name(a.fold, base=a.base)
    fingerprint = json.loads((pre / lesion / 'dataset_fingerprint.json').read_text())
    for organs in (False, True):
        name = ds.dataset_name(a.fold, organs=organs, base=a.base)
        # The organ dataset uses the lesion dataset's statistics; only its _seg arrays are merged.
        plans = ds.plans_from_fingerprint(fingerprint, name, smoke_patch=a.smoke_patch)
        _write_json(pre / name / f'{ds.PLANS_NAME}.json', plans)
        # nnUNetv2_preprocess reads dataset.json from the preprocessed folder (plan_experiment
        # normally copies it there; we write the plans ourselves instead of planning).
        _write_json(pre / name / 'dataset.json', json.loads((_env('nnUNet_raw') / name / 'dataset.json').read_text()))


def cmd_splits(a):
    rec = _record(a.fold, a.base)
    _write_json(_env('nnUNet_preprocessed') / rec['lesion_dataset'] / 'splits_final.json', ds.splits_final(rec))


def cmd_train(a):
    _register_trainers()
    import torch
    from nnunetv2.run.run_training import run_training
    if a.resume and a.validation_only:
        raise SystemExit('--resume and --validation-only exclude each other')
    run_training(ds.dataset_name(a.fold, base=a.base), a.configuration, 0, a.trainer, ds.PLANS_NAME,
                 continue_training=a.resume, only_run_validation=a.validation_only, device=torch.device(a.device))


def cmd_predict(a):
    _register_trainers()
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    model_dir = (_env('nnUNet_results') / ds.dataset_name(a.fold, base=a.base) /
                 f'{a.trainer}__{ds.PLANS_NAME}__{a.configuration}')
    # The published inference settings: step 0.5, Gaussian weighting, mirroring TTA.
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True, device=torch.device(a.device),
                                allow_tqdm=True)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(0,), checkpoint_name=a.checkpoint)
    out = a.output or (a.heldout_dir / f'predictions_{Path(a.checkpoint).stem}')
    out.mkdir(parents=True, exist_ok=False)
    predictor.predict_from_files(str(a.heldout_dir / 'images'), str(out), save_probabilities=False,
                                 overwrite=False, num_processes_preprocessing=a.processes,
                                 num_processes_segmentation_export=a.processes)
    _write_json(out / 'provenance.json', {'fold': a.fold, 'model_dir': str(model_dir), 'checkpoint': a.checkpoint,
                                          'split_role': 'held_out', 'vendored_commit': ds.VENDORED_COMMIT})


def cmd_manifest(a):
    from methods.lesiontracer.livernorm import is_derived
    if is_derived(a.data_root):
        raise SystemExit(f'{a.data_root} is a derived model-input dataset; score against the original data '
                         '(its SUV gives SUVmax/TMTV in SUV units)')
    rec = json.loads((a.heldout_dir / 'manu_fold.json').read_text())
    records = ds.evaluation_manifest(rec, a.data_root, a.prediction_dir)
    missing = [r['prediction'] for r in records if not Path(r['prediction']).is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} predictions missing, e.g. {missing[0]}')
    _write_json(a.output, records)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add(name, fn, *, heldout=False, model=False):
        s = sub.add_parser(name)
        s.add_argument('--fold', type=int, required=True, choices=range(5))
        s.add_argument('--base', type=int, default=500, help='dataset id base (lesion = base+fold, organs = base+10+fold)')
        if heldout:
            s.add_argument('--heldout-dir', type=Path, required=True)
        if model:
            s.add_argument('--trainer', default='autoPET3_Trainer_MANU')
            s.add_argument('--configuration', default=ds.CONFIGURATION)
            s.add_argument('--device', default='cuda')
        s.set_defaults(fn=fn)
        return s

    s = add('prepare', cmd_prepare, heldout=True)
    s.add_argument('--splits', type=Path, required=True)
    s.add_argument('--data-root', type=Path, required=True)
    s.add_argument('--mode', choices=('symlink', 'copy'), default='symlink')
    s.add_argument('--limit', help='smoke only, JSON like {"train":2,"validation":1,"held_out":1}')
    s = add('plans', cmd_plans)
    s.add_argument('--smoke-patch', type=int, help='smoke only: add a 3d_fullres_smoke configuration')
    add('splits', cmd_splits)
    s = add('train', cmd_train, model=True)
    s.add_argument('--resume', action='store_true', help='continue from checkpoint_latest (nnU-Net --c)')
    s.add_argument('--validation-only', action='store_true',
                   help='only nnU-Net\'s inner-validation prediction with checkpoint_final (after an interrupted one)')
    s = add('predict', cmd_predict, heldout=True, model=True)
    s.add_argument('--checkpoint', default='checkpoint_final.pth')
    s.add_argument('--output', type=Path)
    s.add_argument('--processes', type=int, default=2)
    s = add('manifest', cmd_manifest, heldout=True)
    s.add_argument('--data-root', type=Path, required=True)
    s.add_argument('--prediction-dir', type=Path, required=True)
    s.add_argument('--output', type=Path, required=True)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
