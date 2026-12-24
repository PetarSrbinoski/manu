"""LesionTracer probability maps from a saved checkpoint (inference only, no training).

The training lanes save checkpoints and masks but no probabilities. This stage repeats the published
inference settings and keeps the lesion probability of every voxel on the native PET grid, as uint16 NIfTI
(value/65535). It lives here, not in methods/lesiontracer, so that the source used by running lanes is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import nibabel as nib
import numpy as np

from methods.lesiontracer import dataset as ds

SCALE = 65535


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def save_probability(prob_zyx: np.ndarray, reference: nib.Nifti1Image, path: Path) -> None:
    """Write a (z, y, x) nnU-Net probability array on the grid of `reference` (a native x, y, z NIfTI)."""
    prob = np.asarray(prob_zyx).transpose(2, 1, 0)
    if prob.shape != reference.shape:
        raise ValueError(f'probability shape {prob.shape} differs from the PET grid {reference.shape}')
    if not np.isfinite(prob).all() or prob.min() < -1e-4 or prob.max() > 1 + 1e-4:
        raise ValueError('probabilities must be finite and within [0, 1]')
    img = nib.Nifti1Image(np.rint(np.clip(prob, 0, 1) * SCALE).astype(np.uint16), reference.affine)
    img.header.set_slope_inter(1 / SCALE, 0)
    tmp = path.with_name('tmp_' + path.name)
    nib.save(img, tmp)
    os.replace(tmp, path)


def make_predictor(model_dir: Path, checkpoint: str, device: str):
    from methods.lesiontracer.run import _register_trainers
    _register_trainers()
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    # Same settings as methods/lesiontracer/run.py cmd_predict.
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True, device=torch.device(device), allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(model_dir), use_folds=(0,), checkpoint_name=checkpoint)
    return predictor


def predict(cases: list[dict], data_root: Path, out: Path, model_dir: Path, checkpoint: str, meta: dict,
            device: str = 'cuda', predictor_factory=make_predictor) -> dict:
    """One examination at a time; finished examinations are kept, so an interrupted job can be resubmitted."""
    out.mkdir(parents=True, exist_ok=True)
    identity = {**meta, 'checkpoint': checkpoint,
                'checkpoint_sha256': sha256(Path(model_dir) / 'fold_0' / checkpoint)}
    record = out / 'provenance.json'
    if record.exists():
        if json.loads(record.read_text())['identity'] != identity:
            raise SystemExit(f'{out} was made with other settings or another checkpoint; use a new directory')
    else:
        record.write_text(json.dumps({'identity': identity}, indent=2))
    predictor, mismatch = None, {}
    for case in cases:
        final, info = out / f"{case['id']}.nii.gz", out / f"{case['id']}.json"
        if final.is_file() and info.is_file():
            mismatch[case['id']] = json.loads(info.read_text())['voxels_differing_from_nnunet_mask']
            continue
        predictor = predictor or predictor_factory(model_dir, checkpoint, device)
        exam = Path(data_root) / case['patient'] / case['exam']
        work = out / f"work_{case['id']}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        predictor.predict_from_files([[str(exam / ds.SOURCE['ct']), str(exam / ds.SOURCE['pet'])]],
                                     [str(work / case['id'])], save_probabilities=True, overwrite=True,
                                     num_processes_preprocessing=1, num_processes_segmentation_export=1)
        with np.load(work / f"{case['id']}.npz") as z:
            save_probability(z['probabilities'][1], nib.load(exam / ds.SOURCE['pet']), final)
        # The map must reproduce nnU-Net's own mask at 0.5; otherwise the grid or class order is wrong.
        mask = np.asarray(nib.load(work / f"{case['id']}.nii.gz").dataobj) > 0
        differing = int((mask != (np.asarray(nib.load(final).dataobj) > 0.5)).sum())
        if differing > max(10, 0.001 * mask.sum()):
            raise RuntimeError(f"{case['id']}: map and nnU-Net mask differ in {differing} voxels")
        mismatch[case['id']] = differing
        info.write_text(json.dumps({'voxels_differing_from_nnunet_mask': differing}))
        shutil.rmtree(work)
        print(f"probabilities {case['id']} ({len(mismatch)}/{len(cases)})", flush=True)
    return mismatch
