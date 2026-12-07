"""Production deterministic preprocessing for RQ-U2; CPU only, no inference."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch
from monai.data import MetaTensor
from monai.transforms import Orientationd, Spacingd
from monai.transforms.utils import allow_missing_keys_mode

import config
from methods.manu_unet.training_data import build_transforms
from methods.manu_unet.training_runtime import atomic_json, file_hash
from scripts.analyze_reference_lesions import ROOT, resources, stage_record, verify_stage


def spatial_mapping(labels, affine, transforms):
    """Replay the actual production Orientationd/Spacingd on native component IDs."""
    if labels.max() > 2**24:
        raise ValueError('Native IDs cannot be represented exactly in production float32')
    data = {'GT': MetaTensor(torch.as_tensor(labels.astype(np.float32)[None]), affine=affine)}
    spatial = [t for t in transforms.transforms if isinstance(t, (Orientationd, Spacingd))]
    if len(spatial) != 2 or not isinstance(spatial[0], Orientationd) or not isinstance(spatial[1], Spacingd):
        raise ValueError('Production spatial transform chain changed; review protocol')
    for transform in spatial:
        with allow_missing_keys_mode(transform):
            data = transform(data)
    return data['GT']


def preprocess(paths, labels):
    transforms = build_transforms(labels=True, concatenate=False)
    production = transforms(dict(zip(('CT', 'PT', 'GT'), map(str, paths))))
    target = production['GT']
    if target.device.type != 'cpu':
        raise ValueError('Study must stay on CPU')
    binary = target[0].cpu().numpy().copy()
    affine = target.affine.cpu().numpy().copy()
    shapes = {k: list(v.shape) for k, v in production.items()}
    affines = {k: v.affine.cpu().numpy().tolist() for k, v in production.items()}
    for value in production.values():
        if value.shape != target.shape or not np.allclose(value.affine, target.affine, atol=1e-4, rtol=0):
            raise ValueError('Production modalities lost alignment')
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite production output')
    if not np.isin(binary, (0, 1)).all():
        raise ValueError('Production target is not binary')
    # Free continuous CT/PET volumes before mapping the tagged mask.
    del production, target, value
    native = nib.load(paths[2])
    tagged = spatial_mapping(labels, native.affine, transforms)
    tags = tagged[0].cpu().numpy()
    if (tags.shape != binary.shape or not np.allclose(tagged.affine, affine, atol=1e-4, rtol=0)
            or not np.array_equal(tags > 0, binary > 0)
            or not np.equal(tags, np.rint(tags)).all()):
        raise ValueError('Tagged mapping differs from production foreground or target grid')
    parameters = {'loading_dtype': 'float32', 'channel_first': True,
                  'ct_clip_HU': list(config.CT_CLIP_HU), 'ct_output_range': [0, 1],
                  'orientation': 'RAS', 'pixdim_mm': list(config.SPACING_MM),
                  'mode': ['bilinear', 'bilinear', 'nearest'],
                  'production_transforms': [type(t).__module__ + '.' + type(t).__name__ for t in transforms.transforms],
                  'spacing_dictionary_parameters': {key: repr(value) for key, value in vars(transforms.transforms[-1]).items()
                                                     if key != 'spacing_transform'},
                  'spacing_array_parameters': {key: repr(value) for key, value in vars(transforms.transforms[-1].spacing_transform).items()
                                                if key != 'sp_resample'},
                  'random_augmentation': False, 'patch_extraction': False,
                  'network_downsampling': False, 'foreground_crop': False}
    return tags.astype(np.uint32), binary.astype(np.uint8), affine, shapes, affines, parameters


def run(output, threads=4):
    started = time.perf_counter()
    if importlib.metadata.version('monai') != '1.5.1':
        raise ValueError('Protocol requires current specified MONAI 1.5.1 preprocessing')
    if tuple(config.SPACING_MM) != (2., 2., 2.) or tuple(config.CT_CLIP_HU) != (-154, 325):
        raise ValueError('Production deterministic settings differ from approved protocol')
    if (output / 'resampling.json').exists():
        raise ValueError('Resampling stage exists; use a fresh run')
    torch.set_num_threads(threads)
    native = verify_stage(output, 'native')
    scope = native.get('cohort_scope', 'smoke')
    if (scope not in ('smoke', 'full') or len(native['selected_patients']) != (144 if scope == 'full' else 5)
            or (scope == 'full' and len(native['cases']) != 145)):
        raise ValueError('Recorded scope does not match approved cohort counts')
    record = stage_record('resampling', cohort_scope=scope, status='running', native_manifest_sha256=file_hash(output / 'native.json'),
                          cpu_threads=threads, cases=[])
    atomic_json(output / 'resampling.json', record)
    for index, case in enumerate(native['cases']):
        case_start = time.perf_counter()
        paths = list(map(Path, case['paths']))
        if [file_hash(p) for p in paths] != case['input_sha256']:
            raise ValueError('Native input identities changed')
        with np.load(output / case['native_artifact'], allow_pickle=False) as archive:
            labels = archive['labels']
            if not np.array_equal(archive['affine'], np.asarray(case['native_affine'])):
                raise ValueError('Native intermediate affine mismatch')
        if not np.array_equal(labels > 0, np.asarray(nib.load(paths[2]).dataobj) > 0):
            raise ValueError('Native tagged foreground mismatch')
        tags, binary, affine, shapes, affines, parameters = preprocess(paths, labels)
        filename = f'target-{index:03d}.npz'
        np.savez_compressed(output / filename, tags=tags, binary=binary, affine=affine)
        if [file_hash(p) for p in paths] != case['input_sha256']:
            raise ValueError('Inputs changed during resampling')
        record['cases'].append({'case_id': case['case_id'], 'artifact': filename,
                                'target_shapes': shapes, 'target_affines': affines,
                                'resolved_parameters': parameters, 'seconds': time.perf_counter() - case_start,
                                'foreground_exact_agreement': True})
        print(f'Resampling {index + 1}/{len(native["cases"])}: shape={binary.shape}; '
              f'foreground QC passed; {time.perf_counter() - case_start:.1f}s', flush=True)
        del labels, tags, binary
        atomic_json(output / 'resampling.json', record)
    record.update(status='complete', resources=resources(started, output),
                  artifacts={c['artifact']: file_hash(output / c['artifact']) for c in record['cases']})
    atomic_json(output / 'resampling.json', record)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != (ROOT / 'runs/analysis/reference-lesion-analysis').resolve() or args.threads < 1:
        parser.error('Use the study run directory and positive CPU thread count')
    run(output, args.threads)


if __name__ == '__main__':
    main()
