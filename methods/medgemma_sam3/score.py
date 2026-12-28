"""Reference-aware oracle clicks and post-inference evaluation."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from methods.manu_unet.training_runtime import atomic_json, file_hash
from methods.promptable_click.core import center_click
from scripts.analysis_common import new_report
from scripts.evaluate_segmentation import evaluate, validate_entries
from scripts.segmentation_metrics import SIZE_BINS, components, size_bin
from .geometry import CT, PET, REFERENCE, same_grid


def reference_labels(pet, path):
    image = nib.load(path)
    if not same_grid(image, pet):
        raise ValueError(f'Reference does not share the native PET grid: {path}')
    return components(image.get_fdata(dtype=np.float32, caching='unchanged'))


def oracle_seeds(exam, reference):
    native, _ = reference_labels(exam.pet, reference)
    labels = exam.display(native)
    seeds = []
    for lesion, box in enumerate(ndimage.find_objects(labels), 1):
        volume = labels[box] == lesion
        slice_index = volume.sum(axis=(1, 2)).argmax()
        x, y = map(int, center_click(volume[slice_index]))
        seeds.append((box[0].start + int(slice_index), box[2].start + x, box[1].start + y))
    return seeds


def localization_metrics(entries, work):
    results = []
    for row in entries:
        path = work / 'localize' / row['case_id'] / 'prompts.json'
        localized = json.loads(path.read_text())
        pet = nib.load(row['pet'])
        labels, count = reference_labels(pet, row['reference'])
        voxel_ml = abs(np.linalg.det(pet.affine[:3, :3])) / 1000
        positives = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        # The native axis which varies with the display slice.
        axis = int(np.abs(np.asarray(localized['exam']['display_to_native'])[:3, 2]).argmax())
        transform = np.asarray(localized['exam']['display_to_native'])
        sampled: set[int] = set()
        clicked: set[int] = set()
        false_clicks = total_clicks = 0
        for record in localized['slices']:
            index = int(transform[axis, 2] * record['slice'] + transform[axis, 3])
            selection: list[int | slice] = [slice(None)] * 3
            selection[axis] = index
            sampled.update(int(n) for n in np.unique(labels[tuple(selection)]) if n)
            for prompt in record['prompts']:
                label = int(labels[tuple(prompt['native_voxel'])])
                total_clicks += 1
                if label:
                    clicked.add(label)
                else:
                    false_clicks += 1
        bins = {key: {'reference_lesions': 0, 'intersect_sampled_slice': 0, 'hit_by_click': 0}
                for key in SIZE_BINS}
        for lesion, voxels in enumerate(positives, 1):
            bucket = bins[size_bin(voxels * voxel_ml)]
            bucket['reference_lesions'] += 1
            bucket['intersect_sampled_slice'] += lesion in sampled
            bucket['hit_by_click'] += lesion in clicked
        results.append({'case_id': row['case_id'], 'prompts': total_clicks,
                        'false_positive_clicks': false_clicks, 'by_size': bins})
    return results


def score(work, stage, output):
    recipe = json.loads((work / 'recipe.json').read_text())
    status_path = work / stage / 'status.json'
    status = json.loads(status_path.read_text())
    if status['status'] != 'complete' or set(status['cases']) != set(recipe['cases']):
        raise ValueError('Only complete stages can be scored')
    root = Path(recipe['data_root'])
    rows = []
    for case_id, result in status['cases'].items():
        prediction = work / stage / case_id / 'SEG_pred.nii.gz'
        source = root / case_id
        hashes = {PET: file_hash(source / PET), CT: file_hash(source / CT)}
        ref_hash = file_hash(source / REFERENCE)
        if result['status'] != 'complete' or hashes != result['inputs']['sources']:
            raise ValueError(f'Incomplete case or changed PET/CT: {case_id}')
        if file_hash(prediction) != result['artifact_sha256']:
            raise ValueError(f'Changed prediction: {case_id}')
        if stage == 'oracle' and ref_hash != result['inputs']['reference_sha256']:
            raise ValueError(f'Changed oracle reference: {case_id}')
        if recipe['audited_hashes'] and ref_hash != recipe['audited_hashes'][case_id][REFERENCE]:
            raise ValueError(f'Changed audited reference: {case_id}')
        if stage == 'segment':
            prompts = work / 'localize' / case_id / 'prompts.json'
            if file_hash(prompts) != result['inputs']['localization_sha256']:
                raise ValueError(f'Changed localization: {case_id}')
        rows.append({'case_id': case_id, 'patient': case_id.split('/')[0],
                     'pet': str(source / PET), 'reference': str(source / REFERENCE), 'prediction': str(prediction)})
    entries = validate_entries(rows, Path.cwd())
    output = new_report(output, [root, work])
    atomic_json(output / 'evaluation-manifest.json', rows)
    if stage == 'segment':
        atomic_json(output / 'localization.json', localization_metrics(entries, work))
    evaluate(entries, output / 'segmentation', {
        'recipe': recipe, 'stage': stage, 'stage_status_sha256': file_hash(status_path),
        'evidence': 'exploratory' if recipe['role'] is None else recipe['role'],
    })
