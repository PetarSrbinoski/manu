"""Lesion candidates from a LesionTracer probability map, with features and reference labels.

* core  : a connected component of p > 0.5. All cores together are exactly LesionTracer's own mask.
* extra : a component of p > t_low without any voxel above 0.5, i.e. uptake LesionTracer considered but rejected.

Keeping all cores and no extras is the baseline. A judge may drop cores and add extras. Candidates never touch
each other, so the metrics of any selection follow from this table and equal scripts/segmentation_metrics.py.

SUV features always come from the original SUV. The reference mask only fills the LABEL columns, never a feature.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from methods.lesiontracer.dataset import ORGANS, SOURCE, organ_label_path
from methods.lesiontracer.livernorm import liver_reference
from scripts import segmentation_metrics as segm

ORGAN_NAMES = [o for o in ORGANS if o != 'background']
DISTANCE_ORGANS = ('brain', 'heart', 'kidneys', 'urinary_bladder', 'liver')
FAR_MM = 500.0          # distance used when an organ is outside the field of view
FEATURES = (['log_volume_ml', 'suvmax', 'suvmean', 'suvmax_liver', 'suvmean_liver', 'prob_max', 'prob_mean',
             'z_fraction', 'extent_mm'] + [f'in_{o}' for o in ORGAN_NAMES] + [f'mm_{o}' for o in DISTANCE_ORGANS])
LABELS = ['y', 'tp_voxels', 'reference_ids']


def load(path: Path) -> nib.Nifti1Image:
    return nib.as_closest_canonical(nib.load(path))     # axes: x to the right, y to anterior, z to superior


def load_exam(case: dict, data_root: Path, prob_path: Path, organ_path: Path | None = None) -> dict:
    exam = Path(data_root) / case['patient'] / case['exam']
    imgs = {'pet': load(exam / SOURCE['pet']), 'ct': load(exam / SOURCE['ct']), 'seg': load(exam / SOURCE['seg']),
            'prob': load(prob_path), 'organ': load(organ_path or organ_label_path(case['patient'], case['exam']))}
    for name, img in imgs.items():
        if img.shape != imgs['pet'].shape or not np.allclose(img.affine, imgs['pet'].affine, atol=1e-2):
            raise ValueError(f"{case['id']}: {name} is not on the PET grid")
    out = {k: np.asarray(v.dataobj, dtype=np.float32) for k, v in imgs.items() if k in ('pet', 'ct', 'prob')}
    out['seg'] = np.asarray(imgs['seg'].dataobj) > 0
    out['organ'] = np.rint(np.asarray(imgs['organ'].dataobj)).astype(np.uint8)
    out['spacing'] = np.array(imgs['pet'].header.get_zooms()[:3], float)
    out['affine'] = imgs['pet'].affine
    out['voxel_ml'] = float(np.prod(out['spacing']) / 1000)
    return out


def find(prob: np.ndarray, t_low: float, voxel_ml: float, min_extra_ml: float = 0.1) -> tuple[np.ndarray, list[str]]:
    """Candidate labels 1..n and their kinds. Small cores are kept so that the baseline stays exact."""
    if not 0 < t_low <= 0.5:
        raise ValueError('t_low must be in (0, 0.5]')
    core, n_core = segm.components(prob > 0.5)
    labels, kinds = np.asarray(core).astype(np.int32), ['core'] * n_core
    if t_low < 0.5:
        low, n_low = segm.components(prob > t_low)
        size = np.bincount(low.ravel(), minlength=n_low + 1)
        has_core = np.bincount(low[labels > 0], minlength=n_low + 1) > 0
        keep = ~has_core & (size * voxel_ml >= min_extra_ml)
        keep[0] = False
        renumber = np.zeros(n_low + 1, np.int32)
        renumber[keep] = n_core + 1 + np.arange(keep.sum())
        labels = labels + renumber[low]
        kinds += ['extra'] * int(keep.sum())
    return labels, kinds


def _organ_trees(organ: np.ndarray, spacing: np.ndarray) -> dict:
    trees = {}
    for name in DISTANCE_ORGANS:
        mask = organ == ORGANS[name]
        if mask.any():
            box = ndimage.find_objects(mask.astype(np.uint8))[0]
            sub = np.pad(mask[box], 1)
            surface = np.argwhere(sub & ~ndimage.binary_erosion(sub)) - 1 + [s.start for s in box]
            trees[name] = cKDTree(surface * spacing)
    return trees


def describe(case: dict, exam: dict, labels: np.ndarray, kinds: list[str]) -> tuple[list[dict], dict]:
    """Feature rows, plus the examination record needed to score any selection of candidates."""
    pet, prob, organ, sp = exam['pet'], exam['prob'], exam['organ'], exam['spacing']
    liver = liver_reference(pet, organ)['liver_median_suv']
    reference, n_ref = segm.components(exam['seg'])
    trees = _organ_trees(organ, sp)
    body = np.flatnonzero((exam['ct'] > -300).any(axis=(0, 1)))
    z0, z1 = (int(body[0]), int(body[-1])) if len(body) else (0, pet.shape[2] - 1)
    rows = []
    for i, box in enumerate(ndimage.find_objects(labels, max_label=len(kinds)), start=1):
        inside = labels[box] == i
        voxels = np.argwhere(inside) + [s.start for s in box]
        suv, p, org, ref = (a[box][inside] for a in (pet, prob, organ, reference))
        mm = voxels[:: max(1, len(voxels) // 2000)] * sp
        hit = np.unique(ref[ref > 0]).tolist()
        row = {'candidate_id': f"{case['id']}:{i}", 'case': case['id'], 'patient': case['patient'], 'label': i,
               'kind': kinds[i - 1], 'voxels': len(voxels), 'volume_ml': len(voxels) * exam['voxel_ml'],
               'log_volume_ml': float(np.log10(len(voxels) * exam['voxel_ml'])),
               'suvmax': float(suv.max()), 'suvmean': float(suv.mean()),
               'suvmax_liver': float(suv.max() / liver), 'suvmean_liver': float(suv.mean() / liver),
               'prob_max': float(p.max()), 'prob_mean': float(p.mean()),
               'z_fraction': float((voxels[:, 2].mean() - z0) / max(1, z1 - z0)),
               'extent_mm': float(np.linalg.norm((np.ptp(voxels, axis=0) + 1) * sp)),
               'hot': '/'.join(map(str, voxels[int(np.argmax(suv))]))}
        row.update({f'in_{o}': float((org == ORGANS[o]).mean()) for o in ORGAN_NAMES})
        row.update({f'mm_{o}': float(min(FAR_MM, trees[o].query(mm)[0].min())) if o in trees else FAR_MM
                    for o in DISTANCE_ORGANS})
        row.update({'y': int(bool(hit)), 'tp_voxels': int((ref > 0).sum()), 'reference_ids': '/'.join(map(str, hit))})
        rows.append(row)
    sizes = np.bincount(reference.ravel(), minlength=n_ref + 1)[1:]
    record = {'case': case['id'], 'patient': case['patient'], 'exam': case['exam'], 'voxel_ml': exam['voxel_ml'],
              'liver_median_suv': liver, 'reference_voxels': int(sizes.sum()),
              'reference_lesion_ml': [float(s * exam['voxel_ml']) for s in sizes]}
    return rows, record


def sweep(prob: np.ndarray, seg: np.ndarray, voxel_ml: float, thresholds, floor_ml: float = 0.1,
          min_extra_ml: float = 0.1) -> list[dict]:
    """What a perfect judge could reach at each t_low: lesions reachable, and false volume it must remove."""
    reference, n = segm.components(seg)
    big = np.bincount(reference.ravel(), minlength=n + 1)[1:] * voxel_ml >= floor_ml
    out = []
    for t in thresholds:
        labels, kinds = find(prob, t, voxel_ml, min_extra_ml)
        found = np.zeros(n + 1, bool)
        found[np.unique(reference[labels > 0])] = True
        true = np.zeros(len(kinds) + 1, bool)
        true[np.unique(labels[seg])] = True
        sizes = np.bincount(labels.ravel(), minlength=len(kinds) + 1) * voxel_ml
        out.append({'t_low': t, 'candidates': len(kinds), 'extras': kinds.count('extra'),
                    'false_candidates': int((~true[1:]).sum()), 'false_ml': float(sizes[1:][~true[1:]].sum()),
                    'reference_lesions': int(big.sum()), 'reachable_lesions': int((found[1:] & big).sum())})
    return out
