"""Liver-referenced SUV: the "with preprocessing" input of the LesionTracer with/without comparison.

For every examination, PET input = SUV / (median SUV in the eroded liver of that examination). The liver
mask is the shipped TotalSegmentator label (value 3) that LesionTracer already uses for its organ head; it
lies on the native PET grid. The reference lesion mask (SEG) is never read for the normalization.

* Per examination, nothing fitted across patients: no fold leakage, one derived copy serves all folds.
* A scalar per examination: lesion shape, edges and lesion-to-background contrast are unchanged.
* CTres and SEG are copied byte-identically; SUV.nii.gz becomes float32 liver-relative values.

The derived dataset is a model input only. Its root carries ``DERIVED_DATASET.json`` and
``liver_reference.csv``; scoring (SUVmax, TMTV) must read the original SUV, and ``run.py manifest``
refuses a derived data root. Decision record: answers/47 and answers/49.

    python -m methods.lesiontracer.livernorm --data-root data/autopet-v2-lymphoma \\
        --output ~/data/autopet-v2-lymphoma-livernorm --workers 8
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from methods.lesiontracer.dataset import ORGAN_LABELS, ORGANS, SOURCE, organ_label_path

MARKER = 'DERIVED_DATASET.json'


@dataclass(frozen=True)
class Rule:
    liver_label: int = ORGANS['liver']
    erosion_iterations: int = 2   # voxels removed from the liver boundary (partial volume, mask edge)
    min_voxels: int = 5000        # after erosion; a real liver here has ~90k-140k voxels (~12.4 uL each)
    flag_low: float = 1.0         # outside [flag_low, flag_high] SUV: recorded as a flag for review, not an error
    flag_high: float = 3.5


def liver_reference(suv: np.ndarray, organ: np.ndarray, rule: Rule = Rule()) -> dict:
    """Median SUV (and spread) in the eroded liver. Raises if the liver is missing or too small."""
    from scipy.ndimage import binary_erosion
    if suv.shape != organ.shape:
        raise ValueError(f'SUV {suv.shape} and organ mask {organ.shape} differ')
    liver = organ == rule.liver_label
    if rule.erosion_iterations:
        liver = binary_erosion(liver, iterations=rule.erosion_iterations)
    n = int(liver.sum())
    if n < rule.min_voxels:
        raise ValueError(f'eroded liver has {n} voxels (< {rule.min_voxels})')
    values = suv[liver]
    median = float(np.median(values))
    if not median > 0:
        raise ValueError(f'liver median SUV {median} is not positive')
    p25, p75, p95 = (float(v) for v in np.percentile(values, (25, 75, 95)))
    return {'liver_median_suv': median, 'liver_voxels': n, 'liver_p25': p25, 'liver_p75': p75, 'liver_p95': p95,
            'flag': not (rule.flag_low <= median <= rule.flag_high)}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def normalize_exam(exam: Path, out_exam: Path, organ_path: Path, rule: Rule = Rule()) -> dict:
    import nibabel as nib
    suv_img, organ_img = nib.load(exam / SOURCE['pet']), nib.load(organ_path)
    if not np.allclose(suv_img.affine, organ_img.affine, atol=1e-3):
        raise ValueError(f'{exam}: organ mask is not on the PET grid')
    suv = np.asarray(suv_img.dataobj, dtype=np.float64)
    ref = liver_reference(suv, np.asarray(organ_img.dataobj), rule)
    out_exam.mkdir(parents=True, exist_ok=False)
    header = suv_img.header.copy()
    header.set_data_dtype(np.float32)
    out = nib.Nifti1Image((suv / ref['liver_median_suv']).astype(np.float32), suv_img.affine, header)
    out.header.set_slope_inter(1.0, 0.0)
    nib.save(out, out_exam / SOURCE['pet'])
    for key in ('ct', 'seg'):
        shutil.copy2(exam / SOURCE[key], out_exam / SOURCE[key])
    return {'patient': exam.parent.name, 'exam': exam.name, **ref,
            'source_suv_sha256': _sha256(exam / SOURCE['pet'])}


def _job(args):
    return normalize_exam(*args)


def find_exams(data_root: Path) -> list[Path]:
    return sorted(p.parent for p in Path(data_root).glob(f"PETCT_*/*/{SOURCE['pet']}"))


def build(data_root: Path, output: Path, organ_root: Path = ORGAN_LABELS, rule: Rule = Rule(),
          limit: int | None = None, workers: int = 1, only: list[str] | None = None) -> list[dict]:
    data_root, output = Path(data_root), Path(output)
    if (data_root / MARKER).exists():
        raise SystemExit(f'{data_root} is itself a derived dataset')
    if output.exists():
        raise SystemExit(f'refusing to write into existing {output}')
    exams = find_exams(data_root)
    if only:
        wanted = set(only)
        exams = [e for e in exams if f'{e.parent.name}/{e.name}' in wanted]
        if len(exams) != len(wanted):
            raise SystemExit(f'{len(wanted) - len(exams)} requested examinations not found under {data_root}')
    exams = exams[:limit] if limit else exams
    if not exams:
        raise SystemExit(f'no examinations under {data_root}')
    jobs = [(e, output / e.parent.name / e.name, organ_label_path(e.parent.name, e.name, organ_root), rule)
            for e in exams]
    missing = [str(j[2]) for j in jobs if not j[2].is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} organ masks missing, e.g. {missing[0]}')
    output.mkdir(parents=True)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(_job, jobs))
    else:
        rows = [_job(j) for j in jobs]
    with open(output / 'liver_reference.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (output / MARKER).write_text(json.dumps({
        'kind': 'liver-referenced SUV (model input only; score with the original SUV)',
        'source': str(data_root.resolve()), 'examinations': len(rows), 'rule': asdict(rule),
        'organ_labels': str(Path(organ_root).resolve()), 'code_sha256': _sha256(Path(__file__)),
        'subset': sorted(only) if only else None, 'limit': limit,
        'flagged': [f"{r['patient']}/{r['exam']}" for r in rows if r['flag']]}, indent=2))
    return rows


def is_derived(data_root: Path) -> bool:
    return (Path(data_root) / MARKER).exists()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='new directory; never overwritten')
    p.add_argument('--organ-root', type=Path, default=ORGAN_LABELS)
    p.add_argument('--limit', type=int, help='smoke only: first N examinations')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--only', nargs='+', metavar='PATIENT/EXAM', help='smoke only: these examinations')
    a = p.parse_args(argv)
    rows = build(a.data_root, a.output, a.organ_root, limit=a.limit, workers=a.workers, only=a.only)
    meds = np.array([r['liver_median_suv'] for r in rows])
    print(f'{len(rows)} examinations -> {a.output}; liver median SUV {np.median(meds):.2f} '
          f'[{meds.min():.2f}, {meds.max():.2f}], flagged {sum(r["flag"] for r in rows)}')


if __name__ == '__main__':
    main()
