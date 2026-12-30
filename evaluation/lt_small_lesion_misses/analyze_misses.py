"""Which reference lesions does LesionTracer (norm lane, folds 0+1) miss? See README.md (pre-declared outputs).

Usage (WSL, project root; needs numpy, nibabel, scipy, cc3d):
  ~/venvs/autopet3/bin/python evaluation/lt_small_lesion_misses/analyze_misses.py
Writes lesions_joined.csv and summary.md into this folder; refuses to overwrite them.
"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.segmentation_metrics import components  # noqa: E402  (the evaluator's own labelling)

HERE = Path(__file__).resolve().parent
RUN = ROOT / 'runs/lesiontracer/lt-e500es-livernorm-v1'
DATA = ROOT / 'data/autopet-v2-lymphoma'
REANALYSIS = ROOT / 'evaluation/lesion_reanalysis/reference_components.csv'
FOLDS, CKPTS = (0, 1), ('best', 'final')
OUT_CSV, OUT_MD = HERE / 'lesions_joined.csv', HERE / 'summary.md'


def cc3d_to_scipy(seg):
    """Map evaluator lesion id -> scipy component id; both are 18-connected labelings of the same mask."""
    lab_c, n_c = components(seg)
    lab_s, n_s = ndimage.label(seg, structure=ndimage.generate_binary_structure(3, 2))
    if n_c != n_s:
        raise ValueError(f'component counts differ: cc3d {n_c}, scipy {n_s}')
    fg = lab_c > 0
    pairs = np.unique(np.stack([lab_c[fg], lab_s[fg]]), axis=1)
    if pairs.shape[1] != n_c or len(set(pairs[0])) != n_c or len(set(pairs[1])) != n_c:
        raise ValueError('labelings are not a one-to-one relabelling')
    sizes = np.bincount(lab_s.ravel(), minlength=n_s + 1)
    return {int(c): (int(s), int(sizes[s])) for c, s in pairs.T}


def main():
    if OUT_CSV.exists() or OUT_MD.exists():
        sys.exit(f'{OUT_CSV.name} / {OUT_MD.name} exist; remove them or use a new folder')
    reana = {(r['case_id'], int(r['component'])): r for r in csv.DictReader(open(REANALYSIS))}
    found = defaultdict(dict)   # (case_id, cc3d id) -> {ckpt: found_C1}
    fold_of = {}
    for f in FOLDS:
        for c in CKPTS:
            for r in csv.DictReader(open(RUN / f'evaluation_f{f}_{c}' / 'reference_lesions.csv')):
                found[(r['case_id'], int(r['lesion']))][c] = int(r['found_C1'])
                fold_of[r['case_id']] = f
    rows = []
    for case in sorted(fold_of):
        seg = nib.load(DATA / case / 'SEG.nii.gz').get_fdata(dtype=np.float32) > 0.5
        mapping = cc3d_to_scipy(seg)
        key = case.replace('/', '_', 1)
        for cid, (sid, vox) in mapping.items():
            ra = reana[(key, sid)]
            if int(ra['voxels']) != vox:
                raise ValueError(f'{case} component {sid}: {vox} voxels here, {ra["voxels"]} in reanalysis')
            fd = found[(case, cid)]
            rows.append({'case_id': case, 'fold': fold_of[case], 'lesion': cid, 'component': sid, 'voxels': vox,
                         'ml': float(ra['ml']), 'size_bin': ra['size_bin'], 'category': ra['category'],
                         'suvmax': float(ra['suvmax']), 'contrast': float(ra['contrast']),
                         'gap_to_larger_mm': ra['gap_to_larger_mm'], 'single_slice': int(ra['extent_z']) == 1,
                         'found_best': fd['best'], 'found_final': fd['final']})
        print(f'{case[:16]}: {len(mapping)} components matched', flush=True)
    n_ref = len(found)
    if len(rows) != n_ref:
        raise ValueError(f'{len(rows)} joined rows, {n_ref} evaluator lesions')
    with open(OUT_CSV, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    write_summary(rows)


def recall(rs, c):
    return (sum(r[f'found_{c}'] for r in rs), len(rs))


def fmt(t):
    k, n = t
    return f'{100 * k / n:.1f} % ({k}/{n})' if n else '—'


def med(rs, k):
    v = [float(r[k]) for r in rs if r[k] not in ('', None)]
    return f'{st.median(v):.1f}' if v else '—'


def write_summary(rows):
    L = ['# Results: LesionTracer norm, folds 0+1 (59 exams), exploratory', '',
         f'{len(rows)} reference components joined one-to-one (cc3d ids ↔ scipy ids, voxel counts checked).', '',
         '## 1. Recall (C1) by size bin', '', '| size bin | n | best | final |', '|---|---|---|---|']
    for b in sorted({r['size_bin'] for r in rows}):
        rs = [r for r in rows if r['size_bin'] == b]
        L.append(f'| {b} | {len(rs)} | {fmt(recall(rs, "best"))} | {fmt(recall(rs, "final"))} |')
    L += ['', '## 1b. Recall (C1) by category', '', '| category | n | best | final |', '|---|---|---|---|']
    for g in sorted({r['category'] for r in rows}):
        rs = [r for r in rows if r['category'] == g]
        L.append(f'| {g} | {len(rs)} | {fmt(recall(rs, "best"))} | {fmt(recall(rs, "final"))} |')
    ge = [r for r in rows if r['ml'] >= 0.1]
    L += ['', '## 2. Pre-declared secondary figure: components ≥ 0.1 mL', '',
          f'- All components: best {fmt(recall(rows, "best"))}, final {fmt(recall(rows, "final"))}',
          f'- ≥ 0.1 mL: best {fmt(recall(ge, "best"))}, final {fmt(recall(ge, "final"))}', '']
    mid = [r for r in rows if 0.1 <= r['ml'] < 1.0]
    L += ['## 3. Components 0.1–1 mL: missed vs found (best checkpoint)', '',
          '| | n | median SUVmax | median contrast | single-slice | median gap to larger (mm) |', '|---|---|---|---|---|---|']
    for name, rs in (('found', [r for r in mid if r['found_best']]), ('missed', [r for r in mid if not r['found_best']])):
        ss = sum(r['single_slice'] for r in rs)
        L.append(f'| {name} | {len(rs)} | {med(rs, "suvmax")} | {med(rs, "contrast")} | '
                 f'{100 * ss / len(rs):.0f} % | {med(rs, "gap_to_larger_mm")} |' if rs else f'| {name} | 0 | | | | |')
    missed = [r for r in rows if not r['found_best']]
    L += ['', '## 4. Missed components (best checkpoint) by category and size', '',
          '| category | < 0.1 mL | 0.1–1 mL | ≥ 1 mL | total |', '|---|---|---|---|---|']
    for g in sorted({r['category'] for r in missed}):
        rs = [r for r in missed if r['category'] == g]
        a = sum(r['ml'] < 0.1 for r in rs); b = sum(0.1 <= r['ml'] < 1 for r in rs); c = sum(r['ml'] >= 1 for r in rs)
        L.append(f'| {g} | {a} | {b} | {c} | {len(rs)} |')
    L.append(f'| **all missed** | {sum(r["ml"] < 0.1 for r in missed)} | {sum(0.1 <= r["ml"] < 1 for r in missed)} | '
             f'{sum(r["ml"] >= 1 for r in missed)} | {len(missed)} |')
    OUT_MD.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
