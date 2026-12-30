"""CPU-only reanalysis of reference lesion components and of saved predictions.

Approved 2026-12-16 (answers/45, Prompt 5). Reads data and saved predictions read-only; writes only into
this folder. Nothing is trained and no prediction is changed.

Per examination it computes:
  1. every 18-connected reference component on the native PET grid: size, extent, SUV/CT statistics,
     local contrast, distance to the nearest larger lesion, 6/26-connectivity behaviour;
  2. what MANU's preprocessing does to it: nearest-neighbour label resampling to 2 mm (and 4 mm),
     bilinear SUV resampling, and the round trip back to the native grid (a perfect 2 mm prediction);
  3. detection of reference components by the saved out-of-fold predictions of A (Microsoft 192^3,
     10 epochs) and B (MANU 64^3, early-stopped), with the original unfloored definition plus size
     floors, grouped lesions and per-examination recall;
  4. simple image statistics for the harmonization audit.

Usage (Windows venv, project root):
  .venv/Scripts/python.exe evaluation/lesion_reanalysis/reanalyze_lesions.py --workers 6
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'data/autopet-v2-lymphoma'
A_PRED = ROOT / 'experiments/unet_10ep/work/results/predictions'
B_RUN = Path(os.environ.get('MANU_B_RUN', r'\\wsl$\Ubuntu\home\eva25\manu-runs\full-training'))
CASES_A = Path(os.environ.get('MANU_A_CASES', r'\\wsl$\Ubuntu\home\eva25\data\lymphoma-baseline\cases.json'))

SIZE_FLOORS_ML = (0.0, 0.1, 0.5, 1.0)   # 0.0 = original definition (every component counts)
NEAR_MM = 6.0                            # "adjacent" gap threshold (about 2 PET voxels in-plane, 2 slices in z)
CROP_MARGIN = 12                         # voxels around a component for local computations
DEVICE = os.environ.get('MANU_RESAMPLE_DEVICE', 'cpu')   # 'cuda' approved 2026-12-16 for resampling only
CASES_DIR = Path(os.environ.get('MANU_CASES_DIR', Path(__file__).resolve().parent / 'cases'))


def structure(conn):
    from scipy import ndimage
    return ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[conn])


def label(mask, conn=18):
    from scipy import ndimage
    return ndimage.label(mask, structure=structure(conn))


def resample_to(arr, affine, mm, mode):
    import torch
    from monai.data import MetaTensor
    from monai.transforms import Orientation, Spacing
    t = MetaTensor(torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[None], affine=torch.as_tensor(affine)).to(DEVICE)
    t = Orientation(axcodes='RAS', labels=(('L', 'R'), ('P', 'A'), ('I', 'S')))(t)   # as training_data.build_transforms
    return Spacing(pixdim=(mm, mm, mm), mode=mode)(t)


def back_to_native(t, affine, shape, mode):
    import torch
    from monai.transforms import SpatialResample
    r = SpatialResample(mode=mode)(t, dst_affine=torch.as_tensor(affine), spatial_size=shape)
    return r[0].cpu().numpy()


def find_one(paths, what):
    paths = list(paths)
    if len(paths) != 1:
        raise FileNotFoundError(f'{what}: expected one file, found {len(paths)}')
    return paths[0]


def component_table(seg, suv, ct, spacing, voxel_ml):
    from scipy import ndimage
    lab, n = label(seg, 18)
    if n == 0:
        return lab, n, []
    idx = np.arange(1, n + 1)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    suvmax = ndimage.maximum(suv, lab, idx)
    suvmean = ndimage.mean(suv, lab, idx)
    ctmean = ndimage.mean(ct, lab, idx)
    com = ndimage.center_of_mass(seg, lab, idx)
    boxes = ndimage.find_objects(lab)
    # Connectivity variants and grouping on the bounding box of all lesions (+2 voxels) to bound memory.
    nz = np.nonzero(seg.any(axis=(1, 2)))[0], np.nonzero(seg.any(axis=(0, 2)))[0], np.nonzero(seg.any(axis=(0, 1)))[0]
    box = tuple(slice(max(a[0] - 2, 0), a[-1] + 3) for a in nz)
    sb, lb = seg[box], lab[box]
    lab26, _ = label(sb, 26)
    lab6, _ = label(sb, 6)
    to26 = ndimage.maximum(lab26, lb, idx).astype(int)
    members26 = np.bincount(to26)
    # Grouped lesions: components whose gap is <= 1 voxel (dilate by one 26-step, then label).
    grouped, _ = label(ndimage.binary_dilation(sb, structure=structure(26)), 26)
    to_group = ndimage.maximum(grouped, lb, idx).astype(int)
    del lab26, grouped
    large = sizes * voxel_ml >= 1.0
    rows = []
    for k in range(n):
        sl = boxes[k]
        lo = [max(s.start - CROP_MARGIN, 0) for s in sl]
        hi = [min(s.stop + CROP_MARGIN, d) for s, d in zip(sl, lab.shape)]
        crop = tuple(slice(a, b) for a, b in zip(lo, hi))
        lc = lab[crop]
        me = lc == k + 1
        others = (lc > 0) & ~me
        larger = np.isin(lc, idx[large & (idx != k + 1)]) if large.any() else np.zeros_like(me)

        def gap_mm(target):
            if not target.any():
                return None   # nothing within the crop margin
            d = ndimage.distance_transform_edt(~target, sampling=spacing)
            return float(d[me].min())
        shell = ndimage.binary_dilation(me, structure(26), iterations=3) & ~ndimage.binary_dilation(me, structure(26)) & ~(lc > 0)
        bg = float(np.median(suv[crop][shell])) if shell.any() else float('nan')
        ext = [s.stop - s.start for s in sl]
        rows.append({
            'component': k + 1, 'voxels': int(sizes[k]), 'ml': float(sizes[k] * voxel_ml),
            'extent_x': ext[0], 'extent_y': ext[1], 'extent_z': ext[2],
            'suvmax': float(suvmax[k]), 'suvmean': float(suvmean[k]), 'ct_mean_hu': float(ctmean[k]),
            'bg_suv_median': bg, 'contrast': float(suvmax[k] / bg) if bg and bg > 0 else float('nan'),
            'gap_to_any_other_mm': gap_mm(others), 'gap_to_larger_mm': gap_mm(larger),
            'joins_under_26': bool(members26[to26[k]] > 1), 'group': int(to_group[k]),
            'splits_under_6': int(len(np.unique(lab6[tuple(slice(a.start - b.start, a.stop - b.start) for a, b in zip(sl, box))][me[tuple(slice(a.start - c, a.stop - c) for a, c in zip(sl, lo))]]))),
            'com_x': float(com[k][0]), 'com_y': float(com[k][1]), 'com_z': float(com[k][2]),
            'z_frac': float(com[k][2] / max(seg.shape[2] - 1, 1)),
        })
    return lab, n, rows


def resampling_effects(lab, n, seg, suv, affine, shape, rows):
    """Nearest label resampling as in training, bilinear SUV, and the oracle round trip."""
    out = {}
    for mm in (2.0, 4.0):
        ids = resample_to(lab, affine, mm, 'nearest')
        sv = resample_to(suv, affine, mm, 'bilinear')
        a = ids[0].cpu().numpy().astype(np.int32)
        s = sv[0].cpu().numpy()
        del sv
        cnt = np.bincount(a.ravel(), minlength=n + 1)
        from scipy import ndimage
        mx = ndimage.maximum(s, a, np.arange(1, n + 1)) if n else []
        tag = f'{int(mm)}mm'
        for r in rows:
            k = r['component']
            r[f'vox_{tag}'] = int(cnt[k])
            r[f'suvmax_ratio_{tag}'] = float(mx[k - 1] / r['suvmax']) if cnt[k] and r['suvmax'] > 0 else None
        # Oracle: the reference itself at mm, restored with MANU's inversion (bilinear, then > 0.5).
        restored = back_to_native(ids.gt(0).float(), affine, shape, 'bilinear') > 0.5
        inter = int(np.logical_and(restored, seg).sum())
        out[f'oracle_dice_{tag}'] = 2 * inter / (int(restored.sum()) + int(seg.sum()))
        hit = np.bincount(lab[restored].ravel(), minlength=n + 1)
        for r in rows:
            r[f'oracle_found_{tag}'] = bool(hit[r['component']] > 0)
        rl, rn = label(restored, 18)
        out[f'oracle_components_{tag}'] = int(rn)
        out[f'shape_{tag}'] = list(a.shape)
    return out


def detection(lab, n, rows, pred, voxel_ml, name):
    plab, pn = label(pred > 0, 18)
    hit = np.bincount(lab[plab > 0].ravel(), minlength=n + 1)
    psize = np.bincount(plab.ravel(), minlength=pn + 1)
    ptp = np.bincount(plab[lab > 0].ravel(), minlength=pn + 1)
    for r in rows:
        r[f'found_{name}'] = bool(hit[r['component']] > 0)
    res = {f'{name}_pred_components': int(pn)}
    for f in SIZE_FLOORS_ML:
        keep = (psize[1:] * voxel_ml >= f) if f else np.ones(pn, bool)
        res[f'{name}_pred_TP_floor{f}'] = int((keep & (ptp[1:] > 0)).sum())
        res[f'{name}_pred_FP_floor{f}'] = int((keep & (ptp[1:] == 0)).sum())
    inter = int(np.logical_and(pred > 0, lab > 0).sum())
    res[f'{name}_dice'] = 2 * inter / (int((pred > 0).sum()) + int((lab > 0).sum()))
    return res


def image_stats(suv, ct):
    from scipy import ndimage
    body = ct > -500
    sub = slice(None, None, 10)
    c = ct[:, :, sub].astype(np.float32)
    soft = (c > -100) & (c < 100)
    resid = c - ndimage.uniform_filter(c, size=(3, 3, 1))
    return {'body_fraction': float(body.mean()), 'suv_body_median': float(np.median(suv[body])),
            'suv_body_p99': float(np.percentile(suv[body], 99)),
            'ct_soft_noise_hu': float(np.std(resid[soft])) if soft.any() else None,
            'ct_body_median_hu': float(np.median(ct[body]))}


def process(case):
    import nibabel as nib
    cache = CASES_DIR / f"{case['case_id']}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    folder = DATA / case['patient'] / case['exam']
    suv_img = nib.load(folder / 'SUV.nii.gz')
    suv = np.asarray(suv_img.dataobj, dtype=np.float32)
    seg = np.asarray(nib.load(folder / 'SEG.nii.gz').dataobj) > 0
    ct = np.asarray(nib.load(folder / 'CTres.nii.gz').dataobj, dtype=np.float32)
    affine, shape = suv_img.affine, suv.shape
    spacing = tuple(float(x) for x in suv_img.header.get_zooms()[:3])
    voxel_ml = float(np.prod(spacing)) / 1000.0
    lab, n, rows = component_table(seg, suv, ct, spacing, voxel_ml)
    exam = {'case_id': case['case_id'], 'patient': case['patient'], 'exam': case['exam'], 'shape': list(shape),
            'spacing': spacing, 'voxel_ml': voxel_ml, 'components_18': n,
            'components_6': int(label(seg, 6)[1]), 'components_26': int(label(seg, 26)[1])}
    exam.update(resampling_effects(lab, n, seg, suv, affine, shape, rows))
    preds = {'A': A_PRED / f"fold{case['fold_A']}" / 'unet' / f"unet_fold{case['fold_A']}_randcrop192" / f"{case['case_id']}.nii.gz",
             'B': find_one(B_RUN.glob(f"fold_*/predictions/{case['patient']}/{case['exam']}/SEG_pred.nii.gz"), case['case_id'])}
    for name, p in preds.items():
        pi = nib.load(p)
        if pi.shape != shape or not np.allclose(pi.affine, affine, atol=1e-3):
            raise ValueError(f'{name} prediction not on the SUV grid: {p}')
        exam.update(detection(lab, n, rows, np.asarray(pi.dataobj), voxel_ml, name))
    exam.update(image_stats(suv, ct))
    exam['seconds'] = time.time() - t0
    exam['resample_device'] = DEVICE
    result = {'exam': exam, 'components': rows}
    cache.parent.mkdir(exist_ok=True)
    tmp = cache.with_suffix('.tmp')
    tmp.write_text(json.dumps(result))
    tmp.replace(cache)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    cases = json.loads(CASES_A.read_text())
    cases = [dict(c, fold_A=c['fold']) for c in cases]
    if args.limit:
        cases = cases[:args.limit]
    done = 0
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(process, c): c['case_id'] for c in cases}
        for fut in as_completed(futures):
            done += 1
            try:
                fut.result()
                print(f'{done}/{len(cases)} {futures[fut][:40]}', flush=True)
            except Exception as e:
                print(f'{done}/{len(cases)} FAILED {futures[fut]}: {e!r}', flush=True)


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
