"""Aggregate reanalyze_lesions.py output: component categories, resampling effects, size-floored and
per-examination detection, metadata audit, and representative figures.

Category rules are fixed here, before looking at the detection results:
  verified, geometric : joins_under_26 (touches another component only through a vertex; whether it is the
                        same lesion is NOT verified), or mean CT < -900 HU (air value in CTres: CT field-of-view gap or lung; not by itself an annotation error).
  suspected fragment  : < 1 mL, gap to a >= 1 mL component <= 6 mm.
  suspected low uptake: < 1 mL, isolated (gap > 6 mm), SUVmax / local background < 1.5.
  plausible small     : < 1 mL, isolated, SUVmax / local background >= 1.5.
  >= 1 mL             : not categorised.
None of these is a verified annotation error; that needs a reader.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
META = Path(sys.argv[1]) if len(sys.argv) > 1 else None   # TCIA Clinical-Metadata-FDG-PET_CT-Lesions.csv
RNG = np.random.default_rng(20261216)


def category(r):
    if r.joins_under_26:
        return 'verified: 26-connected to another'
    if r.ct_mean_hu < -900:
        return 'verified: CT < -900 HU at lesion (CT coverage gap?)'
    if r.ml >= 1.0:
        return '>= 1 mL'
    if r.gap_to_larger_mm is not None and not pd.isna(r.gap_to_larger_mm) and r.gap_to_larger_mm <= 6.0:
        return 'suspected: fragment next to larger lesion'
    if not pd.isna(r.contrast) and r.contrast < 1.5:
        return 'suspected: low local contrast'
    return 'plausible: isolated focal small'


def size_bin(v, ml):
    if v == 1:
        return 'a 1 voxel'
    if v <= 8:
        return 'b 2-8 voxels (<0.1 mL)'
    if ml < 1:
        return 'c 0.1-1 mL'
    if ml < 10:
        return 'd 1-10 mL'
    return 'e >= 10 mL'


def boot_ci(df, value, weight=None, n=2000):
    pats = df.patient.unique()
    stats = []
    g = {p: d for p, d in df.groupby('patient')}
    for _ in range(n):
        s = pd.concat([g[p] for p in RNG.choice(pats, len(pats))])
        stats.append(s[value].sum() / s[weight].sum() if weight else s[value].mean())
    return np.percentile(stats, [2.5, 97.5])


def main():
    files = sorted((OUT / 'cases').glob('*.json'))
    exams, comps = [], []
    for f in files:
        r = json.loads(f.read_text())
        exams.append(r['exam'])
        for c in r['components']:
            comps.append(dict(c, case_id=r['exam']['case_id'], patient=r['exam']['patient']))
    E, C = pd.DataFrame(exams), pd.DataFrame(comps)
    C['category'] = C.apply(category, axis=1)
    C['size_bin'] = [size_bin(v, m) for v, m in zip(C.voxels, C.ml)]
    C['group_key'] = C.case_id + '#' + C.group.astype(str)
    C.to_csv(OUT / 'reference_components.csv', index=False)
    rep = {'examinations': len(E), 'patients': int(E.patient.nunique()), 'components_18': int(len(C)),
           'components_6': int(E.components_6.sum()), 'components_26': int(E.components_26.sum())}

    # 1. characteristics by size bin and category
    t1 = C.groupby('size_bin').agg(n=('ml', 'size'), share_tmtv=('ml', 'sum'), single_slice=('extent_z', lambda z: (z == 1).mean()),
                                   suvmax_median=('suvmax', 'median'), contrast_median=('contrast', 'median'),
                                   joins26=('joins_under_26', 'mean'),
                                   gap_larger_le6=('gap_to_larger_mm', lambda g: (g <= 6).mean()),
                                   gap_any_median=('gap_to_any_other_mm', 'median'),
                                   survive_2mm=('vox_2mm', lambda v: (v > 0).mean()),
                                   oracle_found_2mm=('oracle_found_2mm', 'mean'),
                                   suvmax_ratio_2mm=('suvmax_ratio_2mm', 'median'),
                                   survive_4mm=('vox_4mm', lambda v: (v > 0).mean()),
                                   oracle_found_4mm=('oracle_found_4mm', 'mean'),
                                   suvmax_ratio_4mm=('suvmax_ratio_4mm', 'median'),
                                   found_A=('found_A', 'mean'), found_B=('found_B', 'mean'))
    t1['share_tmtv'] /= C.ml.sum()
    t1.to_csv(OUT / 'by_size_bin.csv')
    t2 = C.groupby('category').agg(n=('ml', 'size'), voxels_median=('voxels', 'median'), single_slice=('extent_z', lambda z: (z == 1).mean()),
                                   suvmax_median=('suvmax', 'median'), contrast_median=('contrast', 'median'),
                                   exams=('case_id', 'nunique'), survive_2mm=('vox_2mm', lambda v: (v > 0).mean()),
                                   oracle_found_2mm=('oracle_found_2mm', 'mean'), found_A=('found_A', 'mean'), found_B=('found_B', 'mean'))
    t2.to_csv(OUT / 'by_category.csv')

    # concentration and spatial distribution of small components
    small = C[C.ml < 1]
    per = small.groupby('case_id').size().sort_values(ascending=False)
    rep['small_components'] = int(len(small))
    rep['small_top5_exam_share'] = float(per.head(5).sum() / len(small))
    rep['small_top5_exams'] = {k[:40]: int(v) for k, v in per.head(5).items()}
    rep['exams_with_small'] = int((per > 0).sum())
    rep['z_frac_quartiles_small'] = list(np.percentile(small.z_frac, [25, 50, 75]).round(3))
    rep['z_frac_quartiles_large'] = list(np.percentile(C[C.ml >= 1].z_frac, [25, 50, 75]).round(3))
    rep['oracle_dice_2mm'] = E.oracle_dice_2mm.describe().round(4).to_dict()
    rep['oracle_dice_4mm'] = E.oracle_dice_4mm.describe().round(4).to_dict()
    rep['oracle_components_2mm_vs_native'] = [int(E.oracle_components_2mm.sum()), int(E.components_18.sum())]

    # 2. detection: original definition (must reproduce answers/27) plus floors, groups, per exam
    rows = []
    for name in ('A', 'B'):
        found = C[f'found_{name}']
        rows.append({'model': name, 'unit': 'component (original)', 'floor_ml': 0.0, 'reference': len(C), 'found': int(found.sum()),
                     'pooled_recall': found.mean(), 'ci': boot_ci(C.assign(f=found.astype(int), one=1), 'f', 'one', 1000).round(3).tolist()})
        for floor in (0.1, 0.5, 1.0):
            sub = C[C.ml >= floor]
            rows.append({'model': name, 'unit': 'component', 'floor_ml': floor, 'reference': len(sub), 'found': int(sub[f'found_{name}'].sum()),
                         'pooled_recall': sub[f'found_{name}'].mean(),
                         'ci': boot_ci(sub.assign(f=sub[f'found_{name}'].astype(int), one=1), 'f', 'one', 1000).round(3).tolist()})
        G = C.groupby('group_key').agg(found=(f'found_{name}', 'max'), ml=('ml', 'sum'), patient=('patient', 'first'))
        for floor in (0.0, 0.1):
            sub = G[G.ml >= floor]
            rows.append({'model': name, 'unit': 'grouped (gap <= 1 voxel)', 'floor_ml': floor, 'reference': len(sub), 'found': int(sub.found.sum()),
                         'pooled_recall': sub.found.mean(), 'ci': None})
        # per-examination recall (mean over examinations with >= 1 reference component above the floor)
        for floor in (0.0, 0.1, 1.0):
            sub = C[C.ml >= floor]
            pe = sub.groupby(['case_id', 'patient'])[f'found_{name}'].mean().reset_index()
            rows.append({'model': name, 'unit': 'per-examination mean', 'floor_ml': floor, 'reference': len(pe), 'found': None,
                         'pooled_recall': pe[f'found_{name}'].mean(), 'median': pe[f'found_{name}'].median(),
                         'ci': boot_ci(pe, f'found_{name}', None, 1000).round(3).tolist()})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / 'detection_floors.csv', index=False)
    fp = []
    for name in ('A', 'B'):
        for floor in (0.0, 0.1, 0.5, 1.0):
            fp.append({'model': name, 'floor_ml': floor, 'pred_TP': int(E[f'{name}_pred_TP_floor{floor}'].sum()),
                       'pred_FP': int(E[f'{name}_pred_FP_floor{floor}'].sum()),
                       'FP_per_exam_median': float(E[f'{name}_pred_FP_floor{floor}'].median())})
    pd.DataFrame(fp).to_csv(OUT / 'fp_floors.csv', index=False)
    E.to_csv(OUT / 'per_exam.csv', index=False)

    # 3. metadata audit
    if META:
        m = pd.read_csv(META)
        m = m[m.diagnosis == 'LYMPHOMA']
        m['exam'] = m['File Location'].str.split('/').str[-2]
        ct = m[m.Modality == 'CT'].set_index('exam')
        E2 = E.set_index('exam').join(ct[['Series Description', 'Number of Images', 'age', 'sex', 'Study Description']])
        E2['ct_series'] = E2['Series Description'].str.replace(r'\s+s$', '', regex=True)
        E2['age'] = E2.age.str.rstrip('Y').astype(float)
        E2.to_csv(OUT / 'per_exam_with_metadata.csv')
        from scipy.stats import kruskal, spearmanr
        groups = E2.groupby('ct_series')
        keep = [k for k, d in groups if len(d) >= 10]
        meta = {'ct_series_counts': E2['Series Description'].value_counts().to_dict(), 'tests': {}}
        for col in ('B_dice', 'A_dice', 'suv_body_median', 'suv_body_p99', 'ct_soft_noise_hu', 'components_18'):
            vals = [E2[E2.ct_series == k][col].dropna() for k in keep]
            meta['tests'][col] = {'kruskal_p': float(kruskal(*vals).pvalue) if len(vals) >= 2 else None,
                                  'medians': {k: float(v.median()) for k, v in zip(keep, vals)}}
        for col in ('B_dice', 'A_dice'):
            meta['tests'][col]['spearman_vs_suv_body_median'] = float(spearmanr(E2[col], E2.suv_body_median).statistic)
            meta['tests'][col]['spearman_vs_age'] = float(spearmanr(E2[col], E2.age).statistic)
            meta['tests'][col]['spearman_vs_ct_noise'] = float(spearmanr(E2[col], E2.ct_soft_noise_hu).statistic)
        meta['suv_body_median_range'] = [float(E2.suv_body_median.min()), float(E2.suv_body_median.max())]
        meta['suv_body_median_cv'] = float(E2.suv_body_median.std() / E2.suv_body_median.mean())
        meta['ct_noise_range'] = [float(E2.ct_soft_noise_hu.min()), float(E2.ct_soft_noise_hu.max())]
        meta['ct_images_range'] = [int(E2['Number of Images'].min()), int(E2['Number of Images'].max())]
        rep['metadata'] = meta
    (OUT / 'summary.json').write_text(json.dumps(rep, indent=1, default=str))
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(json.dumps(rep, indent=1, default=str))
    print(t1.round(3).to_string())
    print(t2.round(3).to_string())
    print(D.round(4).to_string())
    print(pd.DataFrame(fp).to_string())


if __name__ == '__main__':
    main()
