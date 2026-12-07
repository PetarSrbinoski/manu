"""RQ-U2 reference-only analysis, with explicit smoke and approved full scopes.

Run native and summarize in an environment with cc3d; run the production
resampling stage separately with MONAI 1.5.1. No package paths are shared.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import time

import nibabel as nib
import numpy as np

from scripts.analysis_common import new_report, provenance, write_csv
from methods.manu_unet.training_data import FILES, discover_cases
from methods.manu_unet.training_runtime import atomic_json, file_hash

PROTOCOL = 'RQ-U2-v1'
SEED = 20261207
BOOTSTRAPS = 10_000
VOLUME_LIMITS = (.05, .1, .25, .5, 1., 10.)
VOLUME_NAMES = ('lt0.05', '0.05_to_lt0.1', '0.1_to_lt0.25', '0.25_to_lt0.5',
                '0.5_to_lt1', '1_to_lt10', 'ge10')
VOXEL_LIMITS = (2, 3, 5, 10, 20, 50)
VOXEL_NAMES = ('1', '2', '3-4', '5-9', '10-19', '20-49', 'ge50')
STATUSES = ('survival', 'disappearance', 'splitting', 'merging', 'complex')
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'experiments/reference-lesion-analysis/README.md'


def category(value, limits=VOLUME_LIMITS, names=VOLUME_NAMES):
    return names[int(np.searchsorted(limits, value, side='right'))]


def voxel_volume(affine):
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError('Expected finite 4x4 affine')
    value = float(abs(np.linalg.det(affine[:3, :3])) / 1000)
    if value <= 0:
        raise ValueError('Singular affine')
    return value


def selected_cases(root):
    # Presence-only discovery: no repeated full-cohort image audit or decoding.
    cases = discover_cases(root, verify=False)
    patients = sorted({c.patient for c in cases},
                      key=lambda p: (hashlib.sha256(f'RQ-U2-smoke-v1|{p}'.encode()).hexdigest(), p))
    if len(patients) < 5:
        raise ValueError('Five patients required for approved smoke selection')
    selected = set(patients[:5])
    return [c for c in cases if c.patient in selected], patients[:5], len(cases), len(patients)


def cohort_cases(root, scope):
    if scope == 'smoke':
        return selected_cases(root)
    if scope != 'full':
        raise ValueError('Unknown cohort scope')
    cases = discover_cases(root, verify=False)
    patients = sorted({c.patient for c in cases})
    if len(cases) != 145 or len(patients) != 144:
        raise ValueError('Approved full cohort requires exactly 145 examinations / 144 patients')
    return cases, patients, len(cases), len(patients)


def validate_images(paths):
    images = [nib.load(p) for p in paths]
    pet = images[1]
    if len(pet.shape) != 3 or pet.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('Expected 3D PET with millimetre spatial units')
    voxel_volume(pet.affine)
    for image in images:
        if (image.shape != pet.shape or not np.isfinite(image.affine).all()
                or not np.allclose(image.affine, pet.affine, rtol=0, atol=1e-4)
                or image.header.get_xyzt_units()[0] not in ('unknown', 'mm')):
            raise ValueError('Input grids/units differ')
    for index, image in enumerate(images):
        # Validate original numerical values before production float32 conversion.
        data = np.asarray(image.dataobj)
        if not np.isfinite(data).all() or (index == 1 and (data < 0).any()):
            raise ValueError('Nonfinite image or negative quantitative SUV')
        if index == 2:
            from scripts.segmentation_metrics import binary
            binary(data)
            if not data.any():
                raise ValueError('Expected lesion-positive examination')
    return images


def native_components(mask, pet, affine, case_id, patient):
    from scripts.segmentation_metrics import components
    labels, count = components(mask)
    if not np.isfinite(pet).all() or (pet < 0).any() or mask.shape != pet.shape:
        raise ValueError('Invalid quantitative PET')
    # Canonical IDs follow each component's first C-order native voxel, independent
    # of cc3d's internal traversal order or array strides.
    positions = np.flatnonzero(labels.ravel())
    ids = labels.ravel()[positions]
    first = np.full(count + 1, labels.size, dtype=np.int64)
    np.minimum.at(first, ids, positions)
    remap = np.zeros(count + 1, dtype=np.uint32)
    remap[np.argsort(first[1:]) + 1] = np.arange(1, count + 1, dtype=np.uint32)
    labels = remap[labels]
    counts = np.bincount(labels.ravel(), minlength=count + 1)
    maxima = np.full(count + 1, -np.inf)
    np.maximum.at(maxima, labels.ravel()[positions], pet.ravel()[positions])
    ml = voxel_volume(affine)
    rows = []
    for component in range(1, count + 1):
        volume = float(counts[component] * ml)
        rows.append({'case_id': case_id, 'patient': patient, 'native_id': component,
                     'component_id': f'{case_id}:component-{component:06d}',
                     'native_voxels': int(counts[component]), 'native_ml': volume,
                     'volume_category': category(volume),
                     'voxel_category': category(counts[component], VOXEL_LIMITS, VOXEL_NAMES),
                     'SUVmax': float(maxima[component])})
    if not np.isclose(sum(r['native_ml'] for r in rows), np.count_nonzero(mask) * ml):
        raise ValueError('Native component volume / TMTV inconsistency')
    return labels, rows


def illustration(total, small, count, small_count):
    if not (0 <= small <= total and 0 <= small_count <= count):
        raise ValueError('Invalid illustrative volumes/counts')
    return {'hypothetical_Dice': 2 * (total - small) / (2 * total - small) if total else 1.,
            'hypothetical_component_recall': (count - small_count) / count if count else None}


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {'n': 0, **{k: None for k in ('mean', 'min', 'p01', 'p05', 'q25', 'median', 'q75', 'p95', 'p99', 'max')}}
    points = np.percentile(values, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {'n': len(values), 'mean': float(values.mean()),
            **dict(zip(('min', 'p01', 'p05', 'q25', 'median', 'q75', 'p95', 'p99', 'max'), map(float, points)))}


def stage_record(stage, cohort_scope='smoke', **extra):
    git_command = ['git']
    git_pointer = ROOT / '.git'
    if git_pointer.is_file():
        git_directory = git_pointer.read_text().strip().removeprefix('gitdir: ')
        # Windows-created worktrees contain an absolute Windows gitdir pointer.
        # Translate it for WSL without editing shared Git metadata.
        if len(git_directory) > 2 and git_directory[1] == ':':
            git_directory = subprocess.check_output(['wslpath', '-u', git_directory], text=True).strip()
            git_command += [f'--git-dir={git_directory}', f'--work-tree={ROOT}']
    return provenance(stage=stage, protocol=PROTOCOL, protocol_sha256=file_hash(STUDY),
                      git_head=subprocess.check_output([*git_command, 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                      scope=('whole-cohort descriptive reference EDA; no model-performance claims' if cohort_scope == 'full'
                             else 'five-patient execution check; no scientific conclusions'),
                      cohort_scope=cohort_scope,
                      historical_environment='128-cubed environment unverified',
                      additional_packages={name: importlib.metadata.version(name) if importlib.util.find_spec(module) else None
                                           for name, module in [('matplotlib', 'matplotlib'), ('scipy', 'scipy')]},
                      test_source_sha256={p.relative_to(ROOT).as_posix(): file_hash(p)
                                          for p in ROOT.glob('tests/test_reference_*.py')}, **extra)


def resources(started, output):
    return {'wall_seconds': time.perf_counter() - started,
            'peak_process_RSS_MiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            'peak_memory_definition': 'Linux ru_maxrss; process lifetime high-water resident set',
            'artifact_bytes_before_final_manifest': sum(p.stat().st_size for p in output.rglob('*') if p.is_file())}


def verify_stage(output, name):
    manifest = json.loads((output / f'{name}.json').read_text())
    if manifest['status'] != 'complete' or manifest['protocol'] != PROTOCOL:
        raise ValueError('Incomplete/incompatible prior stage')
    if manifest['protocol_sha256'] != file_hash(STUDY):
        raise ValueError('Protocol changed between stages')
    for path, expected in manifest['source_sha256'].items():
        if file_hash(ROOT / path) != expected:
            raise ValueError(f'Source changed between stages: {path}')
    if manifest['config_sha256'] != file_hash(ROOT / 'config.py'):
        raise ValueError('Production config changed between stages')
    for path, expected in manifest.get('artifacts', {}).items():
        if file_hash(output / path) != expected:
            raise ValueError(f'Intermediate checksum mismatch: {path}')
    return manifest


def native_stage(data_root, output, scope='smoke'):
    started = time.perf_counter()
    data_root = data_root.resolve(strict=True)
    cases, patients, exams, total_patients = cohort_cases(data_root, scope)
    output = new_report(output, [data_root])
    record = stage_record('native', cohort_scope=scope, status='running', dataset=str(data_root), selected_patients=patients,
                          inventory={'examinations': exams, 'patients': total_patients,
                                     'images_decoded': 'all approved examinations' if scope == 'full' else 'selected only'},
                          selection=('all 145 examinations / 144 patients' if scope == 'full'
                                     else 'first five SHA256(RQ-U2-smoke-v1|patient_id), all visits'), cases=[])
    atomic_json(output / 'native.json', record)
    lesion_rows, exam_rows = [], []
    for index, case in enumerate(cases):
        paths = [data_root / case.id / name for name in FILES]
        before = [file_hash(p) for p in paths]
        images = validate_images(paths)
        pet, mask = np.asarray(images[1].dataobj), np.asarray(images[2].dataobj)
        labels, rows = native_components(mask, pet, images[1].affine, case.id, case.patient)
        filename = f'native-{index:03d}.npz'
        np.savez_compressed(output / filename, labels=labels, affine=images[1].affine)
        total = sum(r['native_ml'] for r in rows)
        small = [r for r in rows if r['native_ml'] < 1]
        small_ml = sum(r['native_ml'] for r in small)
        exam = {'case_id': case.id, 'patient': case.patient, 'lesions': len(rows), 'TMTV_ml': total,
                'small_lesions': len(small), 'small_TMTV_ml': small_ml, 'small_TMTV_share': small_ml / total,
                **illustration(total, small_ml, len(rows), len(small))}
        for name in VOLUME_NAMES:
            chosen = [r for r in rows if r['volume_category'] == name]
            exam[f'count_{name}'] = len(chosen)
            exam[f'TMTV_ml_{name}'] = sum(r['native_ml'] for r in chosen)
        lesion_rows.extend(rows)
        exam_rows.append(exam)
        if before != [file_hash(p) for p in paths]:
            raise ValueError('Inputs changed while reading')
        record['cases'].append({'case_id': case.id, 'patient': case.patient,
                                'paths': list(map(str, paths)), 'input_sha256': before,
                                'native_artifact': filename, 'native_shape': list(mask.shape),
                                'native_affine': images[1].affine.tolist(),
                                'native_spacing_mm': nib.affines.voxel_sizes(images[1].affine).tolist(),
                                'spatial_units': [im.header.get_xyzt_units()[0] for im in images],
                                'native_voxel_ml': voxel_volume(images[1].affine)})
        atomic_json(output / 'native.json', record)
        print(f'Native {index + 1}/{len(cases)}: {len(rows)} components; QC passed', flush=True)
        del labels, mask, pet, images
    atomic_json(output / 'native_lesions.json', lesion_rows)
    atomic_json(output / 'native_examinations.json', exam_rows)
    write_csv(output / 'native_lesions.csv', lesion_rows)
    write_csv(output / 'native_examinations.csv', exam_rows)
    record.update(status='complete', resources=resources(started, output),
                  qc='geometry, units, strict binary, finite CT/PET, nonnegative PET, component/TMTV consistency passed',
                  artifacts={p.name: file_hash(p) for p in output.iterdir() if p.name != 'native.json'})
    atomic_json(output / 'native.json', record)


def correspondence(native_rows, tagged, production, target_affine):
    from scripts.segmentation_metrics import binary, components
    production = binary(production)
    if (tagged.shape != production.shape or not np.isfinite(tagged).all()
            or (tagged < 0).any() or not np.equal(tagged, np.rint(tagged)).all()
            or not np.array_equal(tagged > 0, production)):
        raise ValueError('Tagged foreground does not exactly match production binary foreground')
    ids = {r['native_id'] for r in native_rows}
    if not set(np.unique(tagged)).difference({0}) <= ids:
        raise ValueError('Unattributed or unknown native ID')
    targets, ntarget = components(production)
    fg = production
    pairs, counts = np.unique(np.stack((tagged[fg].astype(np.int64), targets[fg]), axis=1),
                              axis=0, return_counts=True)
    edges = [{'native_id': int(n), 'target_id': int(t), 'voxels': int(c)}
             for (n, t), c in zip(pairs, counts)]
    adjacent_n = {n: set() for n in ids}
    adjacent_t = {t: set() for t in range(1, ntarget + 1)}
    for edge in edges:
        adjacent_n[edge['native_id']].add(edge['target_id'])
        adjacent_t[edge['target_id']].add(edge['native_id'])
    statuses = {}
    for n in sorted(ids):
        if n in statuses:
            continue
        if not adjacent_n[n]:
            statuses[n] = 'disappearance'
            continue
        group_n, group_t, todo = set(), set(), [n]
        while todo:
            current = todo.pop()
            if current in group_n:
                continue
            group_n.add(current)
            for target in adjacent_n[current]:
                group_t.add(target)
                todo.extend(adjacent_t[target] - group_n)
        split = any(len(adjacent_n[k]) > 1 for k in group_n)
        merge = any(len(adjacent_t[k]) > 1 for k in group_t)
        status = 'complex' if split and merge else 'splitting' if split else 'merging' if merge else 'survival'
        statuses.update({k: status for k in group_n})
    counts_n = np.bincount(tagged.astype(np.int64).ravel(), minlength=max(ids, default=0) + 1)
    ml = voxel_volume(target_affine)
    result = []
    for row in native_rows:
        n = row['native_id']
        target_ml = float(counts_n[n] * ml)
        change = target_ml - row['native_ml']
        result.append({**row, 'target_voxels': int(counts_n[n]), 'target_ml': target_ml,
                       'signed_change_ml': change, 'absolute_change_ml': abs(change),
                       'relative_change': change / row['native_ml'],
                       'target_category': category(target_ml) if target_ml else 'absent',
                       'category_crossing': target_ml == 0 or category(target_ml) != row['volume_category'],
                       'status': statuses[n], 'target_components': len(adjacent_n[n])})
    if (sum(e['voxels'] for e in edges) != int(fg.sum())
            or sum(r['target_voxels'] for r in result) != int(fg.sum())
            or not np.isclose(sum(r['target_ml'] for r in result), int(fg.sum()) * ml)):
        raise ValueError('Incomplete target attribution / TMTV inconsistency')
    return result, edges, ntarget


def cluster_indices(patients, repetitions=BOOTSTRAPS, seed=SEED):
    patients = sorted(set(patients))
    return patients, np.random.default_rng(seed).integers(len(patients), size=(repetitions, len(patients)))


def ratio_interval(numerators, denominators, draws):
    numerators, denominators = np.asarray(numerators, float), np.asarray(denominators, float)
    numerator = numerators[draws].sum(axis=1)
    denominator = denominators[draws].sum(axis=1)
    valid = denominator > 0
    estimate = float(numerators.sum() / denominators.sum()) if denominators.sum() else None
    interval = np.percentile(numerator[valid] / denominator[valid], [2.5, 97.5]).tolist() if valid.any() else [None, None]
    return {'estimate': estimate, 'ci95_low': interval[0], 'ci95_high': interval[1],
            'numerator': float(numerators.sum()), 'denominator': float(denominators.sum()),
            'valid_bootstrap_resamples': int(valid.sum())}


def statistical_summary(lesions, exams):
    patients, draws = cluster_indices([r['patient'] for r in exams])

    def ratio(rows, numerator, denominator):
        numerators = [sum(numerator(r) for r in rows if r['patient'] == p) for p in patients]
        denominators = [sum(denominator(r) for r in rows if r['patient'] == p) for p in patients]
        return ratio_interval(numerators, denominators, draws)

    tables = []
    for field, names in [('volume_category', VOLUME_NAMES), ('voxel_category', VOXEL_NAMES), ('status', STATUSES)]:
        for name in names:
            for measure, denominator in [('component_share', lambda r: 1), ('native_TMTV_share', lambda r: r['native_ml'])]:
                tables.append({'stratum': field, 'category': name, 'measure': measure,
                               **ratio(lesions, lambda r: denominator(r) if r[field] == name else 0, denominator)})
    for name in VOLUME_NAMES:
        selected = [r for r in lesions if r['volume_category'] == name]
        for status in STATUSES:
            tables.append({'stratum': 'status_by_native_volume', 'category': f'{name}/{status}',
                           'measure': 'component_share',
                           **ratio(selected, lambda r: r['status'] == status, lambda r: 1)})
        for field in ('signed_change_ml', 'absolute_change_ml', 'relative_change'):
            tables.append({'stratum': 'paired_change_by_native_volume', 'category': name, 'measure': f'mean_{field}',
                           **ratio(selected, lambda r: r[field], lambda r: 1)})
    major = {
        'small_component_share': ratio(lesions, lambda r: r['native_ml'] < 1, lambda r: 1),
        'pooled_small_TMTV_share': ratio(exams, lambda r: r['small_TMTV_ml'], lambda r: r['TMTV_ml']),
        'mean_examination_small_TMTV_share': ratio(exams, lambda r: r['small_TMTV_share'], lambda r: 1),
        'survival_including_topology_changes': ratio(lesions, lambda r: r['target_voxels'] > 0, lambda r: 1),
        'category_crossing_share': ratio(lesions, lambda r: r['category_crossing'], lambda r: 1),
        'pooled_mathematical_Dice': ratio(exams, lambda r: 2 * (r['TMTV_ml'] - r['small_TMTV_ml']),
                                         lambda r: 2 * r['TMTV_ml'] - r['small_TMTV_ml']),
        'pooled_mathematical_component_recall': ratio(lesions, lambda r: r['native_ml'] >= 1, lambda r: 1),
        'pooled_paired_TMTV_relative_change': ratio(lesions, lambda r: r['signed_change_ml'], lambda r: r['native_ml']),
        **{f'mean_paired_{field}': ratio(lesions, lambda r: r[field], lambda r: 1)
           for field in ('signed_change_ml', 'absolute_change_ml', 'relative_change')},
    }
    total = sum(r['TMTV_ml'] for r in exams)
    small = sum(r['small_TMTV_ml'] for r in exams)
    return {'patients': len(patients), 'examinations': len(exams), 'components': len(lesions),
            'bootstrap': {'resamples': BOOTSTRAPS, 'seed': SEED, 'unit': 'patient; all visits and lesions retained',
                          'interval': 'percentile 2.5 and 97.5; ratios recomputed per sample'},
            'major_estimates': major,
            'lesion_distributions': {field: distribution([r[field] for r in lesions]) for field in
                                     ('native_ml', 'native_voxels', 'SUVmax', 'target_ml', 'signed_change_ml',
                                      'absolute_change_ml', 'relative_change')},
            'examination_distributions': {field: distribution([r[field] for r in exams]) for field in
                                          ('lesions', 'TMTV_ml', 'small_TMTV_share', 'hypothetical_Dice',
                                           'hypothetical_component_recall')},
            'paired_distributions_by_native_volume': {name: {field: distribution([r[field] for r in lesions
                                                                                if r['volume_category'] == name])
                                                            for field in ('signed_change_ml', 'absolute_change_ml', 'relative_change')}
                                                      for name in VOLUME_NAMES},
            'pooled_mathematical_illustration': illustration(total, small, len(lesions), sum(r['native_ml'] < 1 for r in lesions)),
            'interpretation': 'Mathematical illustrations, not model scores or achievable-performance bounds. '
                              'Reference-only descriptive analysis. No historical folds asserted.'}, tables


def make_figures(output, lesions, exams, cohort_scope='smoke'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
    volume = np.array([r['native_ml'] for r in lesions])
    voxels = np.array([r['native_voxels'] for r in lesions])

    def save(fig, name):
        fig.suptitle(('RQ-U2 whole-cohort reference analysis — descriptive only' if cohort_scope == 'full'
                      else 'RQ-U2 five-patient execution check — descriptive only'), fontsize=10)
        fig.tight_layout()
        fig.savefig(output / f'{name}.pdf')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, values, label in zip(axes, (volume, voxels), ('Native volume (mL)', 'Native voxel count')):
        ax.hist(np.log10(values), bins=25)
        ax.set(xlabel=f'log10 {label}', ylabel='Reference components')
    save(fig, 'native_distributions')
    fig, ax = plt.subplots(figsize=(6, 4))
    ordered = np.sort(volume)
    ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), label='Component-count share')
    ax.step(ordered, np.cumsum(ordered) / ordered.sum(), label='TMTV share')
    ax.set(xscale='log', xlabel='Native component volume ≤ threshold (mL)', ylabel='Cumulative share', ylim=(0, 1))
    ax.legend()
    save(fig, 'cumulative_shares')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist([r['small_TMTV_share'] for r in exams], bins=np.linspace(0, 1, 11))
    ax.set(xlabel='Examination TMTV share from components <1 mL', ylabel='Examinations', xlim=(0, 1))
    save(fig, 'small_TMTV_contributions')
    fig, ax = plt.subplots(figsize=(6, 4))
    target = np.array([r['target_ml'] for r in lesions])
    ax.scatter(volume, target, s=12, alpha=.6)
    bound = max(volume.max(), target.max())
    ax.plot([0, bound], [0, bound], color='black', linewidth=.7)
    ax.set(xscale='symlog', yscale='symlog', xlabel='Native volume (mL)', ylabel='Attributed target volume (mL)')
    save(fig, 'native_vs_resampled')
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = np.zeros(len(VOLUME_NAMES))
    for status in STATUSES:
        counts = np.array([sum(r['status'] == status and r['volume_category'] == name for r in lesions) for name in VOLUME_NAMES])
        ax.bar(np.arange(len(VOLUME_NAMES)), counts, bottom=bottom, label=status)
        bottom += counts
    ax.set_xticks(np.arange(len(VOLUME_NAMES)), VOLUME_NAMES, rotation=35, ha='right')
    ax.set(xlabel='Native volume category (mL)', ylabel='Components (zero categories retained)')
    ax.legend(fontsize=8)
    save(fig, 'resampling_topology')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(volume, [r['SUVmax'] for r in lesions], s=12, alpha=.6)
    ax.set(xscale='log', xlabel='Native volume (mL)', ylabel='Native quantitative SUVmax')
    save(fig, 'SUVmax_vs_size')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([r['hypothetical_component_recall'] for r in exams], [r['hypothetical_Dice'] for r in exams], label='Examination illustrations')
    pooled = illustration(volume.sum(), volume[volume < 1].sum(), len(volume), int((volume < 1).sum()))
    ax.scatter(pooled['hypothetical_component_recall'], pooled['hypothetical_Dice'], marker='x', s=70, label='Pooled illustration')
    ax.set(xlabel='Hypothetical component recall', ylabel='Hypothetical Dice', xlim=(0, 1), ylim=(0, 1),
           title='Remove all sub-mL components from an otherwise perfect mask')
    ax.legend(fontsize=8)
    save(fig, 'mathematical_Dice_vs_recall')


def summarize_stage(output):
    started = time.perf_counter()
    if (output / 'summary-stage.json').exists():
        raise ValueError('Summary stage already exists; use a fresh run')
    native = verify_stage(output, 'native')
    resampling = verify_stage(output, 'resampling')
    if resampling['native_manifest_sha256'] != file_hash(output / 'native.json'):
        raise ValueError('Native stage identity changed')
    native_rows = json.loads((output / 'native_lesions.json').read_text())
    exams = json.loads((output / 'native_examinations.json').read_text())
    if [c['case_id'] for c in native['cases']] != [c['case_id'] for c in resampling['cases']]:
        raise ValueError('Stage case identities differ')
    record = stage_record('summary', cohort_scope=native.get('cohort_scope', 'smoke'), status='running', native_manifest_sha256=file_hash(output / 'native.json'),
                          resampling_manifest_sha256=file_hash(output / 'resampling.json'))
    atomic_json(output / 'summary-stage.json', record)
    lesions, graph, target_exams = [], [], []
    for case in resampling['cases']:
        with np.load(output / case['artifact'], allow_pickle=False) as archive:
            rows = [r for r in native_rows if r['case_id'] == case['case_id']]
            changes, edges, ntarget = correspondence(rows, archive['tags'], archive['binary'], archive['affine'])
        lesions.extend(changes)
        graph.extend({'case_id': case['case_id'], **edge} for edge in edges)
        target_exams.append({'case_id': case['case_id'], 'target_components': ntarget,
                             'attributed_components': sum(r['target_voxels'] > 0 for r in changes),
                             'target_TMTV_ml': sum(r['target_ml'] for r in changes),
                             'native_TMTV_ml': sum(r['native_ml'] for r in changes), 'qc_passed': True})
    for exam in exams:
        target = next(r for r in target_exams if r['case_id'] == exam['case_id'])
        exam.update(target_TMTV_ml=target['target_TMTV_ml'], target_components=target['target_components'],
                    paired_TMTV_signed_change_ml=target['target_TMTV_ml'] - exam['TMTV_ml'],
                    paired_TMTV_relative_change=(target['target_TMTV_ml'] - exam['TMTV_ml']) / exam['TMTV_ml'])
    summary, tables = statistical_summary(lesions, exams)
    atomic_json(output / 'lesions.json', lesions)
    atomic_json(output / 'summary.json', summary)
    write_csv(output / 'lesions.csv', lesions)
    write_csv(output / 'examinations.csv', exams)
    write_csv(output / 'category_estimates.csv', tables)
    write_csv(output / 'correspondence_edges.csv', graph)
    write_csv(output / 'resampling_examinations.csv', target_exams)
    continuous = []
    for level in ('lesion_distributions', 'examination_distributions'):
        continuous.extend({'level': level, 'measure': field, **stats} for field, stats in summary[level].items())
    write_csv(output / 'continuous_distributions.csv', continuous)
    write_csv(output / 'cohort_characteristics.csv', [
        {'measure': key, 'value': summary[key]} for key in ('patients', 'examinations', 'components')])
    make_figures(output, lesions, exams, native.get('cohort_scope', 'smoke'))
    record.update(status='complete', qc='all native/target foreground, graph attribution and TMTV checks passed',
                  resources=resources(started, output),
                  artifacts={p.name: file_hash(p) for p in output.iterdir() if p.name != 'summary-stage.json'})
    atomic_json(output / 'summary-stage.json', record)
    print(json.dumps({'status': 'complete', 'patients': summary['patients'], 'examinations': summary['examinations'],
                      'components': summary['components'], 'resources': record['resources']}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('native', 'summarize'), required=True)
    parser.add_argument('--scope', choices=('smoke', 'full'), default='smoke', help='Full scope requires separate user approval')
    parser.add_argument('--data-root', type=Path, help='Explicit external data path, required for native stage')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    allowed = (ROOT / 'runs/analysis/reference-lesion-analysis').resolve()
    if output.parent != allowed:
        parser.error('Use runs/analysis/reference-lesion-analysis/<fresh-run-id>')
    if args.stage == 'native':
        if not args.data_root or not args.data_root.is_absolute():
            parser.error('Native stage requires an absolute --data-root')
        native_stage(args.data_root, output, args.scope)
    else:
        summarize_stage(output)


if __name__ == '__main__':
    main()
