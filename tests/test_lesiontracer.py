"""CPU tests for the LesionTracer fold datasets (synthetic fixtures; no nnunetv2 needed)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from methods.lesiontracer import dataset as ds


def _manifest(n_patients=12):
    patients = [f'PETCT_{i:010x}' for i in range(n_patients)]
    cases = [{'patient': p, 'exam': f'01-01-2000-NA-PET-CT Ganzkoerper-{i}', 'hashes': []}
             for i, p in enumerate(patients)]
    cases.append({'patient': patients[0], 'exam': '02-02-2001-NA-PET-CT second', 'hashes': []})
    folds_of = {p: i % 5 for i, p in enumerate(patients)}
    folds = []
    for k in range(5):
        rest = [p for p in patients if folds_of[p] != k]
        folds.append({'held_out': sorted(p for p in patients if folds_of[p] == k),
                      'validation': sorted(rest[:2]), 'train': sorted(rest[2:])})
    return {'cases': cases, 'folds': folds, 'patient_folds': folds_of, 'identity': 'x', 'seed': 1, 'version': 1}


def _files(tmp_path, manifest):
    data, organs = tmp_path / 'data', tmp_path / 'organs'
    for c in manifest['cases']:
        exam = data / c['patient'] / c['exam']
        exam.mkdir(parents=True)
        for f in ds.SOURCE.values():
            (exam / f).write_text(f)
        organ = ds.organ_label_path(c['patient'], c['exam'], organs)
        organ.parent.mkdir(exist_ok=True)
        organ.write_text('organ')
    return data, organs


def _write(tmp_path, manifest, fold=1, **kw):
    data, organs = _files(tmp_path, manifest)
    rec = ds.write_raw_datasets(manifest, fold, data, tmp_path / 'raw', tmp_path / 'heldout', organ_root=organs,
                                mode='copy', **kw)
    return rec, data


def test_manifest_validation_rejects_overlap(tmp_path):
    m = _manifest()
    path = tmp_path / 'splits.json'
    path.write_text(json.dumps(m))
    assert ds.load_manifest(path)['identity'] == 'x'
    bad = copy.deepcopy(m)
    bad['folds'][0]['train'].append(bad['folds'][0]['held_out'][0])
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        ds.load_manifest(path)


def test_held_out_examinations_never_enter_the_training_datasets(tmp_path):
    m = _manifest()
    rec, _ = _write(tmp_path, m)
    held = {c['id'] for c in rec['roles']['held_out']}
    dev = {c['id'] for r in ('train', 'validation') for c in rec['roles'][r]}
    assert held and not held & dev
    lesion = tmp_path / 'raw' / rec['lesion_dataset']
    organ = tmp_path / 'raw' / rec['organ_dataset']
    images = {p.name for p in (lesion / 'imagesTr').iterdir()}
    assert images == {p.name for p in (organ / 'imagesTr').iterdir()}
    in_dataset = {n.rsplit('_', 1)[0] for n in images} | {p.name[:-7] for p in (lesion / 'labelsTr').iterdir()}
    assert in_dataset == dev
    heldout_images = {p.name.rsplit('_', 1)[0] for p in (tmp_path / 'heldout' / 'images').iterdir()}
    assert heldout_images == held
    # both visits of the two-visit patient follow the patient
    two = [c for c in m['cases'] if c['patient'] == m['cases'][0]['patient']]
    ids = {ds.nnunet_id(c['patient'], c['exam']) for c in two}
    assert ids <= held or ids <= dev
    # channel order and labels
    assert (lesion / 'imagesTr' / f"{next(iter(dev))}_0000.nii.gz").read_text() == ds.SOURCE['ct']
    assert (lesion / 'imagesTr' / f"{next(iter(dev))}_0001.nii.gz").read_text() == ds.SOURCE['pet']
    assert (organ / 'labelsTr' / f"{next(iter(dev))}.nii.gz").read_text() == 'organ'
    assert json.loads((organ / 'dataset.json').read_text())['labels'] == ds.ORGANS


def test_splits_final_is_the_inner_split(tmp_path):
    rec, _ = _write(tmp_path, _manifest(), fold=3)
    (split,) = ds.splits_final(rec)
    assert set(split['train']) == {c['id'] for c in rec['roles']['train']}
    assert set(split['val']) == {c['id'] for c in rec['roles']['validation']}
    assert not set(split['train']) & set(split['val'])


def test_limit_only_shrinks(tmp_path):
    rec, _ = _write(tmp_path, _manifest(), limit={'train': 2, 'validation': 1, 'held_out': 1})
    assert [len(rec['roles'][r]) for r in ('train', 'validation', 'held_out')] == [2, 1, 1]


def test_existing_link_to_another_file_is_refused(tmp_path):
    m = _manifest()
    rec, data = _write(tmp_path, m)
    with pytest.raises(FileExistsError):
        ds._link(data / m['cases'][1]['patient'] / m['cases'][1]['exam'] / 'SEG.nii.gz',
                 tmp_path / 'raw' / rec['lesion_dataset'] / 'labelsTr' / f"{rec['roles']['train'][0]['id']}.nii.gz",
                 'copy')


def _fingerprint(spacing=ds.NATIVE_SPACING):
    stats = {'max': 1, 'mean': 2.0, 'median': 1.5, 'min': 0, 'percentile_00_5': 0.1, 'percentile_99_5': 9, 'std': 3}
    return {'spacings': [list(spacing)] * 3, 'shapes_after_crop': [[300, 400, 400], [326, 400, 400], [500, 400, 400]],
            'foreground_intensity_properties_per_channel': {'0': stats, '1': {**stats, 'mean': 5.0}}}


def test_plans_keep_the_method_and_replace_only_fold_statistics():
    template = json.loads(ds.TEMPLATE_PLANS.read_text()) if ds.TEMPLATE_PLANS.is_file() else pytest.skip('no vendored repo')
    plans = ds.plans_from_fingerprint(_fingerprint(), 'Dataset500_X')
    assert plans['dataset_name'] == 'Dataset500_X'
    assert plans['foreground_intensity_properties_per_channel']['1']['mean'] == 5.0
    assert plans['configurations'] == template['configurations']
    full = plans['configurations'][ds.CONFIGURATION]
    assert full['patch_size'] == [192, 192, 192]
    assert full['normalization_schemes'] == ['CTNormalization', 'CTNormalization']
    assert full['spacing'] == list(ds.NATIVE_SPACING)
    assert plans['original_median_shape_after_transp'] == [326, 400, 400]
    smoke = ds.plans_from_fingerprint(_fingerprint(), 'Dataset500_X', smoke_patch=64)
    assert smoke['configurations'][ds.SMOKE_CONFIGURATION]['patch_size'] == [64, 64, 64]
    with pytest.raises(ValueError):
        ds.plans_from_fingerprint(_fingerprint((2.0, 2.0, 2.0)), 'Dataset500_X')


def test_evaluation_manifest_routes_held_out_only(tmp_path):
    rec, data = _write(tmp_path, _manifest())
    records = ds.evaluation_manifest(rec, data, tmp_path / 'pred')
    assert {r['patient'] for r in records} == {c['patient'] for c in rec['roles']['held_out']}
    for r in records:
        assert r['case_id'].startswith(r['patient'] + '/')
        assert Path(r['reference']).name == 'SEG.nii.gz' and Path(r['pet']).name == 'SUV.nii.gz'


@pytest.mark.skipif(not (ds.ORGAN_LABELS.is_dir() and (ds.REPO_ROOT / 'data/autopet-v2-lymphoma').is_dir()),
                    reason='vendored organ labels or local data not present')
def test_every_local_examination_has_a_shipped_organ_label():
    root = ds.REPO_ROOT / 'data/autopet-v2-lymphoma'
    exams = [(p.name, e.name) for p in root.iterdir() if p.is_dir() for e in p.iterdir() if e.is_dir()]
    assert len(exams) == 145
    assert all(ds.organ_label_path(p, e).is_file() for p, e in exams)
    assert len({ds.nnunet_id(p, e) for p, e in exams}) == 145
