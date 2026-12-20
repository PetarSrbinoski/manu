"""CPU tests for the liver-referenced SUV dataset (synthetic NIfTI fixtures)."""
from __future__ import annotations

import csv
import json

import nibabel as nib
import numpy as np
import pytest

from methods.lesiontracer import livernorm as ln
from methods.lesiontracer import run
from methods.lesiontracer.dataset import SOURCE, organ_label_path

AFFINE = np.diag([-2.0364, -2.0364, 3.0, 1.0])
SMALL = ln.Rule(erosion_iterations=1, min_voxels=50)


def _exam(tmp_path, patient='PETCT_0000000001', exam='01-01-2000-NA-PET-CT x', liver_suv=2.0, liver=True,
          seg_marks_liver=False):
    data, organs = tmp_path / 'data', tmp_path / 'organs'
    d = data / patient / exam
    d.mkdir(parents=True)
    shape = (20, 20, 16)
    suv = np.full(shape, 0.5)
    organ = np.zeros(shape, np.uint8)
    if liver:
        organ[4:14, 4:14, 3:13] = 3
        suv[organ == 3] = liver_suv
    suv[2, 2, 2] = 12.0  # a "lesion" outside the liver
    seg = np.zeros(shape, np.uint8)
    seg[2, 2, 2] = 1
    if seg_marks_liver:
        seg[organ == 3] = 1
    nib.save(nib.Nifti1Image(suv, AFFINE), d / SOURCE['pet'])
    nib.save(nib.Nifti1Image(np.full(shape, -100, np.int16), AFFINE), d / SOURCE['ct'])
    nib.save(nib.Nifti1Image(seg, AFFINE), d / SOURCE['seg'])
    op = organ_label_path(patient, exam, organs)
    op.parent.mkdir(exist_ok=True)
    nib.save(nib.Nifti1Image(organ, AFFINE), op)
    return data, organs, d


def test_suv_is_divided_by_the_eroded_liver_median_and_grid_is_kept(tmp_path):
    data, organs, d = _exam(tmp_path, liver_suv=2.0)
    rows = ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    out = tmp_path / 'out' / d.parent.name / d.name
    img, src = nib.load(out / SOURCE['pet']), nib.load(d / SOURCE['pet'])
    assert rows[0]['liver_median_suv'] == pytest.approx(2.0)
    np.testing.assert_allclose(img.get_fdata(), src.get_fdata() / 2.0, rtol=1e-6)
    assert img.shape == src.shape and np.allclose(img.affine, src.affine)
    assert img.get_data_dtype() == np.float32


def test_lesion_contrast_to_liver_is_preserved(tmp_path):
    data, organs, d = _exam(tmp_path, liver_suv=2.5)
    ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    v = nib.load(tmp_path / 'out' / d.parent.name / d.name / SOURCE['pet']).get_fdata()
    assert v[2, 2, 2] == pytest.approx(12.0 / 2.5)   # lesion in liver units
    assert v[8, 8, 8] == pytest.approx(1.0)          # liver becomes 1


def test_ct_and_seg_are_byte_identical_copies(tmp_path):
    data, organs, d = _exam(tmp_path)
    ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    out = tmp_path / 'out' / d.parent.name / d.name
    for key in ('ct', 'seg'):
        assert (out / SOURCE[key]).read_bytes() == (d / SOURCE[key]).read_bytes()


def test_reference_mask_does_not_influence_the_normalization(tmp_path):
    a_data, a_org, a = _exam(tmp_path / 'a', seg_marks_liver=False)
    b_data, b_org, b = _exam(tmp_path / 'b', seg_marks_liver=True)
    ra = ln.build(a_data, tmp_path / 'a_out', a_org, rule=SMALL)[0]
    rb = ln.build(b_data, tmp_path / 'b_out', b_org, rule=SMALL)[0]
    assert ra['liver_median_suv'] == rb['liver_median_suv']


def test_missing_or_tiny_liver_fails_loudly(tmp_path):
    data, organs, _ = _exam(tmp_path, liver=False)
    with pytest.raises(ValueError, match='eroded liver'):
        ln.build(data, tmp_path / 'out', organs, rule=SMALL)


def test_missing_organ_mask_and_existing_output_are_refused(tmp_path):
    data, organs, d = _exam(tmp_path)
    organ_label_path(d.parent.name, d.name, organs).unlink()
    with pytest.raises(SystemExit, match='organ masks missing'):
        ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    (tmp_path / 'existing').mkdir()
    with pytest.raises(SystemExit, match='refusing'):
        ln.build(data, tmp_path / 'existing', organs, rule=SMALL)


def test_records_and_flags(tmp_path):
    data, organs, _ = _exam(tmp_path, liver_suv=4.2)   # outside [1.0, 3.5] -> flagged, not an error
    ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    marker = json.loads((tmp_path / 'out' / ln.MARKER).read_text())
    assert marker['examinations'] == 1 and len(marker['flagged']) == 1
    with open(tmp_path / 'out' / 'liver_reference.csv') as f:
        row = next(csv.DictReader(f))
    assert float(row['liver_median_suv']) == pytest.approx(4.2) and row['flag'] == 'True'
    assert ln.is_derived(tmp_path / 'out') and not ln.is_derived(data)
    with pytest.raises(SystemExit, match='itself a derived'):
        ln.build(tmp_path / 'out', tmp_path / 'out2', organs, rule=SMALL)


def test_scoring_manifest_refuses_a_derived_data_root(tmp_path):
    data, organs, _ = _exam(tmp_path)
    ln.build(data, tmp_path / 'out', organs, rule=SMALL)
    with pytest.raises(SystemExit, match='derived model-input'):
        run.main(['manifest', '--fold', '0', '--heldout-dir', str(tmp_path), '--data-root', str(tmp_path / 'out'),
                  '--prediction-dir', str(tmp_path), '--output', str(tmp_path / 'm.json')])


def test_only_selects_named_examinations_and_rejects_unknown_ones(tmp_path):
    data, organs, d = _exam(tmp_path)
    _exam(tmp_path, patient='PETCT_0000000002', exam='01-01-2001-NA-PET-CT y')
    rows = ln.build(data, tmp_path / 'out', organs, rule=SMALL, only=[f'{d.parent.name}/{d.name}'])
    assert [r['patient'] for r in rows] == [d.parent.name]
    with pytest.raises(SystemExit, match='not found'):
        ln.build(data, tmp_path / 'out2', organs, rule=SMALL, only=['PETCT_missing/x'])
