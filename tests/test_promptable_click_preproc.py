"""CPU tests for the with/without-preprocessing additions to methods/promptable_click.

They check the PET window, the derived-dataset guard, and that scoring always uses the original SUV
(the --eval-data-root split). No model backend or GPU is needed.
"""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from methods.promptable_click import core
from methods.promptable_click import run as run_cli

AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])   # RAS: axial axis is index 2


def write_case(root: Path, cid: str, suv_scale: float = 1.0):
    shape = (24, 24, 8)
    suv = np.ones(shape, np.float32)
    ct = np.zeros(shape, np.float32)
    seg = np.zeros(shape, np.uint8)
    seg[4:12, 4:12, 3:6] = 1
    suv[4:12, 4:12, 3:6] = 8.0
    suv *= suv_scale                       # liver-normalized input ~ raw / liver_median
    folder = root / cid
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr in (('SUV', suv), ('CTres', ct), ('SEG', seg)):
        nib.save(nib.Nifti1Image(arr, AFFINE), folder / f'{name}.nii.gz')


def mark_derived(root: Path):
    (root / 'DERIVED_DATASET.json').write_text(json.dumps({'source': 'test', 'rule': 'liver'}))


# --------------------------------------------------------------------------- PET window

def test_to_rgb_window_scales_the_pet_channels():
    ct = np.zeros((4, 4), np.float32)
    suv = np.full((4, 4), 2.5, np.float32)
    raw = core.to_rgb(ct, suv, (5.0, 20.0))
    liver = core.to_rgb(ct, suv, (2.5, 10.0))
    # At SUV 2.5 the raw R channel is half-scale (2.5/5) but the liver R channel is full-scale (2.5/2.5).
    assert raw[0, 0, 0] == pytest.approx(255 * 0.5, abs=1)
    assert liver[0, 0, 0] == 255
    # CT (green) is untouched by the window.
    assert raw[0, 0, 1] == liver[0, 0, 1]


def test_window_lookup_and_validation():
    assert core.Settings(model='medsam2', pet_window='liver').window() == (2.5, 10.0)
    assert core.Settings(model='medsam2').resolved().pet_window == 'suv'
    with pytest.raises(ValueError):
        core.Settings(model='medsam2', pet_window='bogus').resolved()


def test_p99_window_is_per_exam_adaptive():
    cold = np.concatenate([np.zeros(100), np.full(100, 2.0, np.float32)])
    hot = np.concatenate([np.zeros(100), np.full(100, 40.0, np.float32)])
    ct = np.concatenate([np.full(100, -1000.0), np.zeros(100)])
    _, b_cold = core.window_for('p99', cold, ct)
    _, b_hot = core.window_for('p99', hot, ct)
    assert b_hot > b_cold                         # the hotter exam gets a wider window
    assert core.window_for('p99', hot, ct)[0] == pytest.approx(0.25 * b_hot)
    with pytest.raises(ValueError):
        core.window_for('p99')                    # needs the exam SUV
    with pytest.raises(ValueError):
        core.window_for('p99', hot)               # and its CT


def test_p99_window_ignores_air():
    body = np.linspace(0.5, 10, 1000)
    suv = np.concatenate([np.full(99_000, 0.2), body])       # low positive noise in air, as in real exams
    ct = np.concatenate([np.full(99_000, -1000.0), np.zeros(1000)])
    r, b = core.window_for('p99', suv, ct)
    assert b == pytest.approx(np.percentile(body, 99))
    assert r == pytest.approx(0.25 * b)
    # the evaluator resolves the same window from the same exam
    vol = lambda a: a.reshape(100, 100, 10)
    assert core.EmbeddingCache(None, vol(ct), vol(suv), 4, 'p99').window == pytest.approx((r, b))
    with pytest.raises(ValueError):
        core.window_for('p99', suv, np.full_like(ct, -1000.0))


def test_pet_window_is_part_of_the_run_identity():
    raw = core.asdict(core.Settings(model='sam3', pet_window='suv').resolved())
    liver = core.asdict(core.Settings(model='sam3', pet_window='liver').resolved())
    assert raw != liver   # check_or_write_run_record refuses to mix the arms in one --output


# --------------------------------------------------------------------------- derived-dataset guard

def test_is_derived(tmp_path):
    plain = tmp_path / 'orig'; plain.mkdir()
    derived = tmp_path / 'liver'; derived.mkdir(); mark_derived(derived)
    assert not core.is_derived(plain)
    assert core.is_derived(derived)


def test_run_refuses_a_derived_scoring_root(tmp_path):
    data = tmp_path / 'autopet-livernorm'
    for cid in ('p1/e1', 'p2/e1', 'p3/e1', 'p4/e1', 'p5/e1'):
        write_case(data, cid, suv_scale=0.5)
    mark_derived(data)
    # --data-root is derived and no --eval-data-root: scoring would read normalized SUV -> refuse.
    with pytest.raises(SystemExit, match='derived'):
        run_cli.main(['--model', 'medsam2', '--fold', '0', '--data-root', str(data),
                      '--output', str(tmp_path / 'out'), '--quick', '--dry-run'])


def test_run_accepts_derived_input_with_original_eval_root(tmp_path):
    raw = tmp_path / 'autopet'
    liver = tmp_path / 'autopet-livernorm'
    for cid in ('p1/e1', 'p2/e1', 'p3/e1', 'p4/e1', 'p5/e1'):
        write_case(raw, cid, suv_scale=1.0)
        write_case(liver, cid, suv_scale=0.5)
    mark_derived(liver)
    rc = run_cli.main(['--model', 'medsam2', '--fold', '0', '--data-root', str(liver),
                       '--eval-data-root', str(raw), '--pet-window', 'liver',
                       '--output', str(tmp_path / 'out'), '--quick', '--dry-run'])
    assert rc == 0


# --------------------------------------------------------------------------- scoring uses original SUV

def test_evaluate_saved_masks_scores_against_the_eval_root(tmp_path):
    """SUVmax must come from the scoring root, not the (normalized) model-input root."""
    raw = tmp_path / 'autopet'
    liver = tmp_path / 'autopet-livernorm'
    write_case(raw, 'p1/e1', suv_scale=1.0)
    write_case(liver, 'p1/e1', suv_scale=0.5)
    # A saved prediction equal to the reference lesion, on the native grid.
    pred_dir = tmp_path / 'pred' / 'p1' / 'e1'
    pred_dir.mkdir(parents=True)
    seg = nib.load(raw / 'p1/e1' / 'SEG.nii.gz').get_fdata() > 0.5
    nib.save(nib.Nifti1Image(seg.astype(np.uint8), AFFINE), pred_dir / 'SEG_pred.nii.gz')

    scored_raw = core.evaluate_saved_masks(raw, tmp_path / 'pred', ['p1/e1'])
    scored_liver = core.evaluate_saved_masks(liver, tmp_path / 'pred', ['p1/e1'])
    assert scored_raw[0]['GT_SUVmax'] == pytest.approx(8.0)                 # original SUV
    assert scored_liver[0]['GT_SUVmax'] == pytest.approx(4.0)              # normalized: wrong for a real run
