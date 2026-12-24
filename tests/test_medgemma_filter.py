"""CPU tests for methods/medgemma_filter on synthetic examinations. No model, download or GPU is needed."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from methods.lesiontracer import dataset as ds
from methods.medgemma_filter import candidates as cand
from methods.medgemma_filter import judges, medgemma, probabilities, render
from methods.medgemma_filter import run as cli
from scripts import segmentation_metrics as segm

SHAPE = (60, 50, 40)
AFFINE = np.diag([-4.0, -4.0, 3.0, 1.0])      # LPS-like storage, as in autoPET; the code reorients it
VOXEL_ML = 4 * 4 * 3 / 1000


def arrays(seed=0):
    rng = np.random.default_rng(seed)
    pet = rng.uniform(0.5, 1.0, SHAPE).astype(np.float32)
    ct = np.full(SHAPE, 20, np.float32)
    seg, organ = np.zeros(SHAPE, np.uint8), np.zeros(SHAPE, np.uint8)
    prob = np.full(SHAPE, 0.01, np.float32)
    organ[5:30, 5:30, 5:25] = ds.ORGANS['liver']
    pet[5:30, 5:30, 5:25] = 2.0
    organ[40:50, 10:20, 2:8] = ds.ORGANS['urinary_bladder']
    for where, suv, p, lesion in [
            ((slice(40, 46), slice(30, 36), slice(20, 26)), 8.0, 0.95, True),    # core, true
            ((slice(10, 14), slice(36, 40), slice(30, 34)), 4.0, 0.30, True),    # extra, true (missed at 0.5)
            ((slice(41, 48), slice(11, 18), slice(3, 7)), 20.0, 0.80, False),    # core, false (bladder)
            ((slice(52, 56), slice(40, 44), slice(30, 34)), 3.0, 0.20, False),   # extra, false
            ((slice(50, 53), slice(30, 33), slice(10, 13)), 5.0, 0.02, True)]:   # never proposed
        pet[where], prob[where], seg[where] = suv, p, lesion
    return {'SUV': pet, 'CTres': ct, 'SEG': seg}, organ, prob


@pytest.fixture
def world(tmp_path, monkeypatch):
    """25 patients in five folds: original data, organ masks, and stored probability maps for fold 0 validation."""
    data, organs, probs = tmp_path / 'data', tmp_path / 'organs', tmp_path / 'probs'
    organs.mkdir()
    probs.mkdir()
    cases = [{'patient': f'PETCT_{i:02d}', 'exam': '01-01-2000-PET'} for i in range(25)]
    patient_folds = {c['patient']: i % 5 for i, c in enumerate(cases)}
    folds = []
    for k in range(5):
        rest = [p for p, f in patient_folds.items() if f != k]
        folds.append({'train': rest[10:], 'validation': rest[:10],
                      'held_out': [p for p, f in patient_folds.items() if f == k]})
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'cases': cases, 'folds': folds, 'patient_folds': patient_folds, 'identity': 'x'}))
    for i, c in enumerate(cases):
        files, organ, prob = arrays(i)
        exam = data / c['patient'] / c['exam']
        exam.mkdir(parents=True)
        for name, a in files.items():
            nib.save(nib.Nifti1Image(a, AFFINE), exam / f'{name}.nii.gz')
        nib.save(nib.Nifti1Image(organ, AFFINE), organs / ds.organ_label_path(c['patient'], c['exam']).name)
        probabilities.save_probability(prob.transpose(2, 1, 0), nib.load(exam / 'SUV.nii.gz'),
                                       probs / f"{ds.nnunet_id(c['patient'], c['exam'])}.nii.gz")
    (probs / 'provenance.json').write_text(json.dumps(
        {'identity': {'fold': 0, 'role': 'validation', 'split_identity': 'x'}}))
    monkeypatch.setattr(cand, 'organ_label_path', lambda p, e: ds.organ_label_path(p, e, organs))
    return {'data': data, 'splits': splits, 'probs': probs, 'tmp': tmp_path}


def make_candidates(w, out='cand', extra=()):
    cli.main(['candidates', '--fold', '0', '--splits', str(w['splits']), '--data-root', str(w['data']),
              '--probabilities', str(w['probs']), '--output', str(w['tmp'] / out), *extra])
    return w['tmp'] / out


def test_probability_map_keeps_values_and_grid(tmp_path):
    ref = nib.Nifti1Image(np.zeros((4, 5, 6), np.float32), AFFINE)
    prob = np.random.default_rng(0).random((6, 5, 4)).astype(np.float32)
    probabilities.save_probability(prob, ref, tmp_path / 'p.nii.gz')
    back = nib.load(tmp_path / 'p.nii.gz')
    assert np.allclose(back.affine, AFFINE)
    assert np.allclose(np.asarray(back.dataobj), prob.transpose(2, 1, 0), atol=1e-4)
    with pytest.raises(ValueError):
        probabilities.save_probability(prob[:-1], ref, tmp_path / 'q.nii.gz')


class StubPredictor:
    """Writes what nnU-Net writes: <id>.npz with (class, z, y, x) and <id>.nii.gz."""
    calls = 0
    wrong = False

    def predict_from_files(self, inputs, outputs, **kw):
        StubPredictor.calls += 1
        assert kw['save_probabilities'] and [Path(p).name for p in inputs[0]] == ['CTres.nii.gz', 'SUV.nii.gz']
        prob = arrays()[2]
        zyx = prob.transpose(2, 1, 0)
        np.savez(outputs[0] + '.npz', probabilities=np.stack([1 - zyx, zyx]))
        mask = (prob > 0.5).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask[::-1].copy() if self.wrong else mask, AFFINE), outputs[0] + '.nii.gz')


def test_prediction_resumes_and_detects_wrong_axes(world):
    model = world['tmp'] / 'model'
    (model / 'fold_0').mkdir(parents=True)
    (model / 'fold_0/ck.pth').write_bytes(b'weights')
    cases = ds.fold_roles(ds.load_manifest(world['splits']), 0)['validation'][:2]
    args = (cases, world['data'], world['tmp'] / 'pred', model, 'ck.pth', {'fold': 0})
    StubPredictor.calls = 0
    assert set(probabilities.predict(*args, predictor_factory=lambda *_: StubPredictor()).values()) == {0}
    probabilities.predict(*args, predictor_factory=lambda *_: pytest.fail('should not reload the model'))
    assert StubPredictor.calls == 2 and not list((world['tmp'] / 'pred').glob('work_*'))
    (model / 'fold_0/ck.pth').write_bytes(b'other weights')
    with pytest.raises(SystemExit):
        probabilities.predict(*args, predictor_factory=lambda *_: StubPredictor())
    bad = StubPredictor()
    bad.wrong = True
    with pytest.raises(RuntimeError, match='differ'):
        probabilities.predict(cases, world['data'], world['tmp'] / 'pred2', model, 'ck.pth', {}, predictor_factory=lambda *_: bad)


def test_candidates_labels_and_features(world):
    table, exams = cli.read_candidates(make_candidates(world))
    one = table[table['case'] == exams[0]['case']].set_index(['kind', 'y'])
    assert len(exams) == 10 and len(one) == 4
    true_core, false_core = one.loc[('core', 1)].squeeze(), one.loc[('core', 0)].squeeze()
    assert true_core['suvmax'] == pytest.approx(8) and true_core['suvmax_liver'] == pytest.approx(4)
    assert true_core['volume_ml'] == pytest.approx(216 * VOXEL_ML)
    assert false_core['in_urinary_bladder'] == 1 and false_core['mm_urinary_bladder'] < 5
    assert true_core['mm_urinary_bladder'] > 30 and true_core['mm_brain'] == cand.FAR_MM
    assert not set(cand.FEATURES) & {*cand.LABELS, 'case', 'patient'}
    sweep = pd.read_csv(world['tmp'] / 'cand/threshold_sweep.csv').set_index('t_low')
    assert sweep.loc[0.5, 'reachable_recall'] == pytest.approx(1 / 3)
    assert sweep.loc[0.1, 'reachable_recall'] == pytest.approx(2 / 3)


def test_features_do_not_depend_on_the_reference():
    files, organ, prob = arrays()
    exam = {'pet': files['SUV'], 'ct': files['CTres'], 'prob': prob, 'organ': organ, 'spacing': np.array([4., 4., 3.]),
            'voxel_ml': VOXEL_ML}
    case = {'id': 'a', 'patient': 'p', 'exam': 'e'}
    labels, kinds = cand.find(prob, 0.1, VOXEL_ML)
    with_ref, _ = cand.describe(case, {**exam, 'seg': files['SEG'] > 0}, labels, kinds)
    without, _ = cand.describe(case, {**exam, 'seg': np.zeros(SHAPE, bool)}, labels, kinds)
    assert [[r[f] for f in cand.FEATURES] for r in with_ref] == [[r[f] for f in cand.FEATURES] for r in without]
    assert [r['y'] for r in with_ref] != [r['y'] for r in without]
    assert render.prompt(with_ref[0], 'suv') == render.prompt(without[0], 'suv')


def test_table_scoring_equals_the_shared_evaluator():
    """Random blobs: any selection scored from the table must match segmentation_metrics on the real mask."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(3)
    organ = arrays()[1]
    for _ in range(4):
        prob = gaussian_filter(rng.random(SHAPE), 1.6)
        prob = np.clip((prob - prob.min()) / np.ptp(prob) * 1.1 - 0.25, 0, 1).astype(np.float32)
        seg = gaussian_filter(rng.random(SHAPE), 1.6)
        seg = seg > np.quantile(seg, 0.95)
        pet = rng.random(SHAPE).astype(np.float32) + 1
        exam = {'pet': pet, 'ct': np.zeros(SHAPE), 'prob': prob, 'organ': organ, 'seg': seg,
                'spacing': np.array([4., 4., 3.]), 'voxel_ml': VOXEL_ML}
        labels, kinds = cand.find(prob, 0.35, VOXEL_ML)
        rows, record = cand.describe({'id': 'a', 'patient': 'p', 'exam': 'e'}, exam, labels, kinds)
        table = pd.DataFrame(rows)
        assert {'core', 'extra'} == set(kinds)
        core = np.array(kinds) == 'core'
        assert np.array_equal(np.isin(labels, np.flatnonzero(core) + 1), prob > 0.5)
        for keep in (core, np.ones(len(core), bool), rng.random(len(core)) < 0.5, np.zeros(len(core), bool)):
            row, _ = segm.metrics(seg, np.isin(labels, np.flatnonzero(keep) + 1), pet, VOXEL_ML)
            ours = judges.per_exam(table, [record], keep).iloc[0]
            assert ours['dice'] == pytest.approx(row['DSC'])
            assert ours['fp_ml'] == pytest.approx(row['FPV_ml'])
            assert ours['kept'] == row['pred_lesions'] and ours['fp_count'] == row['FP_C1']
            assert ours['found_all'] == row['gt_lesions'] - row['FN_C1']


def test_curve_agrees_with_per_exam_scoring(world):
    table, exams = cli.read_candidates(make_candidates(world))
    score = np.random.default_rng(1).random(len(table))
    for _, r in judges.curve(table, exams, score).iloc[::7].iterrows():
        s = judges.summary(judges.per_exam(table, exams, score >= r['threshold']))
        assert r['recall_ge_0.1ml'] == pytest.approx(s['recall_ge_0.1ml'])
        assert r['fp_ml_per_exam'] == pytest.approx(s['fp_ml_per_exam'])


def test_perfect_score_reaches_the_ceiling_and_patients_never_mix(world):
    table, exams = cli.read_candidates(make_candidates(world))
    report, _ = judges.evaluate(table, exams, {'perfect': table['y'].to_numpy(float), 'constant': np.zeros(len(table))})
    best = report['judges']['perfect']
    assert best['auroc'] == 1 and best['average_precision'] == 1
    assert best['fp_matched']['recall_ge_0.1ml'] == pytest.approx(2 / 3)
    assert report['lesiontracer']['recall_ge_0.1ml'] == pytest.approx(1 / 3)
    assert best['fp_matched']['fp_ml_per_exam'] == 0
    assert report['judges']['constant']['auroc'] == 0.5
    seen = []

    class Spy:
        def fit(self, x, y):
            self.train = {tuple(v) for v in x}
            return self

        def score(self, x):
            seen.append(not self.train & {tuple(v) for v in x})
            return np.zeros(len(x))
    unique = table.assign(suvmean=np.arange(len(table)))
    judges.out_of_fold(unique, Spy, judges.patient_groups(table['patient']))
    assert len(seen) == 5 and all(seen)


def test_logistic_learns_and_boosting_runs():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 4))
    y = (x[:, 0] + 0.3 * rng.normal(size=300) > 0.5).astype(int)
    assert judges.auroc(y[200:], judges.Logistic().fit(x[:200], y[:200]).score(x[200:])) > 0.9
    pytest.importorskip('sklearn')
    assert judges.auroc(y[200:], judges.Boosting().fit(x[:200], y[:200]).score(x[200:])) > 0.9


def test_views_follow_radiological_convention():
    pet = np.zeros(SHAPE, np.float32)
    pet[50:54, 40:44, 32:36] = 9                      # patient right, anterior, towards the head
    exam = {'pet': pet, 'ct': np.zeros(SHAPE, np.float32), 'spacing': np.array([4., 4., 3.])}
    box = (slice(50, 54), slice(40, 44), slice(32, 36))
    mip, axial, _, coronal = render.ExamViews(exam, 2.0, 'suv').images(box, (51, 41, 33), 'separate')
    red = np.argwhere((np.asarray(mip) == render.BOX).all(-1))
    dark = np.argwhere(np.asarray(mip).max(-1) < 60)
    assert dark[:, 0].mean() < 448 and dark[:, 1].mean() < 448          # upper left of the picture
    assert (red.min(0) < dark.min(0)).all() and (red.max(0) > dark.max(0)).all()
    for crop in (axial, coronal):                                       # crops are centred on the candidate
        assert np.allclose(np.argwhere(np.asarray(crop).max(-1) < 60).mean(0), 448, atol=8)
    panel = render.ExamViews(exam, 2.0, 'suv').images(box, (51, 41, 33))
    assert len(panel) == 1 and panel[0].size == (896, 896)


def test_pet_modes_change_window_and_text(world):
    table, _ = cli.read_candidates(make_candidates(world))
    row = table[table['y'] == 1].iloc[0]
    assert 'SUVmax 8.0' in render.prompt(row, 'suv') and '4.0 x liver' in render.prompt(row, 'liver')
    body = np.linspace(0.2, 10, 1000)
    pet, ct = np.r_[body, np.full(100000, 0.05)], np.r_[np.zeros(1000), np.full(100000, -1000.0)]
    assert render.pet_max('liver', pet, ct, 2.2) == pytest.approx(11)
    assert render.pet_max('p99', pet, ct, 2.2) == pytest.approx(np.percentile(body, 99))    # air does not count


class FakeMedGemma:
    """Prefers letter A, and otherwise likes regions that are not in the bladder."""
    revision = 'fake'
    calls = 0

    def letter_probabilities(self, images, text):
        FakeMedGemma.calls += 1
        lesion = 0.2 if 'bladder' in text.split('Location')[1].split('\n')[0] else 0.6
        a = lesion if f'A: {render.LESION}' in text else 1 - lesion
        return 0.9 * (a + 0.1), 0.9 * (0.9 - a)


def test_medgemma_stage_resumes_and_report_is_written(world):
    c = make_candidates(world)
    out, base = world['tmp'] / 'medgemma-suv', world['tmp'] / 'baselines'
    args = cli.parser().parse_args(['medgemma', '--candidates', str(c), '--probabilities', str(world['probs']),
                                    '--data-root', str(world['data']), '--output', str(out), '--examples', '1'])
    FakeMedGemma.calls = 0
    cli.cmd_medgemma(args, FakeMedGemma)
    n = len(pd.read_csv(c / 'candidates.csv'))
    assert FakeMedGemma.calls == 2 * n and (out / 'COMPLETE').exists()
    text = (out / 'scores.csv').read_text()
    (out / 'scores.csv').write_text(text[:-9])                 # a job killed while writing the last line
    cli.cmd_medgemma(args, FakeMedGemma)
    assert FakeMedGemma.calls == 2 * n + 2 and (out / 'scores.csv').read_text() == text
    args.pet_mode = 'liver'
    with pytest.raises(SystemExit, match='other settings'):
        cli.cmd_medgemma(args, FakeMedGemma)
    base.mkdir()
    table = pd.read_csv(c / 'candidates.csv')
    (base / 'settings.json').write_text(json.dumps({'candidates_sha256': cli.digest(c / 'candidates.csv')}))
    pd.DataFrame({'candidate_id': table['candidate_id'], 'probability': table['prob_max']}).to_csv(
        base / 'scores.csv', index=False)
    cli.main(['evaluate', '--candidates', str(c), '--scores', str(base), str(out), '--output', str(world['tmp'] / 'rep')])
    report = json.loads((world['tmp'] / 'rep/report.json').read_text())
    assert set(report['judges']) == {'probability', 'medgemma-suv'}
    assert 'LesionTracer alone' in (world['tmp'] / 'rep/REPORT.md').read_text(encoding='utf-8')


def test_guards(world):
    with pytest.raises(SystemExit, match='final'):
        make_candidates(world, extra=['--role', 'held_out'])
    make_candidates(world)
    with pytest.raises(SystemExit, match='other settings'):
        make_candidates(world, extra=['--t-low', '0.2'])
    (world['data'] / 'DERIVED_DATASET.json').write_text('{}')
    with pytest.raises(SystemExit, match='original SUV'):
        make_candidates(world, out='other')
