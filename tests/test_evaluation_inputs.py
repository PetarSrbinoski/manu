"""Review and pilot comparisons must use complete, matched evaluation inputs."""
import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from scripts import train_sampling_pilot as pilot
from scripts.evaluation_artifacts import load_evaluation, match_evaluations
from scripts.review_patch_errors import main as review


def evaluation(folder):
    folder.mkdir()
    row = {'case_id': 'p/e', 'patient': 'p', 'GT_TMTV_ml': 1.,
           'GT_SUVmax': 4., 'gt_lesions': 2, 'DSC': .5, 'SUVmax_absolute_error': 1.,
           'small_lt1ml_reference': 2, 'small_lt1ml_found_C1': 1}
    source: dict[str, Any] = {'case_id': 'p/e', 'patient': 'p'}
    for name in ('reference', 'pet', 'prediction'):
        path = folder / name
        contents = f'{name} image'.encode()
        path.write_bytes(contents)
        source[name] = {'path': str(path), 'sha256': sha256(contents).hexdigest()}
    (folder / 'metrics.json').write_text(json.dumps([row]))
    (folder / 'manifest.json').write_text(json.dumps({
        'status': 'complete', 'cases': [source]}))
    return folder


def test_matching_evaluations_allow_different_predictions(tmp_path):
    a = load_evaluation(evaluation(tmp_path / 'a'))
    b = deepcopy(a)
    b[0]['p/e']['DSC'] = .7
    b[1]['p/e']['prediction']['sha256'] = 'd' * 64
    match_evaluations(a, b)


@pytest.mark.parametrize('problem', ['incomplete', 'empty', 'duplicate_metrics',
                                   'duplicate_sources', 'missing_source', 'patient'])
def test_invalid_evaluation_artifacts_are_rejected(tmp_path, problem):
    folder = evaluation(tmp_path / 'evaluation')
    rows = json.loads((folder / 'metrics.json').read_text())
    manifest = json.loads((folder / 'manifest.json').read_text())
    if problem == 'incomplete':
        manifest['status'] = 'running'
    elif problem == 'empty':
        rows = []
        manifest['cases'] = []
    elif problem == 'duplicate_metrics':
        rows *= 2
    elif problem == 'duplicate_sources':
        manifest['cases'] *= 2
    elif problem == 'missing_source':
        manifest['cases'] = []
    elif problem == 'patient':
        manifest['cases'][0]['patient'] = 'other'
    (folder / 'metrics.json').write_text(json.dumps(rows))
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        load_evaluation(folder)


@pytest.mark.parametrize(('file', 'malformed'), [('manifest.json', True), ('metrics.json', False)])
def test_unreadable_report_names_its_directory(tmp_path, file, malformed):
    folder = evaluation(tmp_path / 'evaluation')
    if malformed:
        (folder / file).write_text('{')
    else:
        (folder / file).unlink()
    error = json.JSONDecodeError if malformed else FileNotFoundError
    with pytest.raises(error, match='While reading evaluation report'):
        load_evaluation(folder)


@pytest.mark.parametrize('field', ['cases', 'patient', 'GT_SUVmax', 'GT_TMTV_ml',
                                 'gt_lesions', 'pet', 'reference'])
def test_comparisons_reject_changed_examinations_and_references(tmp_path, field):
    a = load_evaluation(evaluation(tmp_path / 'a'))
    b = deepcopy(a)
    if field == 'cases':
        b[0]['q/e'] = b[0].pop('p/e')
        b[1]['q/e'] = b[1].pop('p/e')
    elif field in ('pet', 'reference'):
        b[1]['p/e'][field]['sha256'] = 'd' * 64
    else:
        b[0]['p/e'][field] = 'other' if field == 'patient' else 99
    with pytest.raises(ValueError):
        match_evaluations(a, b)


@pytest.mark.parametrize(('report', 'image'), [('a', 'pet'), ('a', 'reference'),
                                               ('a', 'prediction'), ('b', 'prediction')])
def test_review_rejects_changed_manifest_images(tmp_path, report, image):
    a, b = (evaluation(tmp_path / name) for name in ('a', 'b'))
    changed = tmp_path / report / image
    changed.write_bytes(b'changed after evaluation')
    output = tmp_path / 'review'
    with pytest.raises(ValueError, match='Input changed since evaluation'):
        review(['--evaluation96', str(a), '--evaluation128', str(b),
                '--data-root', str(tmp_path / 'data'), '--output', str(output)])
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'running'
    assert not list(output.glob('*.png'))


@pytest.mark.parametrize('changed_pet', [False, True])
def test_pilot_compares_only_reports_with_common_inputs(tmp_path, monkeypatch, changed_pet):
    root = tmp_path / 'pilot'
    splits = tmp_path / 'splits.json'
    splits.write_text('{}')
    for arm, (sampling, loss) in pilot.ARMS.items():
        fold = root / arm / f'fold_{pilot.settings.SAMPLING_PILOT_FOLD}'
        fold.mkdir(parents=True)
        (fold / 'best.pt').touch()
        (fold / 'history.json').write_text(json.dumps([{'epoch': pilot.settings.SAMPLING_PILOT_STOP_EPOCH}]))
        scientific: dict[str, object] = {'patch_sampling': sampling, 'loss': 'softmax-Dice'}
        if loss == 'dice-ce':
            scientific.update(loss='softmax-Dice+CE', loss_weights={
                'dice': pilot.settings.LOSS_DICE_WEIGHT, 'cross_entropy': pilot.settings.LOSS_CE_WEIGHT})
        (fold.parent / 'run.json').write_text(json.dumps({'config': {'scientific': scientific, 'versions': {}}}))

    def synthetic_commands(command, **kwargs):
        output = Path(command[command.index('--output') + 1])
        if not output.name.endswith('-metrics'):
            return
        evaluation(output)
        recall = .25 if output.name == 'voxel-metrics' else .5
        (output / 'summary.json').write_text(json.dumps({
            'pooled_detection': {'C1': {'size_strata': {'small_lt1ml': {'recall': recall}}}},
            'per_exam': {'FPV_ml': {'mean': 1.}, 'DSC': {'mean': .6}}}))
        if changed_pet and output.name == 'lesion-balanced-dice-ce-metrics':
            path = output / 'manifest.json'
            manifest = json.loads(path.read_text())
            manifest['cases'][0]['pet']['sha256'] = 'd' * 64
            path.write_text(json.dumps(manifest))

    monkeypatch.setattr(pilot.subprocess, 'run', synthetic_commands)
    output = tmp_path / 'comparison'
    if changed_pet:
        with pytest.raises(ValueError, match='Reference/PET input hashes differ'):
            pilot.evaluate_pilot(root, splits, output)
        assert not (output / 'comparison.json').exists()
        assert json.loads((output / 'manifest.json').read_text())['status'] == 'running'
    else:
        pilot.evaluate_pilot(root, splits, output)
        result = json.loads((output / 'comparison.json').read_text())
        assert result['sampling_B_vs_A']['small_recall_delta'] == .25
        assert result['loss_C_vs_B']['small_recall_delta'] == 0.
        assert json.loads((output / 'manifest.json').read_text())['status'] == 'complete'
