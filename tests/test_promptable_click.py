"""CPU tests for methods/promptable_click on synthetic volumes with a fake model backend.

They check the protocol (folds, clicks, propagation, native-grid export, resume), not model quality.
"""
import json
from pathlib import Path
import sys
import types

import nibabel as nib
import numpy as np
import pytest
import torch

from methods.promptable_click import core
from methods.promptable_click import run as run_cli

AFFINE = np.diag([2.0, 2.0, 3.0, 1.0])   # RAS: axial axis is index 2


def write_case(root: Path, cid: str, lesions=True):
    shape = (32, 32, 12)
    suv = np.ones(shape, np.float32)
    ct = np.zeros(shape, np.float32)
    seg = np.zeros(shape, np.uint8)
    if lesions:
        seg[4:12, 4:12, 3:7] = 1; suv[4:12, 4:12, 3:7] = 8.0          # lesion A, 4 slices
        seg[20:24, 20:24, 8:10] = 1; suv[20:24, 20:24, 8:10] = 6.0    # lesion B, 2 slices
    folder = root / cid
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr in (('SUV', suv), ('CTres', ct), ('SEG', seg)):
        nib.save(nib.Nifti1Image(arr, AFFINE), folder / f'{name}.nii.gz')


class FakeBackend:
    """Thresholds the PET channel inside a disk around each click; two learnable scalars."""
    name = 'Fake'
    supports_memory = True

    def __init__(self):
        self.w = torch.nn.Parameter(torch.tensor(1.0))
        self.b = torch.nn.Parameter(torch.tensor(0.0))
        self.embeds = 0

    def trainable_parameters(self):
        return [self.w, self.b]

    def trainable_state(self):
        return {'w': self.w.detach().clone(), 'b': self.b.detach().clone()}

    def load_trainable_state(self, state):
        with torch.no_grad():
            self.w.copy_(state['w']); self.b.copy_(state['b'])

    def embed(self, rgb):
        self.embeds += 1
        return torch.from_numpy(np.asarray(rgb)[..., 0].astype(np.float32) / 255)

    def decode(self, emb, points, H, W):
        rr, cc = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        out = []
        for x, y in points:
            near = ((rr - y) ** 2 + (cc - x) ** 2) <= 8 ** 2
            out.append(self.w * (emb - 0.5) * 20 + self.b - (~near) * 100.0)
        return torch.stack(out), torch.ones(len(points))

    def memory_init(self, ct_s, suv_s):
        return {'ct': ct_s, 'suv': suv_s}

    def memory_track(self, state, z0, point, max_prop):
        masks = {}
        for z in range(len(state['suv'])):
            rgb = core.to_rgb(state['ct'][z], state['suv'][z])
            m, _ = core.predict_point(self, self.embed(rgb), point, *rgb.shape[:2])
            if m.any():
                masks[z] = m
        return masks


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / 'data'
    write_case(root, 'P01/E1')
    return root


def settings(**kw):
    return core.Settings(model='medsam2', **kw).resolved()


def test_rebuild_folds_matches_unet_split_logic(monkeypatch):
    for name in ('fcntl', 'resource'):   # Linux-only modules imported by the trainer package
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    training_data = pytest.importorskip('methods.manu_unet.training_data')
    cases = [training_data.Case(f'P{i:02d}', f'E{j}') for i in range(23) for j in range(1 + i % 2)]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        manifest = training_data.load_or_create_splits(cases, Path(d) / 'splits.json', seed=core.SEED)
    expected = [{r: f[r] for r in ('train', 'validation', 'held_out')} for f in manifest['folds']]
    assert core.rebuild_folds([c.id for c in cases]) == expected


def test_load_folds_rejects_split_that_differs_from_rebuild(tmp_path):
    cases = [f'P{i:02d}/E1' for i in range(12)]
    folds = core.rebuild_folds(cases)
    folds[0]['train'], folds[0]['held_out'] = folds[0]['held_out'], folds[0]['train']
    splits = tmp_path / 'splits.json'
    splits.write_text(json.dumps({'cases': [{'patient': c.split('/')[0], 'exam': 'E1'} for c in cases],
                                  'folds': folds}))
    with pytest.raises(ValueError, match='differs'):
        core.load_folds(tmp_path, splits)


def test_fold_roles_keep_patients_together():
    cases = [f'P{i:02d}/E{j}' for i in range(20) for j in range(2)]
    roles = core.fold_case_ids(cases, core.rebuild_folds(cases), 0)
    for role, ids in roles.items():
        for cid in ids:
            assert f"{cid.split('/')[0]}/E0" in ids and f"{cid.split('/')[0]}/E1" in ids


def test_settings_defaults_and_guards():
    assert core.Settings(model='sam3').resolved().click_modes == ('one_click_propagate', 'click_every_slice')
    assert core.Settings(model='sam3').resolved().steps == 8000
    assert core.Settings(model='medsam2').resolved().steps == 4000
    q = core.Settings(model='medsam2', quick=True).resolved()
    assert (q.steps, q.max_eval_cases) == (200, 3)
    with pytest.raises(ValueError):
        core.Settings(model='sam3', click_modes=('memory_propagate',)).resolved()


def test_center_click_is_interior_and_xy_ordered():
    m = np.zeros((20, 30), bool)
    m[2:9, 10:25] = True
    x, y = core.center_click(m)
    from scipy import ndimage
    dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    assert m[int(y), int(x)] and dist[int(y), int(x)] == dist.max() and y == 5   # x=column, y=row


def test_to_rgb_windows():
    rgb = core.to_rgb(np.array([[-1000.0, 1000.0]]), np.array([[2.5, 40.0]]))
    assert rgb.dtype == np.uint8
    assert rgb[0, 0].tolist() == [127, 0, 31] and rgb[0, 1].tolist() == [255, 255, 255]


@pytest.mark.parametrize('mode,clicks', [('click_every_slice', 6), ('one_click_propagate', 2), ('memory_propagate', 2)])
def test_evaluate_case_modes_count_clicks_and_export_native_grid(data_root, tmp_path, mode, clicks):
    row, lesions = core.evaluate_case(FakeBackend(), settings(), data_root, 'P01/E1', mode, tmp_path / 'pred')
    assert row['clicks'] == clicks and len(lesions) == 2
    assert row['DSC'] > 0.9
    saved = nib.load(tmp_path / 'pred/P01/E1/SEG_pred.nii.gz')
    ref = nib.load(data_root / 'P01/E1/SUV.nii.gz')
    assert saved.shape == ref.shape and np.allclose(saved.affine, ref.affine)
    assert set(np.unique(np.asarray(saved.dataobj))) <= {0, 1}


def test_propagation_stops_below_suv_floor(data_root):
    lab, _ = core.lesion_labels(nib.load(data_root / 'P01/E1/SEG.nii.gz').get_fdata() > 0.5)
    suv = nib.load(data_root / 'P01/E1/SUV.nii.gz').get_fdata().astype(np.float32)
    lab_s, suv_s = np.moveaxis(lab, 2, 0), np.moveaxis(suv, 2, 0)
    from scipy import ndimage
    box = ndimage.find_objects(lab_s)[0]
    backend = FakeBackend()
    get_emb = core.EmbeddingCache(backend, np.zeros_like(suv_s), suv_s, 4)
    masks, k = core.segment_lesion(backend, settings(), 1, box, lab_s, suv_s, get_emb, 'one_click_propagate')
    assert k == 1 and sorted(masks) == [3, 4, 5, 6]      # background SUV 1 < 0.3 * 8 stops it


def test_largest_component_keeps_biggest_piece():
    a = np.zeros((10, 10), bool); a[1:5, 1:5] = True
    b = np.zeros((10, 10), bool); b[8, 8] = True
    kept = core.largest_component({0: a, 1: a, 5: b})
    assert sorted(kept) == [0, 1]


def test_run_evaluation_resumes_without_recomputing(data_root, tmp_path):
    s = settings(click_modes=('one_click_propagate',))
    backend = FakeBackend()
    first = core.run_evaluation(backend, s, data_root, ['P01/E1'], tmp_path, 'zero_shot', log=lambda m: None)
    calls = backend.embeds
    again = core.run_evaluation(backend, s, data_root, ['P01/E1'], tmp_path, 'zero_shot', log=lambda m: None)
    assert backend.embeds == calls
    key = 'Fake zero_shot, one_click_propagate'
    assert first[key][0] == again[key][0]
    inputs = json.loads((tmp_path / 'zero_shot/one_click_propagate/inputs.json').read_text())
    assert inputs[0]['case_id'] == 'P01/E1' and Path(inputs[0]['prediction']).is_file()
    table = core.comparison_table(first)
    core.write_table(tmp_path / 'comparison.csv', table)
    assert table[key]['human clicks per examination'] == 2


def test_finetune_saves_best_and_resumes(data_root, tmp_path):
    cache = [core.cache_case(data_root, tmp_path / 'cache', 'P01/E1')]
    lesions = core.index_lesions(cache)
    assert sorted(lesions) == [(0, 1), (0, 2)]
    s = settings(steps=4, val_every=2, val_samples=3)
    backend = FakeBackend()
    core.finetune(backend, s, cache, lesions, cache, lesions, tmp_path / 'run', log=lambda m: None)
    assert (tmp_path / 'run/trainable_best.pt').is_file()
    history = json.loads((tmp_path / 'run/train_history.json').read_text())
    assert [h['step'] for h in history] == [0, 1, 2, 3, 4]
    longer = core.Settings(**{**core.asdict(s), 'steps': 6}).resolved()
    messages = []
    core.finetune(FakeBackend(), longer, cache, lesions, cache, lesions, tmp_path / 'run', log=messages.append)
    assert messages[0].startswith('Resuming after step 4')


def test_run_record_refuses_changed_settings(tmp_path):
    base = {'settings': {'steps': 1}, 'split_source': 'x', 'roles': {}, 'sources': {'a': '1'}}
    core.check_or_write_run_record(tmp_path, base)
    core.check_or_write_run_record(tmp_path, base)
    with pytest.raises(SystemExit):
        core.check_or_write_run_record(tmp_path, {**base, 'settings': {'steps': 2}})
    with pytest.raises(SystemExit):
        core.check_or_write_run_record(tmp_path, {**base, 'sources': {'a': '2'}})
    core.check_or_write_run_record(tmp_path, {**base, 'sources': {'a': '2'}}, accept_source_change=True)


def test_cli_dry_run_loads_no_model_and_writes_nothing(tmp_path, capsys):
    root = tmp_path / 'data'
    for i in range(10):
        write_case(root, f'P{i:02d}/E1', lesions=i % 2 == 0)
    out = tmp_path / 'run'
    assert run_cli.main(['--model', 'sam3', '--data-root', str(root), '--output', str(out), '--dry-run']) == 0
    plan = json.loads(capsys.readouterr().out.split('Dry run')[0])
    assert plan['roles'] == {'train': 6, 'validation': 2, 'held_out': 2}
    assert not out.exists()
