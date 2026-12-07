"""Exercise the persisted source guards without running training or inference."""

import json
import shutil
from pathlib import Path

import pytest

from methods.manu_unet import train_sampling_pilot as pilot
from methods.manu_unet import training_runtime as runtime


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    source_root = tmp_path / 'source'
    paths = (*runtime.TRAINER_SOURCES, *pilot.PILOT_SOURCES,
             'methods/manu_unet/source_migrations.json')
    for relative in paths:
        target = source_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runtime.SOURCE_ROOT / relative, target)
    monkeypatch.setattr(runtime, 'SOURCE_ROOT', source_root)
    return source_root


def change_source(root: Path, path: str) -> None:
    with (root / path).open('ab') as stream:
        stream.write(b'\n# changed source\n')


@pytest.mark.parametrize('path', runtime.TRAINER_SOURCES)
def test_modified_trainer_source_rejects_both_prior_identities(source_tree, path):
    current = {'script_sha256': runtime.implementation_hash()}
    legacy = {'script_sha256': runtime.SOURCE_CHAIN_PREDECESSOR}
    assert runtime.compatible_config(legacy, current)
    change_source(source_tree, path)
    changed = {'script_sha256': runtime.implementation_hash()}
    assert changed != current
    assert not runtime.compatible_config(current, changed)
    assert not runtime.compatible_config(legacy, changed)


@pytest.mark.parametrize('path', (*pilot.PILOT_SOURCES, 'scripts/train.py'))
@pytest.mark.parametrize('legacy', [False, True], ids=['current', 'legacy'])
def test_modified_pilot_source_rejects_frozen_protocol(source_tree, tmp_path, path, legacy):
    splits = tmp_path / 'splits.json'
    splits.write_text('{}')
    root = tmp_path / 'pilot'
    saved = pilot.freeze_protocol(root, splits)
    record = root / 'pilot_protocol.json'
    if legacy:
        saved.pop('pilot_source_sha256')
        saved.update(trainer_sha256=runtime.SOURCE_CHAIN_PREDECESSOR,
                     pilot_launcher_sha256=pilot.SOURCE_CHAIN_PILOT_PREDECESSOR)
        saved['metric_source_sha256']['evaluate_segmentation.py'] = pilot.PRE_MIGRATION_EVALUATOR
        record.write_text(json.dumps(saved))
    original = record.read_bytes()
    change_source(source_tree, path)
    with pytest.raises(ValueError, match='protocol/source/settings changed'):
        pilot.freeze_protocol(root, splits, require_existing=True)
    assert record.read_bytes() == original
    assert not (root / 'source-chain-protocol-migration.json').exists()
