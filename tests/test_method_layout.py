"""Compatibility checks for commands and source ownership after the method split."""
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.analysis_common import provenance
from scripts.training_runtime import file_hash

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('first,second', [('scripts', 'methods.manu_unet'), ('methods.manu_unet', 'scripts')])
def test_old_and_new_imports_share_state(first, second):
    subprocess.run(
        [sys.executable, '-c', '''
import importlib
import sys
for name in ('train', 'training_data', 'training_options', 'training_runtime',
             'preprocessing_cache', 'lesion_sampling', 'train_patch_comparison',
             'train_sampling_pilot', 'predict_inner_validation', 'audit_sampling',
             'benchmark_patches', 'review_patch_errors'):
    old = importlib.import_module(f'{sys.argv[1]}.{name}')
    new = importlib.import_module(f'{sys.argv[2]}.{name}')
    assert old is new, name
    assert old.__name__ == f'methods.manu_unet.{name}', name
''', first, second],
        cwd=ROOT, check=True, timeout=30,
    )


def test_old_file_command_and_method_module_preview_the_same_runs(tmp_path):
    args = ['--patch', '128', '--output-root', str(tmp_path / 'comparison')]
    old = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/train_patch_comparison.py'), *args],
        cwd=tmp_path, check=True, capture_output=True, text=True, timeout=30,
    )
    new = subprocess.run(
        [sys.executable, '-m', 'methods.manu_unet.train_patch_comparison', *args],
        cwd=ROOT, check=True, capture_output=True, text=True, timeout=30,
    )
    assert old.stdout == new.stdout
    assert 'Preview only' in new.stdout
    assert '--patch 128' in new.stdout
    assert not (tmp_path / 'comparison').exists()


def test_analysis_report_hashes_source_and_compatibility_paths():
    recorded = provenance()['source_sha256']
    for path in ('methods/manu_unet/train.py', 'scripts/train.py', 'scripts/evaluate_segmentation.py'):
        assert recorded[path] == file_hash(ROOT / path)
    assert recorded['methods/manu_unet/train.py'] != recorded['scripts/train.py']
