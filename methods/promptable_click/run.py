"""Fine-tune and evaluate a click-prompted model (SAM 3 or MedSAM2) on one outer fold.

Examples
  # Check inputs and print the plan; loads no model (CPU, seconds):
  python -m methods.promptable_click.run --model medsam2 --fold 0 --data-root data/autopet-v2-lymphoma \\
      --output runs/promptable_click/promptable-fm-lymphoma/medsam2-f0-quick --quick --dry-run

  # Real run on a GPU node (see methods/promptable_click/README.md for the SLURM wrapper):
  python -m methods.promptable_click.run --model sam3 --fold 0 --data-root /data/autopet-v2-lymphoma \\
      --splits /data/splits.json --output /runs/promptable_click/promptable-fm-lymphoma/sam3-f0-s8000 --zero-shot

Rerunning the same command with the same --output resumes training and evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys

from . import core

ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=sorted(core.DEFAULT_STEPS))
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--data-root', type=Path, required=True, help='MODEL INPUT: autopet-v2-lymphoma/<patient>/<exam>/{CTres,SUV,SEG}.nii.gz (raw, or a liver-normalized dataset)')
    p.add_argument('--eval-data-root', type=Path, help='ORIGINAL data for scoring (SUVmax/TMTV); default = --data-root. Required (original SUV) when --data-root is liver-normalized')
    p.add_argument('--pet-window', choices=list(core.PET_WINDOW_MODES), default='suv',
                   help="PET preprocessing candidate: 'suv' (raw), 'liver' (liver-normalized input), 'p99' (per-exam adaptive)")
    p.add_argument('--eval-role', choices=('held_out', 'validation'), default='held_out',
                   help="which patients to score: 'held_out' (final) or 'validation' (preprocessing/hyperparameter selection; never touches held-out)")
    p.add_argument('--splits', type=Path, help='audited splits.json of the U-Net project (must equal the seed rebuild)')
    p.add_argument('--output', type=Path, required=True, help='run directory: one scientific setting per directory')
    p.add_argument('--cache', type=Path, help='slice cache (default <output>/cache; use node-local disk if available)')
    p.add_argument('--unet-pred', type=Path, help='U-Net held-out predictions for this fold (<case>/SEG_pred.nii.gz)')
    p.add_argument('--steps', type=int, default=0, help='0 = model default (SAM 3: 8000, MedSAM2: 4000)')
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--modes', nargs='+', choices=core.CLICK_MODES, help='default: all modes the model supports')
    p.add_argument('--checkpoint', default='', help='model checkpoint (default: backend default)')
    p.add_argument('--zero-shot', action='store_true', help='also run the 3D evaluation before fine-tuning')
    p.add_argument('--skip-finetune', action='store_true', help='zero-shot only: no training, no fine-tuned evaluation')
    p.add_argument('--max-eval-cases', type=int)
    p.add_argument('--quick', action='store_true', help='200 steps, 3 held-out cases: end-to-end check, not a result')
    p.add_argument('--dry-run', action='store_true', help='validate inputs and print the plan; load no model')
    p.add_argument('--accept-source-change', action='store_true',
                   help='resume although this package changed since the run started (recorded in run.json)')
    p.add_argument('--device', default='cuda')
    return p.parse_args(argv)


def git_revision() -> str:
    try:
        rev = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'methods/promptable_click', 'scripts'],
                               cwd=ROOT, capture_output=True, text=True, timeout=10)
        return rev.stdout.strip() + ('+dirty' if dirty.stdout.strip() else '') if rev.returncode == 0 else 'unknown'
    except (OSError, subprocess.SubprocessError):
        return 'unknown'


def versions() -> dict:
    out = {'python': platform.python_version()}
    for name in ('torch', 'transformers', 'numpy', 'nibabel', 'connected-components-3d', 'scipy', 'huggingface-hub'):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def main(argv=None) -> int:
    a = parse_args(argv)
    s = core.Settings(model=a.model, fold=a.fold, steps=a.steps, lr=a.lr, click_modes=tuple(a.modes or ()),
                      zero_shot=a.zero_shot or a.skip_finetune, max_eval_cases=a.max_eval_cases,
                      checkpoint=a.checkpoint, pet_window=a.pet_window, quick=a.quick).resolved()
    eval_root: Path = a.eval_data_root or a.data_root
    # Scoring (SUVmax, TMTV) must use original SUV. Refuse a liver-normalized dataset as the scoring root.
    if core.is_derived(eval_root):
        raise SystemExit(f'{eval_root} is a derived (liver-normalized) dataset; pass --eval-data-root '
                         'pointing at the original autopet-v2-lymphoma so SUVmax/TMTV stay in SUV units')
    if a.pet_window == 'liver' and not core.is_derived(a.data_root):
        print(f'WARNING: --pet-window liver but {a.data_root} has no DERIVED_DATASET.json marker; '
              'is this really the liver-normalized input?')
    cases, folds, split_source = core.load_folds(a.data_root, a.splits, s.seed)
    roles = core.fold_case_ids(cases, folds, s.fold)
    missing = [c for c in cases if not all((root / c / f).is_file()
                                           for f in ('CTres.nii.gz', 'SUV.nii.gz', 'SEG.nii.gz')
                                           for root in (a.data_root, eval_root))]
    if missing:
        raise SystemExit(f'{len(missing)} examinations lack CTres/SUV/SEG under {a.data_root} or {eval_root}, '
                         f'e.g. {missing[:2]}')
    plan = {'settings': core.asdict(s), 'split_source': split_source,
            'roles': {r: len(v) for r, v in roles.items()},
            'examinations': len(cases), 'patients': len({c.split('/')[0] for c in cases}),
            'skip_finetune': a.skip_finetune, 'eval_role': a.eval_role,
            'data_root': str(a.data_root), 'eval_data_root': str(eval_root),
            'output': str(a.output), 'unet_pred': str(a.unet_pred) if a.unet_pred else None}
    print(json.dumps(plan, indent=2))
    if a.dry_run:
        print('Dry run: inputs verified; no model loaded and nothing written.')
        return 0

    out: Path = a.output
    record = {'settings': core.asdict(s), 'split_source': split_source, 'roles': roles,
              'sources': core.source_hashes(ROOT), 'git': git_revision(), 'versions': versions(),
              'skip_finetune': a.skip_finetune, 'eval_role': a.eval_role,
              'data_root': str(a.data_root.resolve()),
              'eval_data_root': str(eval_root.resolve()), 'pet_window': s.pet_window,
              'started': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'note': 'Clicks are placed from reference masks: recall/FP are not comparable with automatic models.'}
    core.check_or_write_run_record(out, record, a.accept_source_change)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(out / 'run.log'), logging.StreamHandler(sys.stdout)])
    log = logging.getLogger('promptable_click').info

    from .backends import make_backend
    backend = make_backend(s.model, s.checkpoint, a.device)
    (out / 'model.json').write_text(json.dumps(backend.describe(), indent=2))
    log(f'{backend.name}: {backend.describe()}')

    cache_dir = a.cache or out / 'cache'
    train_cache = [core.cache_case(a.data_root, cache_dir, c, s.pet_window) for c in roles['train']]
    val_cache = [core.cache_case(a.data_root, cache_dir, c, s.pet_window) for c in roles['validation']]
    train_lesions, val_lesions = core.index_lesions(train_cache), core.index_lesions(val_cache)
    log(f'fold {s.fold}: {len(train_lesions)} training and {len(val_lesions)} inner-validation lesions')

    # Sanity check on the longest validation lesion: our decode must match the official post-processing.
    (ci, g), slices = max(val_lesions.items(), key=lambda kv: len(kv[1]))
    i = slices[len(slices) // 2]
    target = core.np.asarray(val_cache[ci]['lab'][i]) == g
    check = backend.sanity_check(core.np.asarray(val_cache[ci]['rgb'][i]), core.center_click(target), target)
    (out / 'sanity_check.json').write_text(json.dumps(check, indent=2))
    log(f'sanity check (zero-shot): {check}')
    if check['agreement_with_official'] < 0.9:
        raise SystemExit('embed/decode disagree with the official predictor; not training')

    eval_ids = roles[a.eval_role]
    if a.eval_role == 'validation' and not a.skip_finetune:
        log('WARNING: --eval-role validation with fine-tuning on; the checkpoint is SELECTED on these same '
            'patients, so their scores are optimistic. Use --skip-finetune for clean preprocessing selection.')
    results = {}
    if s.zero_shot:
        results.update(core.run_evaluation(backend, s, a.data_root, eval_ids, out, 'zero_shot', log, eval_root))
    if not a.skip_finetune:
        best = core.finetune(backend, s, train_cache, train_lesions, val_cache, val_lesions, out, log)
        log(f'best inner-validation 2D click Dice {best:.4f}')
        import torch
        backend.load_trainable_state(torch.load(out / 'trainable_best.pt'))
        results.update(core.run_evaluation(backend, s, a.data_root, eval_ids, out, 'finetuned', log, eval_root))

    ids = eval_ids[:s.max_eval_cases] if s.max_eval_cases else eval_ids
    baselines = {}
    if a.unet_pred:
        unet = core.evaluate_saved_masks(eval_root, a.unet_pred, ids)
        if unet is None:
            log(f'U-Net predictions incomplete under {a.unet_pred}: U-Net column left out')
        else:
            baselines['U-Net 128³ (automatic)'] = unet
    core.write_table(out / 'comparison.csv', core.comparison_table(results, baselines))
    (out / 'COMPLETE').write_text(datetime.now(timezone.utc).isoformat(timespec='seconds'))
    log(f'done: {out / "comparison.csv"}')
    log('Recall/FP of click models use reference-guided clicks and are not comparable with automatic detection.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
