"""Run the staged MedGemma → SAM 3 PET/CT pilot on a local machine."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import sys
import time

from methods.manu_unet.training_runtime import atomic_json, file_hash
from .geometry import CT, PET, REFERENCE, Exam
from .inference import localize_exam, segment_seeds, validated_seeds
from .models import MEDGEMMA, SAM3, SNAPSHOTS, load_medgemma, load_sam3, snapshot


RECIPE = {'max_slices': 20, 'min_suv_fraction': 0.25, 'dilate_pixels': 7}
STAGES = ('localize', 'segment', 'oracle')


def read_json(path):
    return json.loads(path.read_text())


def inventory(args):
    root = args.data_root
    if args.splits:
        from scripts.analysis_common import load_splits
        from methods.manu_unet.training_data import FILES, fold_cases

        cases, manifest = load_splits(args.splits)
        selected = fold_cases(cases, manifest, args.fold)[args.role]
        return {c.id: dict(zip(FILES, c.hashes, strict=True)) for c in selected}
    case_ids = args.case or sorted({p.parent.relative_to(root).as_posix()
                                   for name in (PET, CT) for p in root.glob(f'*/*/{name}')})
    if not case_ids:
        raise ValueError(f'No PET/CT examinations found under {root}')
    for case_id in case_ids:
        if (not re.fullmatch(r'[^/\\]+/[^/\\]+', case_id)
                or any(part in ('.', '..') for part in case_id.split('/'))):
            raise ValueError(f'Expected a patient/exam identifier: {case_id!r}')
    return dict.fromkeys(case_ids)


def check_paths(root, work):
    if work == root or work.is_relative_to(root) or root.is_relative_to(work):
        raise ValueError('Keep the work directory separate from the data root')


def run_stage(args, cases, *, medgemma=load_medgemma, sam3=load_sam3):
    work = args.work_dir
    stage = args.command
    project = Path(__file__).resolve().parents[2]
    sources = [*Path(__file__).parent.glob('*.py'), Path(__file__).with_name('requirements.lock'),
               project / 'methods/promptable_click/core.py', project / 'methods/promptable_click/backends.py',
               project / 'scripts/segmentation_metrics.py']
    settings = {'schema': 1, 'data_root': str(args.data_root), 'cases': sorted(cases),
                'audited_hashes': cases if args.splits else None,
                'split_sha256': file_hash(args.splits) if args.splits else None,
                'fold': args.fold, 'role': args.role, 'stride': args.stride,
                'model_revisions': {key: value[0] for key, value in SNAPSHOTS.items()},
                'propagation': RECIPE,
                'source_sha256': {p.relative_to(project).as_posix(): file_hash(p) for p in sorted(sources)}}
    config = work / 'recipe.json'
    if config.exists() and read_json(config) != settings:
        raise ValueError('Work directory already has a different recipe, code version or case list')
    if not config.exists():
        atomic_json(config, settings)
    stage_dir = work / stage
    report_path = stage_dir / 'status.json'
    if stage == 'segment':
        local_status = work / 'localize/status.json'
        if not local_status.is_file() or read_json(local_status)['status'] != 'complete':
            raise ValueError('Finish localization successfully before segmentation')
        local_cases = read_json(local_status)['cases']
    model = None
    load_error = None
    loader = medgemma if stage == 'localize' else sam3

    def get_model():
        nonlocal model, load_error
        if load_error is not None:
            raise RuntimeError(load_error)
        if model is None:
            try:
                model = loader(args.cache_dir)
            except Exception as error:
                load_error = f'Model setup failed: {error}'
                raise RuntimeError(load_error) from error
        return model

    records: dict[str, dict] = {}
    report = {'status': 'running', 'cases': records}
    atomic_json(report_path, report)
    for case_id, expected in cases.items():
        started = time.perf_counter()
        folder = args.data_root / case_id
        dest = stage_dir / case_id
        receipt = dest / 'receipt.json'
        print(f'{stage}: {case_id}', flush=True)
        try:
            exam = Exam.load(folder)
            if expected and any(exam.sources[name] != expected[name] for name in (PET, CT)):
                raise ValueError('PET/CT no longer matches the audited split')
            inputs = {'case_id': case_id, **exam.signature()}
            artifact = dest / ('prompts.json' if stage == 'localize' else 'SEG_pred.nii.gz')
            if stage == 'segment':
                path = work / 'localize' / case_id / 'prompts.json'
                inputs['localization_sha256'] = file_hash(path)
                if inputs['localization_sha256'] != local_cases[case_id]['artifact_sha256']:
                    raise ValueError('Localizations changed after the stage completed')
                localized = read_json(path)
                if localized['exam'] != {'case_id': case_id, **exam.signature()} or localized['schema'] != 1:
                    raise ValueError('Localization identifies a different PET/CT exam or grid')
            elif stage == 'oracle':
                inputs['reference_sha256'] = file_hash(folder / REFERENCE)
                if expected and inputs['reference_sha256'] != expected[REFERENCE]:
                    raise ValueError('Reference no longer matches the audited split')
            if receipt.exists():
                previous = read_json(receipt)
                if previous['inputs'] != inputs or previous['artifact_sha256'] != file_hash(artifact):
                    raise ValueError('Completed artifact or input has changed; use a fresh work directory')
                details = previous
            else:
                if stage == 'localize':
                    localized = localize_exam(exam, get_model(), args.stride, dest / 'overlays')
                    atomic_json(artifact, {'schema': 1, 'exam': inputs, **localized})
                    count = sum(len(row['prompts']) for row in localized['slices'])
                else:
                    if stage == 'segment':
                        seeds = list(validated_seeds(exam, localized, args.stride))
                    else:
                        from .score import oracle_seeds
                        seeds = oracle_seeds(exam, folder / REFERENCE)
                    count = len(seeds)
                    if seeds:
                        backend = get_model()
                        suv, ct = exam.volumes()
                        mask = segment_seeds(suv, ct, seeds, backend, RECIPE)
                        del suv, ct
                    else:
                        import numpy as np
                        mask = exam.display(np.zeros(exam.pet.shape, dtype=bool))
                    exam.save_mask(artifact, mask)
                    del mask
                details = {'inputs': inputs, 'artifact_sha256': file_hash(artifact),
                           'prompts': count, 'elapsed_seconds': time.perf_counter() - started}
                atomic_json(receipt, details)
            records[case_id] = {'status': 'complete', **details}
        except Exception as error:
            records[case_id] = {'status': 'failed', 'error': str(error)}
            print(f'  ERROR {case_id}: {error}', file=sys.stderr, flush=True)
        atomic_json(report_path, report)
    success = all(record['status'] == 'complete' for record in records.values())
    report['status'] = 'complete' if success else 'failed'
    atomic_json(report_path, report)
    return 0 if success else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('download', 'smoke', *STAGES, 'score'):
        command = commands.add_parser(name)
        if name != 'score':
            command.add_argument('--cache-dir', type=Path, required=True)
        if name in ('download', 'smoke'):
            command.add_argument('--model', choices=('medgemma', 'sam3'), required=True)
        if name == 'download':
            command.add_argument('--local-only', action='store_true', help='Check the cached snapshot without downloading')
        if name == 'score' or name in STAGES:
            command.add_argument('--work-dir', type=Path, required=True)
        if name in STAGES:
            command.add_argument('--data-root', type=Path, required=True)
            group = command.add_mutually_exclusive_group()
            group.add_argument('--case', action='append', help='patient/exam; repeat for an exploratory subset')
            group.add_argument('--splits', type=Path, help='Audited MANU patient split manifest')
            command.add_argument('--fold', type=int, choices=range(5))
            command.add_argument('--role', choices=('validation', 'held_out'))
            command.add_argument('--stride', type=int, default=1, help='Localize every Nth axial slice')
        if name == 'score':
            command.add_argument('--stage', choices=('segment', 'oracle'), default='segment')
            command.add_argument('--output', type=Path, required=True, help='A new scoring directory')
    args = parser.parse_args(argv)
    if args.command == 'download':
        print(snapshot(args.cache_dir, MEDGEMMA if args.model == 'medgemma' else SAM3,
                       download=not args.local_only))
        return 0
    if args.command == 'smoke':
        from .smoke import smoke
        smoke(args.cache_dir, args.model)
        return 0
    args.work_dir = args.work_dir.resolve()
    if args.command in STAGES:
        if args.stride < 1:
            parser.error('--stride must be positive')
        if bool(args.splits) != (args.fold is not None) or bool(args.splits) != bool(args.role):
            parser.error('--splits, --fold and --role must be supplied together')
        args.data_root = args.data_root.resolve(strict=True)
        check_paths(args.data_root, args.work_dir)
        cases = inventory(args)
        args.work_dir.mkdir(parents=True, exist_ok=True)
    with (args.work_dir / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == 'score':
            from .score import score
            score(args.work_dir, args.stage, args.output)
            return 0
        return run_stage(args, cases)


if __name__ == '__main__':
    sys.exit(main())
