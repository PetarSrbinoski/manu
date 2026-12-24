"""Second-stage judge on LesionTracer candidates (see README.md).

  probabilities -> lesion probability maps from a saved LesionTracer checkpoint (GPU)
  candidates    -> candidate table, features, reference labels, threshold sweep (CPU)
  baselines     -> threshold / logistic regression / gradient boosting scores, patient-grouped (CPU)
  medgemma      -> zero-shot MedGemma score per candidate (GPU)
  evaluate      -> every judge against LesionTracer alone (CPU)

The default role is inner validation. Held-out examinations need --role held_out --final.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from methods.lesiontracer import dataset as ds  # noqa: E402
from methods.medgemma_filter import candidates as cand, judges  # noqa: E402
from methods.medgemma_filter.medgemma import MODEL_ID, MedGemma, score_exam  # noqa: E402
from methods.medgemma_filter.probabilities import predict  # noqa: E402
from methods.medgemma_filter.render import LAYOUTS, PET_MODES  # noqa: E402

SWEEP = (0.5, 0.3, 0.2, 0.1, 0.05)


def write_json(path: Path, obj) -> None:
    tmp = path.with_name('tmp_' + path.name)
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def claim(out: Path, settings: dict) -> None:
    """A directory belongs to one set of settings; resuming with others is refused."""
    out.mkdir(parents=True, exist_ok=True)
    settings, path = json.loads(json.dumps(settings)), out / 'settings.json'
    if path.exists():
        if json.loads(path.read_text()) != settings:
            raise SystemExit(f'{out} was made with other settings; use a new directory')
    else:
        write_json(path, settings)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original(root: Path) -> Path:
    if (root / 'DERIVED_DATASET.json').exists():
        raise SystemExit(f'{root} is a derived model-input dataset; features and scoring need the original SUV')
    return root


def select(a) -> tuple[list[dict], str]:
    if a.role == 'held_out' and not a.final:
        raise SystemExit('held-out examinations are for the final evaluation only; add --final if this is it')
    manifest = ds.load_manifest(a.splits)
    cases = ds.fold_roles(manifest, a.fold)[a.role]
    return (cases[:a.limit] if a.limit else cases), manifest['identity']


def cmd_probabilities(a):
    cases, identity = select(a)
    model = (a.lesiontracer_run / 'results' / ds.dataset_name(a.fold) /
             f'{a.trainer}__{ds.PLANS_NAME}__{ds.CONFIGURATION}')
    # checkpoint_final appears only when training has ended; until then checkpoint_best can still change.
    for name in ('checkpoint_final.pth', a.checkpoint):
        if not (model / 'fold_0' / name).is_file():
            raise SystemExit(f'fold {a.fold} is not finished: no {model / "fold_0" / name}')
    derived = a.data_root / 'DERIVED_DATASET.json'
    meta = {'fold': a.fold, 'role': a.role, 'split_identity': identity, 'trainer': a.trainer,
            'model_input': json.loads(derived.read_text())['kind'] if derived.exists() else 'original SUV'}
    print(json.dumps(predict(cases, a.data_root, a.output, model, a.checkpoint, meta, a.device), indent=2))


def cmd_candidates(a):
    cases, identity = select(a)
    root = original(a.data_root)
    source = json.loads((a.probabilities / 'provenance.json').read_text())['identity']
    if (source['fold'], source['role'], source['split_identity']) != (a.fold, a.role, identity):
        raise SystemExit('the probability maps belong to another fold, role or split')
    missing = [c['id'] for c in cases if not (a.probabilities / f"{c['id']}.nii.gz").is_file()]
    if missing:
        raise SystemExit(f'{len(missing)} probability maps missing, e.g. {missing[0]}')
    claim(a.output, {'stage': 'candidates', 'fold': a.fold, 'role': a.role, 'limit': a.limit, 't_low': a.t_low,
                     'min_extra_ml': a.min_extra_ml, 'probabilities': source})
    if (a.output / 'exams.json').exists():
        print('candidates already complete')
        return
    rows, exams, sweeps = [], [], []
    for c in cases:
        done = a.output / f"{c['id']}.json"
        if done.exists():
            part = json.loads(done.read_text())
        else:
            exam = cand.load_exam(c, root, a.probabilities / f"{c['id']}.nii.gz")
            labels, kinds = cand.find(exam['prob'], a.t_low, exam['voxel_ml'], a.min_extra_ml)
            r, e = cand.describe(c, exam, labels, kinds)
            nib.save(nib.Nifti1Image(labels, exam['affine']), a.output / f"{c['id']}_candidates.nii.gz")
            part = {'rows': r, 'exam': e, 'sweep': cand.sweep(exam['prob'], exam['seg'], exam['voxel_ml'], SWEEP,
                                                              min_extra_ml=a.min_extra_ml)}
            write_json(done, part)
            print(f"candidates {c['id']}: {len(r)}", flush=True)
        rows += part['rows']
        exams.append(part['exam'])
        sweeps += part['sweep']
    if not rows:
        raise SystemExit('no candidates at all')
    pd.DataFrame(rows).to_csv(a.output / 'candidates.csv', index=False)
    s = pd.DataFrame(sweeps).groupby('t_low', as_index=False).sum().sort_values('t_low', ascending=False)
    s['reachable_recall'] = s['reachable_lesions'] / s['reference_lesions']
    s['false_ml_per_exam'] = s['false_ml'] / len(exams)
    s.to_csv(a.output / 'threshold_sweep.csv', index=False)
    print(s.to_string(index=False))
    write_json(a.output / 'exams.json', exams)          # written last: marks the stage complete


def read_candidates(path: Path) -> tuple[pd.DataFrame, list[dict]]:
    if not (path / 'exams.json').exists():
        raise SystemExit(f'{path} is not a finished candidates directory')
    table = pd.read_csv(path / 'candidates.csv', dtype={'reference_ids': str, 'hot': str}, keep_default_na=False)
    return table, json.loads((path / 'exams.json').read_text())


def cmd_baselines(a):
    table, exams = read_candidates(a.candidates)
    groups = judges.patient_groups([e['patient'] for e in exams])
    claim(a.output, {'stage': 'baselines', 'candidates_sha256': digest(a.candidates / 'candidates.csv')})
    out = pd.DataFrame({'candidate_id': table['candidate_id'], 'probability': table['prob_max'],
                        'logistic': judges.out_of_fold(table, judges.Logistic, groups),
                        'boosting': judges.out_of_fold(table, judges.Boosting, groups)})
    out.to_csv(a.output / 'scores.csv', index=False)
    print(f'wrote {a.output / "scores.csv"}')


def cmd_medgemma(a, factory=None):
    table, exams = read_candidates(a.candidates)
    root = original(a.data_root)
    claim(a.output, {'stage': 'medgemma', 'candidates_sha256': digest(a.candidates / 'candidates.csv'),
                     'model': a.model_id, 'requested_revision': a.revision, 'pet_mode': a.pet_mode,
                     'layout': a.layout, 'training': 'none (zero-shot)', 'limit': a.limit,
                     'code': {n: digest(Path(__file__).with_name(n)) for n in ('render.py', 'medgemma.py')}})
    model = factory() if factory else MedGemma(a.model_id, a.revision, a.device)
    claim(a.output / 'model', {'revision': model.revision})   # a changed "main" cannot mix two models in one file
    for e in exams[:a.limit or None]:
        rows = table[table['case'] == e['case']].to_dict('records')
        if not rows:
            continue
        exam = cand.load_exam({'id': e['case'], 'patient': e['patient'], 'exam': e['exam']}, root,
                              a.probabilities / f"{e['case']}.nii.gz")
        labels = np.asarray(nib.load(a.candidates / f"{e['case']}_candidates.nii.gz").dataobj).astype(np.int32)
        n = score_exam(model, exam, labels, rows, e['liver_median_suv'], a.pet_mode, a.layout,
                       a.output / 'scores.csv', a.output / 'examples', a.examples)
        print(f"medgemma {e['case']}: {n} scored", flush=True)
    if not a.limit:
        (a.output / 'COMPLETE').write_text('')


def cmd_evaluate(a):
    table, exams = read_candidates(a.candidates)
    sha, scores, mass = digest(a.candidates / 'candidates.csv'), {}, {}
    for path in a.scores:
        if json.loads((path / 'settings.json').read_text())['candidates_sha256'] != sha:
            raise SystemExit(f'{path} was scored on another candidate table')
        s = table[['candidate_id']].merge(pd.read_csv(path / 'scores.csv'), on='candidate_id', how='left',
                                          validate='one_to_one')
        if 'score' in s:
            scores[path.name] = s['score'].to_numpy(float)
            mass[path.name] = float(s['letter_mass'].median())
        else:
            for name in s.columns.drop('candidate_id'):
                scores[name] = s[name].to_numpy(float)
    report, curves = judges.evaluate(table, exams, scores)
    settings = json.loads((a.candidates / 'settings.json').read_text())
    report = {'fold': settings['fold'], 'role': settings['role'], 't_low': settings['t_low'],
              'limit': settings['limit'], 'median_letter_mass': mass, **report}
    a.output.mkdir(parents=True, exist_ok=False)
    for name, c in curves.items():
        c.to_csv(a.output / f'curve_{name}.csv', index=False)
    text = markdown(report)
    (a.output / 'REPORT.md').write_text(text, encoding='utf-8')
    write_json(a.output / 'report.json', report)
    print(f'wrote {a.output / "REPORT.md"}')


def _number(v, digits=3) -> str:
    return '-' if v is None else f'{v:.{digits}f}'


def _row(name: str, m: dict, extra: str = '') -> str:
    return (f"| {name} | {_number(m['dice'])} | {_number(m['recall_ge_0.1ml'])} | {_number(m['fp_ml_per_exam'], 1)} | "
            f"{_number(m['fp_count_per_exam'], 1)} | {_number(m['precision'])} |{extra}")


def markdown(r: dict) -> str:
    head = '| System | Dice | Lesion recall (>= 0.1 mL) | FP mL/exam | FP/exam | Precision |'
    lines = [f"# Judge comparison: fold {r['fold']}, {r['role']}", '',
             f"{r['lesiontracer']['examinations']} examinations, {r['candidates']} candidates ({r['true']} true, "
             f"{r['extras']} extras below 0.5), t_low = {r['t_low']}. One fold is exploratory."]
    if r['limit']:
        lines.append(f"**Pipeline check on {r['limit']} examinations, not a result.**")
    lines += ['', head, '|---|---|---|---|---|---|', _row('LesionTracer alone', r['lesiontracer']),
              _row('Keep every candidate', r['keep_everything']), _row('Perfect judge (ceiling)', r['perfect_judge']),
              '', '| Judge | AUROC | Average precision |', '|---|---|---|']
    lines += [f"| {n} | {_number(j['auroc'])} | {_number(j['average_precision'])} |" for n, j in r['judges'].items()]
    titles = {'fp_matched': 'Most lesions found, with no more FP volume than LesionTracer',
              'recall_matched': 'Least FP volume, losing at most 2 points of recall'}
    for rule, title in titles.items():
        lines += ['', f'## {title}', '', 'Each threshold was chosen on the other patient groups, so the target can be '
                  'missed slightly. Differences are judge minus LesionTracer, with 95% patient-bootstrap intervals.', '',
                  head + ' Recall difference | FP mL difference |', '|---|---|---|---|---|---|---|---|']
        for n, j in r['judges'].items():
            ci = j[rule]['difference_ci95']
            cells = ['-' if ci[k] is None else f'[{ci[k][0]:+.{d}f}, {ci[k][1]:+.{d}f}]'
                     for k, d in (('recall_ge_0.1ml', 3), ('fp_ml_per_exam', 1))]
            lines.append(_row(n, j[rule], f' {cells[0]} | {cells[1]} |'))
    if r['median_letter_mass']:
        lines += ['', 'Median probability MedGemma gave to the letters A or B (low = instruction not followed): ' +
                  ', '.join(f'{k} {v:.2f}' for k, v in r['median_letter_mass'].items())]
    return '\n'.join(lines) + '\n'


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add(name, fn, cases=False, limit=False):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument('--output', type=Path, required=True)
        if cases:
            s.add_argument('--fold', type=int, choices=range(5), required=True)
            s.add_argument('--role', choices=('validation', 'held_out'), default='validation')
            s.add_argument('--final', action='store_true', help='required for held-out examinations')
            s.add_argument('--splits', type=Path, required=True)
            s.add_argument('--data-root', type=Path, required=True)
        if cases or limit:
            s.add_argument('--limit', type=int, default=0, help='pipeline check: first N examinations')
        return s

    s = add('probabilities', cmd_probabilities, cases=True)
    s.add_argument('--lesiontracer-run', type=Path, required=True)
    s.add_argument('--trainer', default='autoPET3_Trainer_MANU_e500es')
    s.add_argument('--checkpoint', default='checkpoint_best.pth')
    s.add_argument('--device', default='cuda')
    s = add('candidates', cmd_candidates, cases=True)
    s.add_argument('--probabilities', type=Path, required=True)
    s.add_argument('--t-low', type=float, default=0.1)
    s.add_argument('--min-extra-ml', type=float, default=0.1)
    s = add('baselines', cmd_baselines)
    s.add_argument('--candidates', type=Path, required=True)
    s = add('medgemma', cmd_medgemma, limit=True)
    s.add_argument('--candidates', type=Path, required=True)
    s.add_argument('--probabilities', type=Path, required=True)
    s.add_argument('--data-root', type=Path, required=True)
    s.add_argument('--model-id', default=MODEL_ID)
    s.add_argument('--revision')
    s.add_argument('--pet-mode', choices=PET_MODES, default='suv')
    s.add_argument('--layout', choices=LAYOUTS, default='panel')
    s.add_argument('--device', default='cuda')
    s.add_argument('--examples', type=int, default=2, help='save this many example inputs per examination')
    s = add('evaluate', cmd_evaluate)
    s.add_argument('--candidates', type=Path, required=True)
    s.add_argument('--scores', type=Path, nargs='+', required=True)
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    a.fn(a)


if __name__ == '__main__':
    main()
