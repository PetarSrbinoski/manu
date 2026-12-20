"""Per-outer-fold nnU-Net datasets for LesionTracer training on the MANU patient folds.

Each outer fold k gets its own nnU-Net raw dataset holding only that fold's training and
inner-validation examinations. Held-out examinations are never placed in it, so the nnU-Net
fingerprint (which samples intensities inside reference lesions to set the CT-normalization
constants of both channels) and every training step see no held-out data. Held-out images are
linked into a separate inference folder.

Pure-Python logic (no nnunetv2 import) so that it is testable on CPU with synthetic fixtures.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

REPO_ROOT = Path(__file__).resolve().parents[2]
# The winner's nnU-Net fork: vendored checkout locally, /opt/autopet-3-submission in the container.
VENDORED = Path(os.environ.get('LESIONTRACER_REPO', REPO_ROOT / 'autopet-3-submission'))
VENDORED_COMMIT = '257afc3b197f8648ab5ba5e1755adabf45a3028a'
TEMPLATE_PLANS = VENDORED / 'nnunetv2/architecture/nnUNetResEncUNetLPlansMultiTalent.json'
ORGAN_LABELS = VENDORED / 'nnunetv2/preprocessing/organ_extraction/autopet3_organ_labels'
PLANS_NAME = 'nnUNetResEncUNetLPlansMultiTalent'
CONFIGURATION = '3d_fullres'
SMOKE_CONFIGURATION = '3d_fullres_smoke'

# MANU source files -> nnU-Net channel order of LesionTracer (0 = CT, 1 = PET/SUV).
SOURCE = {'ct': 'CTres.nii.gz', 'pet': 'SUV.nii.gz', 'seg': 'SEG.nii.gz'}
# Label values of the shipped organ masks (predict_and_extract_organs.py mapping).
ORGANS = {'background': 0, 'spleen': 1, 'kidneys': 2, 'liver': 3, 'urinary_bladder': 4, 'lungs': 5,
          'brain': 6, 'heart': 7, 'stomach': 8, 'prostate': 9, 'head_glands': 10}
# Native autoPET grid, (z, y, x) as nnU-Net stores spacing.
NATIVE_SPACING = (3.0, 2.0364201068878174, 2.0364201068878174)


def lesion_dataset_id(fold: int, base: int = 500) -> int:
    return base + fold


def organ_dataset_id(fold: int, base: int = 500) -> int:
    return base + 10 + fold


def dataset_name(fold: int, organs: bool = False, base: int = 500) -> str:
    if organs:
        return f'Dataset{organ_dataset_id(fold, base):03d}_MANULymphomaOrgansF{fold}'
    return f'Dataset{lesion_dataset_id(fold, base):03d}_MANULymphomaF{fold}'


def nnunet_id(patient: str, exam: str) -> str:
    """Stable identifier without spaces: patient plus a short hash of the examination folder."""
    return f'{patient}_{hashlib.sha1(exam.encode()).hexdigest()[:8]}'


def organ_label_path(patient: str, exam: str, root: Path = ORGAN_LABELS) -> Path:
    # Shipped files are named fdg_<patient hash>_<examination folder>.nii.gz
    return root / f"fdg_{patient.removeprefix('PETCT_')}_{exam}.nii.gz"


def load_manifest(path: Path) -> dict:
    manifest = json.loads(Path(path).read_text())
    for key in ('cases', 'folds', 'patient_folds', 'identity'):
        if key not in manifest:
            raise ValueError(f'split manifest lacks {key!r}: {path}')
    if len(manifest['folds']) != 5:
        raise ValueError('expected five outer folds')
    patients = {c['patient'] for c in manifest['cases']}
    for k, roles in enumerate(manifest['folds']):
        groups = [set(roles[r]) for r in ('train', 'validation', 'held_out')]
        if any(not g for g in groups) or sum(map(len, groups)) != len(set.union(*groups)) \
                or set.union(*groups) != patients:
            raise ValueError(f'fold {k}: patient overlap, missing patients or empty role')
        if set(roles['held_out']) != {p for p, f in manifest['patient_folds'].items() if f == k}:
            raise ValueError(f'fold {k}: held-out patients disagree with patient_folds')
    ids = [nnunet_id(c['patient'], c['exam']) for c in manifest['cases']]
    if len(set(ids)) != len(ids):
        raise ValueError('nnU-Net identifier collision')
    return manifest


def fold_roles(manifest: dict, fold: int) -> dict[str, list[dict]]:
    """Examinations per role ('train', 'validation', 'held_out'), each with its nnU-Net id."""
    roles = manifest['folds'][fold]
    out = {}
    for role in ('train', 'validation', 'held_out'):
        patients = set(roles[role])
        out[role] = sorted(({**c, 'id': nnunet_id(c['patient'], c['exam'])}
                            for c in manifest['cases'] if c['patient'] in patients), key=lambda c: c['id'])
    return out


def _link(src: Path, dst: Path, mode: str) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        raise FileExistsError(f'{dst} exists and points elsewhere')
    if mode == 'symlink':
        os.symlink(src.resolve(), dst)
    elif mode == 'copy':
        shutil.copy2(src, dst)
    else:
        raise ValueError(mode)


def _dataset_json(n: int, organs: bool) -> dict:
    labels = ORGANS if organs else {'background': 0, 'lesion': 1}
    # LesionTracer normalizes both channels with CTNormalization; the names only document order.
    return {'channel_names': {'0': 'CT', '1': 'PET'}, 'labels': labels, 'numTraining': n,
            'file_ending': '.nii.gz', 'overwrite_image_reader_writer': 'SimpleITKIO'}


def write_raw_datasets(manifest: dict, fold: int, data_root: Path, nnunet_raw: Path, heldout_dir: Path,
                       organ_root: Path = ORGAN_LABELS, base: int = 500, mode: str = 'symlink',
                       limit: dict | None = None) -> dict:
    """Write the lesion and organ raw datasets (train + inner validation) and the held-out folder.

    ``limit`` (smoke tests only) caps the number of examinations per role, e.g. {'train': 2}.
    """
    roles = fold_roles(manifest, fold)
    if limit:
        roles = {r: cases[:limit.get(r, len(cases))] for r, cases in roles.items()}
    development = roles['train'] + roles['validation']
    lesion = Path(nnunet_raw) / dataset_name(fold, base=base)
    organ = Path(nnunet_raw) / dataset_name(fold, organs=True, base=base)
    for c in development:
        exam = Path(data_root) / c['patient'] / c['exam']
        for root in (lesion, organ):
            _link(exam / SOURCE['ct'], root / 'imagesTr' / f"{c['id']}_0000.nii.gz", mode)
            _link(exam / SOURCE['pet'], root / 'imagesTr' / f"{c['id']}_0001.nii.gz", mode)
        _link(exam / SOURCE['seg'], lesion / 'labelsTr' / f"{c['id']}.nii.gz", mode)
        _link(organ_label_path(c['patient'], c['exam'], organ_root), organ / 'labelsTr' / f"{c['id']}.nii.gz", mode)
    for c in roles['held_out']:
        exam = Path(data_root) / c['patient'] / c['exam']
        _link(exam / SOURCE['ct'], Path(heldout_dir) / 'images' / f"{c['id']}_0000.nii.gz", mode)
        _link(exam / SOURCE['pet'], Path(heldout_dir) / 'images' / f"{c['id']}_0001.nii.gz", mode)
    for root, organs in ((lesion, False), (organ, True)):
        (root / 'dataset.json').write_text(json.dumps(_dataset_json(len(development), organs), indent=2))
    record = {'fold': fold, 'split_identity': manifest['identity'], 'lesion_dataset': lesion.name,
              'organ_dataset': organ.name, 'limit': limit,
              'roles': {r: [{k: c[k] for k in ('id', 'patient', 'exam')} for c in cs] for r, cs in roles.items()}}
    for path in (lesion / 'manu_fold.json', Path(heldout_dir) / 'manu_fold.json'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
    return record


def splits_final(record: dict) -> list[dict]:
    """nnU-Net fold 0 of the per-fold dataset = MANU inner split (train vs inner validation)."""
    return [{'train': [c['id'] for c in record['roles']['train']],
             'val': [c['id'] for c in record['roles']['validation']]}]


def plans_from_fingerprint(fingerprint: dict, name: str, template: Path = TEMPLATE_PLANS,
                           smoke_patch: int | None = None) -> dict:
    """LesionTracer plans with this fold's dataset name and intensity statistics.

    Everything that defines the method (architecture, 192^3 patch, native spacing, normalization
    schemes, resampling) is kept from the shipped plans. Only the dataset name and the
    foreground intensity properties, which come from the fold's training cases, are replaced.
    """
    plans = json.loads(Path(template).read_text())
    spacings = fingerprint['spacings']
    for s in spacings:
        if any(abs(a - b) > 1e-3 for a, b in zip(s, NATIVE_SPACING)):
            raise ValueError(f'case spacing {s} differs from the native autoPET grid {NATIVE_SPACING}')
    plans['dataset_name'] = name
    plans['foreground_intensity_properties_per_channel'] = copy.deepcopy(
        fingerprint['foreground_intensity_properties_per_channel'])
    shapes = sorted(fingerprint['shapes_after_crop'], key=lambda s: s[0])
    plans['original_median_shape_after_transp'] = list(shapes[len(shapes) // 2])
    plans['manu'] = {'template': str(Path(template).relative_to(REPO_ROOT)) if Path(template).is_relative_to(REPO_ROOT)
                     else str(template), 'vendored_commit': VENDORED_COMMIT,
                     'replaced': ['dataset_name', 'foreground_intensity_properties_per_channel',
                                  'original_median_shape_after_transp']}
    if smoke_patch:
        plans['configurations'][SMOKE_CONFIGURATION] = {
            'inherits_from': CONFIGURATION, 'patch_size': [smoke_patch] * 3, 'batch_size': 1}
    return plans


def evaluation_manifest(record: dict, data_root: Path, prediction_dir: Path) -> list[dict]:
    """Records for scripts/evaluate_segmentation.py --manifest (held-out examinations only)."""
    out = []
    for c in record['roles']['held_out']:
        exam = Path(data_root) / c['patient'] / c['exam']
        out.append({'case_id': f"{c['patient']}/{c['exam']}", 'patient': c['patient'],
                    'reference': str(exam / SOURCE['seg']), 'pet': str(exam / SOURCE['pet']),
                    'prediction': str(Path(prediction_dir) / f"{c['id']}.nii.gz")})
    return out
