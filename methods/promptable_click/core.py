"""Model-agnostic parts of the click-prompted workflow.

Ported from the supervisors' Colab notebooks (prof_input/sam3_click_finetune.ipynb and
prof_input/medsam2_click_finetune.ipynb). The scientific rules are unchanged: RGB slice encoding,
simulated clicks, propagation, training sampler, loss and checkpoint selection. Colab-only parts
(Drive, downloads, display) are removed and the project's own metric code is imported instead of copied.

A backend (see backends.py) supplies embed/decode for one model. Everything here works with any
object that has the Backend interface, so CPU tests use a fake backend.
"""
from __future__ import annotations

from collections import OrderedDict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Callable, Protocol

import cc3d
import nibabel as nib
import numpy as np
from scipy import ndimage

from scripts import segmentation_metrics as segm

SEED = 20261006               # same seed as config.SEED and the U-Net split
INNER_VALIDATION_FRACTION = 0.20
CLICK_MODES = ('one_click_propagate', 'click_every_slice', 'memory_propagate')
DEFAULT_STEPS = {'sam3': 8000, 'medsam2': 4000}
# PET preprocessing candidates -- the "menu" selected per model on INNER VALIDATION (see the study plan).
# Each mode yields a (R-channel max, B-channel max) display window for to_rgb; the ratio ~0.25 (lesion
# range : very-hot range) is kept from the notebook.
#   suv   : fixed 0-5 / 0-20 on raw SUV (notebook default, the "without preprocessing" baseline).
#   liver : fixed 0-2.5 / 0-10, for the liver-normalized input (raw windows / ~2, the cohort median liver
#           SUV), so an exam at the median liver looks like the raw image and only outlier livers differ.
#   p99   : per-EXAM adaptive window from that exam's own SUV (B = 99th percentile of SUV inside the body,
#           R = 0.25x). Air is left out, or it drags the percentile down and saturates the image;
#           scales contrast to each exam's dynamic range. No dataset change; computed at read time.
PET_WINDOW_MODES = ('suv', 'liver', 'p99')
PET_WINDOWS = {'suv': (5.0, 20.0), 'liver': (2.5, 10.0)}   # the fixed modes
# Planned but NOT yet implemented (keep out of a screening job until coded + tested): 'clahe' (contrast
# enhancement on the PET channel), 'gradient' (PET-gradient as the B channel instead of a second window).


def window_for(mode: str, suv: np.ndarray | None = None, ct: np.ndarray | None = None) -> tuple[float, float]:
    """(R max, B max) window for a PET mode. 'p99' needs the exam's SUV and CT; the fixed modes ignore them."""
    if mode in PET_WINDOWS:
        return PET_WINDOWS[mode]
    if mode == 'p99':
        if suv is None or ct is None:
            raise ValueError("window_for('p99') needs the exam SUV and CT")
        body = suv[(ct > -300) & (suv > 0.1)]     # same body rule as methods/medgemma_filter/render.py
        if not body.size:
            raise ValueError('no body voxels for the p99 window')
        p = float(np.percentile(body, 99))
        return (0.25 * p, p)
    raise ValueError(f'unknown PET window mode {mode!r}; choose from {PET_WINDOW_MODES}')


def is_derived(root: Path) -> bool:
    """True if `root` is a model-input dataset built by methods/lesiontracer/livernorm.py (not original SUV)."""
    return (Path(root) / 'DERIVED_DATASET.json').is_file()


@dataclass(frozen=True)
class Settings:
    """Everything that changes results. A run directory refuses to resume with different settings."""
    model: str
    fold: int = 0
    steps: int = 0                         # 0 -> DEFAULT_STEPS[model]
    lr: float = 1e-4
    max_objects: int = 8                   # lesions prompted together on one training slice
    val_every: int = 250
    val_samples: int = 200
    seed: int = SEED
    click_modes: tuple[str, ...] = ()      # () -> all modes the model supports
    zero_shot: bool = False                # also run 3D evaluation before fine-tuning
    max_eval_cases: int | None = None
    prop_min_suv_frac: float = 0.3         # stop when hottest voxel under previous mask < 30% of start SUVmax
    prop_dilate: int = 5                   # propagated mask may grow at most this many pixels per slice
    max_prop: int = 200                    # safety bound on slices per direction
    emb_cache: int = 12                    # slice embeddings kept on the GPU
    checkpoint: str = ''                   # '' -> backend default
    pet_window: str = 'suv'                # PET preprocessing mode; see PET_WINDOW_MODES / window_for
    quick: bool = False

    def window(self, suv: np.ndarray | None = None, ct: np.ndarray | None = None) -> tuple[float, float]:
        return window_for(self.pet_window, suv, ct)

    def resolved(self) -> 'Settings':
        if self.model not in DEFAULT_STEPS:
            raise ValueError(f'unknown model {self.model!r}; choose from {sorted(DEFAULT_STEPS)}')
        if self.pet_window not in PET_WINDOW_MODES:
            raise ValueError(f'unknown pet_window {self.pet_window!r}; choose from {PET_WINDOW_MODES}')
        if not 0 <= self.fold < 5:
            raise ValueError('fold must be 0-4')
        values = asdict(self)
        values['click_modes'] = tuple(values['click_modes'])
        if not values['click_modes']:
            values['click_modes'] = CLICK_MODES if self.model == 'medsam2' else CLICK_MODES[:2]
        unknown = set(values['click_modes']) - set(CLICK_MODES)
        if unknown:
            raise ValueError(f'unknown click modes {sorted(unknown)}')
        if 'memory_propagate' in values['click_modes'] and self.model != 'medsam2':
            raise ValueError('memory_propagate needs MedSAM2 (SAM 3 tracker memory is not wired here)')
        if not values['steps']:
            values['steps'] = DEFAULT_STEPS[self.model]
        if self.quick:   # notebook QUICK_TEST: end-to-end check only, never a result
            values.update(steps=200, val_every=100, val_samples=50, max_eval_cases=3)
        return Settings(**values)


class Backend(Protocol):
    name: str
    supports_memory: bool

    def trainable_parameters(self) -> list: ...
    def embed(self, rgb: np.ndarray): ...
    def decode(self, emb, points: list[list[float]], H: int, W: int): ...
    def trainable_state(self) -> dict: ...
    def load_trainable_state(self, state: dict) -> None: ...


# ----------------------------------------------------------------------------- data and folds

def rebuild_folds(cases: list[str], seed: int = SEED, inner_fraction: float = INNER_VALIDATION_FRACTION) -> list[dict]:
    """Same assignment as methods/manu_unet/training_data.py:load_or_create_splits (patient IDs + seed only)."""
    patients = sorted({c.split('/')[0] for c in cases})
    random.Random(seed).shuffle(patients)
    assignments = {p: i % 5 for i, p in enumerate(patients)}
    folds = []
    for fold in range(5):
        remaining = sorted(p for p in patients if assignments[p] != fold)
        random.Random(seed + fold + 1).shuffle(remaining)
        nval = max(1, round(len(remaining) * inner_fraction))
        folds.append({'train': sorted(remaining[nval:]), 'validation': sorted(remaining[:nval]),
                      'held_out': sorted(p for p in patients if assignments[p] == fold)})
    return folds


def discover_cases(data_root: Path) -> list[str]:
    return sorted(f'{p.parent.parent.name}/{p.parent.name}' for p in Path(data_root).glob('*/*/SEG.nii.gz'))


def load_folds(data_root: Path, splits: Path | None, seed: int = SEED) -> tuple[list[str], list[dict], str]:
    """Returns (case IDs, folds, source). An audited splits.json wins, but must equal the seed rebuild."""
    if splits is not None:
        manifest = json.loads(Path(splits).read_text())
        cases = sorted(f"{c['patient']}/{c['exam']}" for c in manifest['cases'])
        folds = [{r: f[r] for r in ('train', 'validation', 'held_out')} for f in manifest['folds']]
        if rebuild_folds(cases, seed) != folds:
            raise ValueError(f'{splits} differs from the seed-{seed} rebuild; refusing to guess which is right')
        return cases, folds, f'splits:{manifest.get("identity", "unrecorded")}'
    cases = discover_cases(data_root)
    if not cases:
        raise FileNotFoundError(f'no */*/SEG.nii.gz under {data_root}')
    return cases, rebuild_folds(cases, seed), f'rebuilt:seed={seed}'


def fold_case_ids(cases: list[str], folds: list[dict], fold: int) -> dict[str, list[str]]:
    roles = folds[fold]
    out = {r: [c for c in cases if c.split('/')[0] in set(roles[r])] for r in ('train', 'validation', 'held_out')}
    groups = [set(c.split('/')[0] for c in out[r]) for r in out]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError('patient overlap between roles')
    if sum(len(v) for v in out.values()) != len(cases):
        raise ValueError('some examinations are not routed to a role')
    return out


def axial_axis(affine) -> int:
    for i, c in enumerate(nib.aff2axcodes(affine)):
        if c in ('S', 'I'):
            return i
    raise ValueError(f'No superior/inferior axis in {nib.aff2axcodes(affine)}')


def load_case(data_root: Path, cid: str) -> dict:
    folder = Path(data_root) / cid
    pet_img = nib.load(folder / 'SUV.nii.gz')
    suv = pet_img.get_fdata(dtype=np.float32)
    ct = nib.load(folder / 'CTres.nii.gz').get_fdata(dtype=np.float32)
    seg = nib.load(folder / 'SEG.nii.gz').get_fdata(dtype=np.float32) > 0.5
    if not ct.shape == suv.shape == seg.shape:
        raise ValueError(f'{cid}: CT, SUV and SEG shapes differ')
    return dict(id=cid, ct=ct, suv=suv, seg=seg, img=pet_img, axis=axial_axis(pet_img.affine),
                voxel_ml=float(abs(np.linalg.det(pet_img.affine[:3, :3])) / 1000))


def lesion_labels(seg: np.ndarray) -> tuple[np.ndarray, int]:
    # Same 18-connected components as scripts/segmentation_metrics.py.
    labels, n = cc3d.connected_components(np.asfortranarray(seg.astype(np.uint8)),
                                          connectivity=segm.CONNECTIVITY, return_N=True)
    return np.ascontiguousarray(labels), int(n)


def to_rgb(ct2: np.ndarray, suv2: np.ndarray, window: tuple[float, float] = (5.0, 20.0)) -> np.ndarray:
    # R: PET lesion range (0..window[0]), G: CT soft-tissue window (-154..325 HU, as for U-Net),
    # B: PET very-hot range (0..window[1]). window=(5,20) is raw SUV; (2.5,10) is liver-normalized input.
    r_max, b_max = window
    r = np.clip(suv2, 0, r_max) / r_max
    g = (np.clip(ct2, -154, 325) + 154) / 479
    b = np.clip(suv2, 0, b_max) / b_max
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


def center_click(mask2d: np.ndarray) -> list[float]:
    """Simulated user: the most interior point of the lesion on this slice, as SAM [x=column, y=row]."""
    dist = ndimage.distance_transform_edt(np.pad(mask2d, 1))[1:-1, 1:-1]
    r, c = np.unravel_index(int(dist.argmax()), dist.shape)
    return [float(c), float(r)]


def random_click(mask2d: np.ndarray, rng: np.random.Generator) -> list[float]:
    rr, cc = np.nonzero(mask2d)
    i = int(rng.integers(len(rr)))
    return [float(cc[i]), float(rr[i])]


def dice2d(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


# ----------------------------------------------------------------------------- slice cache (training)

def cache_case(data_root: Path, cache_dir: Path, cid: str, pet_window: str = 'suv') -> dict:
    """Lesion-containing slices of one examination as uint8 RGB + int32 lesion labels (memory-mapped).

    The PET window is resolved per exam from `pet_window` (fixed for suv/liver, from the exam's SUV for
    p99) and named in the filename, so caches for different modes never collide on shared node-local scratch.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = lambda kind: cache_dir / f"{cid.replace('/', '__')}.{pet_window}.{kind}.npy"
    if not path('done').exists():
        v = load_case(data_root, cid)
        window = window_for(pet_window, v['suv'], v['ct'])
        labels, _ = lesion_labels(v['seg'])
        ct_s, suv_s, lab_s = (np.moveaxis(a, v['axis'], 0) for a in (v['ct'], v['suv'], labels))
        zs = np.flatnonzero(lab_s.reshape(len(lab_s), -1).any(1))
        np.save(path('rgb'), np.stack([to_rgb(ct_s[z], suv_s[z], window) for z in zs]) if len(zs)
                else np.zeros((0, *ct_s.shape[1:], 3), np.uint8))
        np.save(path('lab'), lab_s[zs].astype(np.int32))
        np.save(path('done'), zs)        # written last: an interrupted case is rebuilt
    return dict(id=cid, rgb=np.load(path('rgb'), mmap_mode='r'), lab=np.load(path('lab'), mmap_mode='r'))


def index_lesions(caches: list[dict]) -> dict[tuple[int, int], list[int]]:
    """(cache index, lesion label) -> cached slices containing it; training samples lesions uniformly."""
    slices: dict[tuple[int, int], list[int]] = {}
    for ci, c in enumerate(caches):
        for i in range(len(c['lab'])):
            for g in np.unique(c['lab'][i]):
                if g:
                    slices.setdefault((ci, int(g)), []).append(i)
    return slices


def sample(caches, lesion_slices, keys, rng, max_objects, jitter=True):
    ci, g = keys[int(rng.integers(len(keys)))]
    i = lesion_slices[(ci, g)][int(rng.integers(len(lesion_slices[(ci, g)])))]
    lab = np.asarray(caches[ci]['lab'][i])
    others = [int(x) for x in np.unique(lab) if x and x != g]
    rng.shuffle(others)
    objects = [g] + others[:max_objects - 1]
    targets = [lab == o for o in objects]
    points = [random_click(t, rng) if jitter and rng.random() < 0.5 else center_click(t) for t in targets]
    return np.asarray(caches[ci]['rgb'][i]), targets, points


# ----------------------------------------------------------------------------- inference

def predict_point(backend, emb, point, H, W):
    import torch
    with torch.no_grad():
        logits, score = backend.decode(emb, [point], H, W)
    return (logits[0] > 0).cpu().numpy(), float(score[0])


class EmbeddingCache:
    def __init__(self, backend, ct_s, suv_s, size, pet_window='suv'):
        self.backend, self.ct_s, self.suv_s, self.size = backend, ct_s, suv_s, size
        self.window = window_for(pet_window, suv_s, ct_s)   # per exam; fixed modes ignore the volumes
        self.items: OrderedDict = OrderedDict()
        self.state = None

    def __call__(self, z):
        if z in self.items:
            self.items.move_to_end(z)
        else:
            self.items[z] = self.backend.embed(to_rgb(self.ct_s[z], self.suv_s[z], self.window))
            if len(self.items) > self.size:
                self.items.popitem(last=False)
        return self.items[z]

    def memory(self):
        if self.state is None:
            self.state = self.backend.memory_init(self.ct_s, self.suv_s)
        return self.state


def largest_component(masks: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Keeps the largest 3D piece of one tracked lesion, as MedSAM2's inference script does."""
    if not masks:
        return masks
    first, last = min(masks), max(masks)
    empty = np.zeros_like(next(iter(masks.values())))
    stack = np.stack([masks.get(z, empty) for z in range(first, last + 1)])
    labels, n = ndimage.label(stack, structure=np.ones((3, 3, 3)))
    if not n:
        return {}
    keep = np.bincount(labels.flat)[1:].argmax() + 1
    return {first + i: labels[i] == keep for i in range(len(stack)) if (labels[i] == keep).any()}


def segment_lesion(backend, s: Settings, g, box, lab_s, suv_s, get_emb, mode):
    """Returns ({slice: 2D mask} for reference lesion g, number of human clicks used)."""
    Z, H, W = lab_s.shape
    zs = range(box[0].start, box[0].stop)
    out: dict[int, np.ndarray] = {}
    if mode == 'click_every_slice':
        clicks = 0
        for z in zs:
            t = lab_s[z] == g
            if t.any():
                out[z], _ = predict_point(backend, get_emb(z), center_click(t), H, W)
                clicks += 1
        return out, clicks
    if mode not in ('one_click_propagate', 'memory_propagate'):
        raise ValueError(mode)
    z0 = max(zs, key=lambda z: int((lab_s[z] == g).sum()))
    if mode == 'memory_propagate':
        return largest_component(backend.memory_track(get_emb.memory(), z0, center_click(lab_s[z0] == g),
                                                      s.max_prop)), 1
    m0, _ = predict_point(backend, get_emb(z0), center_click(lab_s[z0] == g), H, W)
    if not m0.any():
        return out, 1
    out[z0] = m0
    floor = s.prop_min_suv_frac * float(suv_s[z0][m0].max())
    for step in (1, -1):
        prev, z, n = m0, z0 + step, 0
        while 0 <= z < Z and n < s.max_prop:
            # Automatic re-click (not a human click): hottest PET voxel under the previous slice's mask.
            hot = np.where(prev, suv_s[z], -np.inf)
            r, c = np.unravel_index(int(hot.argmax()), hot.shape)
            if not np.isfinite(hot[r, c]) or hot[r, c] < floor:
                break
            m, score = predict_point(backend, get_emb(z), [float(c), float(r)], H, W)
            m &= ndimage.binary_dilation(prev, iterations=s.prop_dilate)
            if score < 0 or not m.any():
                break
            out[z], prev, z, n = m, m, z + step, n + 1
    return out, 1


def evaluate_case(backend, s: Settings, data_root: Path, cid: str, mode: str, save_dir: Path | None = None,
                  eval_data_root: Path | None = None):
    """Segment from `data_root` (the model input: raw or liver-normalized) but always SCORE against the
    original SUV and reference at `eval_data_root`. With a liver-normalized input and no eval_data_root,
    SUVmax/TMTV would be computed from normalized values, so callers must pass the original root."""
    v = load_case(data_root, cid)
    ev = load_case(eval_data_root, cid) if eval_data_root is not None else v
    labels, _ = lesion_labels(v['seg'])
    ct_s, suv_s, lab_s = (np.moveaxis(a, v['axis'], 0) for a in (v['ct'], v['suv'], labels))
    pred = np.zeros(v['seg'].shape, bool)
    pred_s = np.moveaxis(pred, v['axis'], 0)          # view: writing here fills `pred`
    get_emb = EmbeddingCache(backend, ct_s, suv_s, s.emb_cache, s.pet_window)
    lesions, clicks = [], 0
    for g, box in enumerate(ndimage.find_objects(lab_s), 1):
        if box is None:
            continue
        masks, k = segment_lesion(backend, s, g, box, lab_s, suv_s, get_emb, mode)
        clicks += k
        inter = sum(int((m & (lab_s[z] == g)).sum()) for z, m in masks.items())
        psum, gsum = sum(int(m.sum()) for m in masks.values()), int((lab_s[box] == g).sum())
        for z, m in masks.items():
            pred_s[z] |= m
        lesions.append(dict(case_id=cid, lesion=g, volume_ml=gsum * ev['voxel_ml'],
                            size_bin=segm.size_bin(gsum * ev['voxel_ml']), clicks=k,
                            lesion_dice=2 * inter / (psum + gsum)))
    row, _ = segm.metrics(ev['seg'].astype(np.uint8), pred.astype(np.uint8), ev['suv'], ev['voxel_ml'])
    if save_dir is not None:
        target = Path(save_dir) / cid / 'SEG_pred.nii.gz'
        target.parent.mkdir(parents=True, exist_ok=True)
        # Native PET grid: same affine and header as the original SUV.nii.gz.
        nib.save(nib.Nifti1Image(pred.astype(np.uint8), ev['img'].affine, ev['img'].header), target)
    return {'case_id': cid, 'patient': cid.split('/')[0], 'clicks': clicks, **row}, lesions


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_evaluation(backend, s: Settings, data_root: Path, case_ids: list[str], out: Path, name: str,
                   log: Callable[[str], None] = print, eval_data_root: Path | None = None) -> dict:
    """3D evaluation for each click mode. Per-case results are saved as they finish, so a killed job resumes.

    The model reads `data_root` (raw or liver-normalized); scoring and inputs.json use `eval_data_root`
    (the original SUV/SEG) when given, else `data_root`.
    """
    score_root = eval_data_root if eval_data_root is not None else data_root
    ids = case_ids[:s.max_eval_cases] if s.max_eval_cases else case_ids
    results = {}
    for mode in s.click_modes:
        folder = out / name / mode
        done = folder / 'summary.json'
        cases_dir = folder / 'cases'
        cases_dir.mkdir(parents=True, exist_ok=True)
        rows, lesions = [], []
        for k, cid in enumerate(ids, 1):
            record = cases_dir / f"{cid.replace('/', '__')}.json"
            if record.exists():
                saved = json.loads(record.read_text())
            else:
                row, les = evaluate_case(backend, s, data_root, cid, mode, folder / 'predictions', score_root)
                saved = {'row': row, 'lesions': les}
                tmp = record.with_suffix('.tmp')
                tmp.write_text(json.dumps(saved))
                tmp.replace(record)
            rows.append(saved['row']); lesions.extend(saved['lesions'])
            log(f'{name}/{mode} {k}/{len(ids)} {cid}: Dice {saved["row"]["DSC"]:.3f}, {saved["row"]["clicks"]} clicks')
        write_csv(folder / 'per_case.csv', rows)
        write_csv(folder / 'lesions.csv', lesions)
        # Input manifest for scripts/evaluate_segmentation.py --manifest (docs/analysis.md).
        (folder / 'inputs.json').write_text(json.dumps([
            {'case_id': cid, 'patient': cid.split('/')[0],
             'reference': str((Path(score_root) / cid / 'SEG.nii.gz').resolve()),
             'pet': str((Path(score_root) / cid / 'SUV.nii.gz').resolve()),
             'prediction': str((folder / 'predictions' / cid / 'SEG_pred.nii.gz').resolve())} for cid in ids], indent=2))
        summary = segm.summarize(rows)
        done.write_text(json.dumps(summary, indent=2))
        results[f'{backend.name} {name}, {mode}'] = (rows, lesions, summary)
    return results


def evaluate_saved_masks(data_root: Path, pred_dir: Path, case_ids: list[str]) -> list[dict] | None:
    """Score another method's saved native-grid masks (e.g. U-Net 128³) on the same examinations.

    `data_root` here is the scoring root (original SUV/SEG): baselines must be scored on the original data.
    """
    rows = []
    for cid in case_ids:
        path = Path(pred_dir) / cid / 'SEG_pred.nii.gz'
        if not path.is_file():
            return None
        v = load_case(data_root, cid)
        img = nib.load(path)
        if img.shape != v['seg'].shape or not np.allclose(img.affine, v['img'].affine, atol=1e-4):
            raise ValueError(f'{cid}: saved mask is not on the native PET grid')
        pred = img.get_fdata(dtype=np.float32) > 0.5
        row, _ = segm.metrics(v['seg'].astype(np.uint8), pred.astype(np.uint8), v['suv'], v['voxel_ml'])
        rows.append({'case_id': cid, 'patient': cid.split('/')[0], **row})
    return rows


def comparison_table(results: dict, baselines: dict[str, list[dict]] | None = None) -> dict[str, dict]:
    def column(rows, summary, lesions=None):
        pe, det = summary['per_exam'], summary['pooled_detection']['C1']
        col = {'examinations': len(rows),
               'mean Dice': pe['DSC']['mean'],
               'mean unmatched FP volume, mL': pe['FPV_ml']['mean'],
               'mean missed lesion volume, mL': pe['FNV_ml']['mean'],
               'mean |TMTV error|, mL': pe['TMTV_ml_absolute_error']['mean'],
               'mean |SUVmax error|': pe['SUVmax_absolute_error']['mean'],
               'lesion recall, any overlap': det['recall']}
        for b, label in zip(segm.SIZE_BINS, ('<1 mL', '1-10 mL', '>=10 mL')):
            col[f'recall {label}'] = det['size_strata'][b]['recall']
            if lesions is not None:
                vals = [l['lesion_dice'] for l in lesions if l['size_bin'] == b]
                col[f'per-lesion Dice {label}'] = float(np.mean(vals)) if vals else None
        col['human clicks per examination'] = (float(np.mean([r['clicks'] for r in rows]))
                                               if 'clicks' in rows[0] else 0.0)
        return col
    table = {}
    for name, rows in (baselines or {}).items():
        table[name] = column(rows, segm.summarize(rows))
    for name, (rows, lesions, summary) in results.items():
        table[name] = column(rows, summary, lesions)
    return table


def write_table(path: Path, table: dict[str, dict]) -> None:
    metrics = list(dict.fromkeys(k for col in table.values() for k in col))
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', *table])
        for m in metrics:
            w.writerow([m, *(table[c].get(m, '') for c in table)])


# ----------------------------------------------------------------------------- fine-tuning

def loss_fn(logits, targets):
    import torch
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * targets).sum((1, 2)) + 1) / (p.sum((1, 2)) + targets.sum((1, 2)) + 1)
    return bce + dice.mean()


def finetune(backend, s: Settings, train_cache, train_lesions, val_cache, val_lesions, out: Path,
             log: Callable[[str], None] = print) -> float:
    """Fine-tune the backend's trainable parts; keep the best inner-validation 2D click Dice.

    Writes <out>/trainable_best.pt, <out>/train_last.pt (full state for resume) and train_history.json.
    """
    import torch
    rng = np.random.default_rng(s.seed); torch.manual_seed(s.seed)
    trainable = backend.trainable_parameters()
    optimizer = torch.optim.AdamW(trainable, lr=s.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, s.steps) / s.steps)))
    train_keys = list(train_lesions)
    val_rng = np.random.default_rng(s.seed + 1)
    val_keys = list(val_lesions)
    val_set = [sample(val_cache, val_lesions, val_keys, val_rng, s.max_objects, jitter=False)
               for _ in range(s.val_samples)]

    @torch.no_grad()
    def validate():
        scores = []
        for rgb, targets, points in val_set:
            H, W = targets[0].shape
            logits, _ = backend.decode(backend.embed(rgb), points, H, W)
            scores += [dice2d((l > 0).cpu().numpy(), t) for l, t in zip(logits, targets)]
        return float(np.mean(scores))

    out.mkdir(parents=True, exist_ok=True)
    best_path, last_path = out / 'trainable_best.pt', out / 'train_last.pt'
    if last_path.exists():
        state = torch.load(last_path, weights_only=False)
        backend.load_trainable_state(state['model'])
        optimizer.load_state_dict(state['optimizer']); schedule.load_state_dict(state['schedule'])
        rng.bit_generator.state = state['rng']; torch.set_rng_state(state['torch_rng'])
        first, best, history = state['step'] + 1, state['best'], state['history']
        log(f'Resuming after step {state["step"]} (best inner-validation Dice {best:.4f})')
    else:
        best = validate()
        first, history = 1, [{'step': 0, 'val_dice': best}]
        log(f'step 0: inner-validation 2D click Dice {best:.4f} (zero-shot)')
        torch.save(backend.trainable_state(), best_path)
    started = time.time()
    for step in range(first, s.steps + 1):
        rgb, targets, points = sample(train_cache, train_lesions, train_keys, rng, s.max_objects)
        H, W = targets[0].shape
        logits, _ = backend.decode(backend.embed(rgb), points, H, W)
        loss = loss_fn(logits, torch.from_numpy(np.stack(targets)).float().to(logits.device))
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); schedule.step()
        history.append({'step': step, 'loss': float(loss.detach())})
        if step % 50 == 0:
            recent = np.mean([h['loss'] for h in history[-50:] if 'loss' in h])
            log(f'step {step}/{s.steps} loss {recent:.4f} | {(time.time() - started) / (step - first + 1):.2f}s/step')
        if step % s.val_every == 0 or step == s.steps:
            score = validate()
            history[-1]['val_dice'] = score
            if score > best:
                best = score
                torch.save(backend.trainable_state(), best_path)
            tmp = last_path.with_suffix('.tmp')
            torch.save({'model': backend.trainable_state(), 'optimizer': optimizer.state_dict(),
                        'schedule': schedule.state_dict(), 'rng': rng.bit_generator.state,
                        'torch_rng': torch.get_rng_state(), 'step': step, 'best': best, 'history': history}, tmp)
            tmp.replace(last_path)
            (out / 'train_history.json').write_text(json.dumps(history))
            log(f'step {step}: inner-validation 2D click Dice {score:.4f} (best {best:.4f}) | saved')
    return best


# ----------------------------------------------------------------------------- provenance

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def source_hashes(root: Path) -> dict[str, str]:
    files = sorted((root / 'methods/promptable_click').glob('*.py')) + [root / 'scripts/segmentation_metrics.py']
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in files}


def check_or_write_run_record(out: Path, record: dict, accept_source_change: bool = False) -> None:
    """A run directory holds one scientific setting. Refuse to resume under different settings or split."""
    path = out / 'run.json'
    if path.exists():
        old = json.loads(path.read_text())
        for key in ('settings', 'split_source', 'roles'):
            if old.get(key) != record.get(key):
                raise SystemExit(f'{path} was made with a different {key}; use a new --output directory')
        if old.get('sources') != record.get('sources') and not accept_source_change:
            # Code changed under a running study: allowed only if the user says so.
            raise SystemExit(f'{path}: source files changed since this run started; '
                             'use a new --output directory or pass --accept-source-change')
        return
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
