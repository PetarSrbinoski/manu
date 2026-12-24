"""Simple judges, and scoring of any judge from the candidate table.

Judges give each candidate a score (higher = more likely lesion). MedGemma must beat the judges made here:
the LesionTracer probability itself, and logistic regression and gradient boosting on the numeric features.
Everything is patient-grouped: a candidate is never scored by a model, or cut at a threshold, fitted on its patient.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from methods.medgemma_filter.candidates import FEATURES

SEED = 20261006
FLOOR_ML = 0.1            # lesion recall counts reference lesions of at least this volume
MAX_RECALL_LOSS = 0.02    # for the recall-matched operating point


def patient_groups(patients, k: int = 5) -> dict[str, int]:
    unique = sorted(set(patients))
    order = np.random.default_rng(SEED).permutation(len(unique))
    return {unique[p]: i % k for i, p in enumerate(order)}


class Logistic:
    """L2 logistic regression with balanced classes (scipy only)."""
    def fit(self, x, y, l2: float = 1.0):
        self.mean, self.std = x.mean(0), x.std(0)
        self.std = np.where(self.std > 1e-9, self.std, 1.0)
        z = np.c_[(x - self.mean) / self.std, np.ones(len(x))]
        w = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)) * len(y)
        ridge = np.r_[np.full(x.shape[1], l2), 0.0]

        def loss(b):
            m = z @ b
            return (w * (np.logaddexp(0, m) - y * m)).sum() + 0.5 * (ridge * b * b).sum(), \
                z.T @ (w * (expit(m) - y)) + ridge * b
        self.coef = minimize(loss, np.zeros(z.shape[1]), jac=True, method='L-BFGS-B').x
        return self

    def score(self, x):
        return expit(np.c_[(x - self.mean) / self.std, np.ones(len(x))] @ self.coef)


class Boosting:
    def fit(self, x, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3,
                                                    min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                                                    class_weight='balanced', random_state=SEED).fit(x, y)
        return self

    def score(self, x):
        return self.model.predict_proba(x)[:, 1]


def out_of_fold(table: pd.DataFrame, model, groups: dict[str, int]) -> np.ndarray:
    x, y = table[FEATURES].to_numpy(float), table['y'].to_numpy(int)
    g = table['patient'].map(groups).to_numpy()
    scores = np.full(len(table), np.nan)
    for k in np.unique(g):
        train = g != k
        if len(np.unique(y[train])) < 2:
            raise SystemExit(f'patient group {k}: training candidates have only one class; too few candidates')
        scores[~train] = model().fit(x[train], y[train]).score(x[~train])
    return scores


def auroc(y, s) -> float | None:
    y = np.asarray(y)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else None


def average_precision(y, s) -> float | None:
    y, s = np.asarray(y), np.asarray(s)
    if not y.sum():
        return None
    order = np.argsort(-s, kind='stable')
    last = np.r_[np.diff(s[order]) != 0, True]                      # ties enter together
    tp, n = np.cumsum(y[order])[last], np.flatnonzero(last) + 1
    return float((np.diff(np.r_[0, tp]) * tp / n).sum() / y.sum())


def per_exam(table: pd.DataFrame, exams: list[dict], keep) -> pd.DataFrame:
    """Per-examination results of keeping `keep`; identical to segmentation_metrics.metrics on that mask."""
    kept = {c: d for c, d in table[np.asarray(keep, bool)].groupby('case')}
    rows = []
    for e in exams:
        d = kept.get(e['case'])
        ml = np.array(e['reference_lesion_ml'])
        found = np.zeros(len(ml), bool)
        n = tp = fp_n = 0
        fp_ml = 0.0
        if d is not None:
            for ids in d['reference_ids']:
                found[[int(i) - 1 for i in str(ids).split('/') if i]] = True
            false = d['y'].to_numpy() == 0
            n, tp, fp_n = int(d['voxels'].sum()), int(d['tp_voxels'].sum()), int(false.sum())
            fp_ml = float(d['volume_ml'].to_numpy()[false].sum())
        total = n + e['reference_voxels']
        rows.append({'case': e['case'], 'patient': e['patient'], 'dice': 2 * tp / total if total else 1.0,
                     'fp_ml': fp_ml, 'fp_count': fp_n, 'kept': 0 if d is None else len(d),
                     'found': int((found & (ml >= FLOOR_ML)).sum()), 'lesions': int((ml >= FLOOR_ML).sum()),
                     'found_all': int(found.sum()), 'lesions_all': len(ml)})
    return pd.DataFrame(rows)


def summary(pe: pd.DataFrame) -> dict:
    ratio = lambda a, b: float(a / b) if b else None  # noqa: E731
    return {'examinations': len(pe), 'dice': float(pe['dice'].mean()),
            'recall_ge_0.1ml': ratio(pe['found'].sum(), pe['lesions'].sum()),
            'recall_all': ratio(pe['found_all'].sum(), pe['lesions_all'].sum()),
            'fp_ml_per_exam': float(pe['fp_ml'].mean()), 'fp_count_per_exam': float(pe['fp_count'].mean()),
            'precision': ratio(pe['kept'].sum() - pe['fp_count'].sum(), pe['kept'].sum())}


def curve(table: pd.DataFrame, exams: list[dict], score: np.ndarray, points: int = 200) -> pd.DataFrame:
    """Recall and false positives at each score threshold (keep score >= threshold)."""
    unique = np.unique(score)
    if len(unique) > points:
        unique = np.unique(np.quantile(score, np.linspace(0, 1, points), method='nearest'))
    best = {}                                          # highest score among the candidates touching each lesion
    for case, ids, s in zip(table['case'], table['reference_ids'], score):
        for i in str(ids).split('/'):
            if i:
                best[case, int(i)] = max(best.get((case, int(i)), -np.inf), s)
    lesion = np.array([best.get((e['case'], i), -np.inf) for e in exams
                       for i, ml in enumerate(e['reference_lesion_ml'], 1) if ml >= FLOOR_ML])
    false, ml = table['y'].to_numpy() == 0, table['volume_ml'].to_numpy()
    rows = []
    for t in [*unique, np.inf]:
        fp = (score >= t) & false
        rows.append({'threshold': float(t), 'recall_ge_0.1ml': float((lesion >= t).mean()) if len(lesion) else 0.0,
                     'fp_ml_per_exam': float(ml[fp].sum() / len(exams)), 'fp_count_per_exam': float(fp.sum() / len(exams))})
    return pd.DataFrame(rows)


RULES = ('fp_matched', 'recall_matched')


def pick(c: pd.DataFrame, baseline: dict, rule: str) -> float:
    """fp_matched: most lesions found with no more false volume than LesionTracer.
    recall_matched: least false volume while losing at most MAX_RECALL_LOSS of LesionTracer's recall."""
    recall, fp = c['recall_ge_0.1ml'], c['fp_ml_per_exam']
    if rule == 'fp_matched':
        ok = c[fp <= baseline['fp_ml_per_exam'] + 1e-9].sort_values(
            ['recall_ge_0.1ml', 'fp_ml_per_exam', 'threshold'], ascending=[False, True, False])
    elif rule == 'recall_matched':
        ok = c[recall >= (baseline['recall_ge_0.1ml'] or 0) - MAX_RECALL_LOSS - 1e-9].sort_values(
            ['fp_ml_per_exam', 'recall_ge_0.1ml', 'threshold'], ascending=[True, False, False])
    else:
        raise ValueError(rule)
    return float(ok.iloc[0]['threshold'])


def decide(table: pd.DataFrame, exams: list[dict], score: np.ndarray, rule: str, groups: dict[str, int]):
    """Keep decisions where each patient group's threshold is chosen on the other groups."""
    keep, thresholds = np.zeros(len(table), bool), {}
    g = table['patient'].map(groups).to_numpy()
    core = table['kind'].to_numpy() == 'core'
    for k in sorted(set(groups.values())):
        other = g != k
        rest = [e for e in exams if groups[e['patient']] != k]
        sub = table[other]
        t = pick(curve(sub, rest, score[other]), summary(per_exam(sub, rest, core[other])), rule)
        thresholds[k] = t
        keep[~other] = score[~other] >= t
    return keep, thresholds


def paired_ci(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000) -> dict:
    """95% patient-bootstrap intervals of (judge a) - (LesionTracer b)."""
    codes = pd.factorize(a['patient'])[0]
    members = [np.flatnonzero(codes == i) for i in range(codes.max() + 1)]
    rng = np.random.default_rng(SEED)
    draws = {'dice': [], 'recall_ge_0.1ml': [], 'fp_ml_per_exam': []}
    arr = {name: {k: d[k].to_numpy(float) for k in ('dice', 'found', 'lesions', 'fp_ml')}
           for name, d in (('a', a), ('b', b))}
    for _ in range(n):
        i = np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])
        draws['dice'].append(arr['a']['dice'][i].mean() - arr['b']['dice'][i].mean())
        draws['fp_ml_per_exam'].append(arr['a']['fp_ml'][i].mean() - arr['b']['fp_ml'][i].mean())
        lesions = arr['a']['lesions'][i].sum()
        if lesions:
            draws['recall_ge_0.1ml'].append((arr['a']['found'][i].sum() - arr['b']['found'][i].sum()) / lesions)
    return {k: [float(q) for q in np.percentile(v, (2.5, 97.5))] if v else None for k, v in draws.items()}


def evaluate(table: pd.DataFrame, exams: list[dict], scores: dict[str, np.ndarray]) -> tuple[dict, dict]:
    groups = patient_groups([e['patient'] for e in exams])
    core = table['kind'].to_numpy() == 'core'
    base = per_exam(table, exams, core)
    report = {'candidates': len(table), 'true': int(table['y'].sum()), 'extras': int((~core).sum()),
              'lesiontracer': summary(base), 'keep_everything': summary(per_exam(table, exams, np.ones(len(table), bool))),
              'perfect_judge': summary(per_exam(table, exams, table['y'] == 1)), 'judges': {}}
    curves = {}
    for name, s in scores.items():
        if len(s) != len(table) or not np.isfinite(s).all():
            raise ValueError(f'{name}: missing or non-finite scores')
        curves[name] = curve(table, exams, s)
        entry = {'auroc': auroc(table['y'], s), 'average_precision': average_precision(table['y'], s)}
        for rule in RULES:
            keep, thresholds = decide(table, exams, s, rule, groups)
            pe = per_exam(table, exams, keep)
            entry[rule] = {**summary(pe), 'thresholds': thresholds, 'difference_ci95': paired_ci(pe, base)}
        report['judges'][name] = entry
    return report, curves
