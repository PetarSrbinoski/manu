"""Paired raw-SUV vs liver-normalized LesionTracer comparison on fold 0 held-out exams.

Usage: compare.py RAW_REPORT NORM_REPORT   (report dirs from scripts/evaluate_segmentation.py)
Fixed before the raw results existed (2026-12-25): best checkpoint = primary; differences are norm - raw;
rule from run_log specs: norm is better only if mean Dice rises >= 0.02 with no drop in C1 recall for
lesions >= 0.1 mL. One fold is exploratory: the final decision needs all five folds.
"""
import csv, json, random, statistics as st, sys
from collections import defaultdict
from pathlib import Path


def load(d):
    d = Path(d)
    cases = {r['case_id']: r for r in csv.DictReader(open(d / 'per_case.csv', encoding='utf-8'))}
    lesions = {(r['case_id'], r['lesion']): r for r in csv.DictReader(open(d / 'reference_lesions.csv', encoding='utf-8'))}
    refs = {c['case_id']: (c['reference']['sha256'], c['pet']['sha256']) for c in json.load(open(d / 'manifest.json', encoding='utf-8'))['cases']}
    return cases, lesions, refs


(rc, rl, rr), (nc, nl, nr) = load(sys.argv[1]), load(sys.argv[2])
assert rc.keys() == nc.keys() and rl.keys() == nl.keys(), 'exams or reference lesions differ'
assert rr == nr, 'reference or PET files differ'
assert all(rl[k]['volume_ml'] == nl[k]['volume_ml'] for k in rl), 'lesion volumes differ'
ids = sorted(rc)
print(f"{len(ids)} exams, {len({rc[i]['patient'] for i in ids})} patients, {len(rl)} reference lesions; same reference and PET files\n")
print('| Metric | raw | norm | norm - raw |\n|---|---|---|---|')


def row(name, a, b, nd=1):
    print(f'| {name} | {a:.{nd}f} | {b:.{nd}f} | {b - a:+.{nd}f} |')


col = lambda c, k: [float(c[i][k]) for i in ids]
row('Dice mean', st.mean(col(rc, 'DSC')), st.mean(col(nc, 'DSC')), 3)
row('Dice median', st.median(col(rc, 'DSC')), st.median(col(nc, 'DSC')), 3)


def recall(l, lo, hi=float('inf')):
    v = [int(r['found_C1']) for r in l.values() if lo <= float(r['volume_ml']) < hi]
    return 100 * sum(v) / len(v)


for name, lo, hi in (('all', 0, float('inf')), ('>= 0.1 mL (rule)', .1, float('inf')), ('< 1 mL', 0, 1), ('1-10 mL', 1, 10), ('>= 10 mL', 10, float('inf'))):
    row(f'Recall C1 %, {name}', recall(rl, lo, hi), recall(nl, lo, hi))
prec = lambda c: 100 * sum(col(c, 'TP_C1')) / (sum(col(c, 'TP_C1')) + sum(col(c, 'FP_C1')))
row('Precision C1 %', prec(rc), prec(nc))
row('False-positive lesions', sum(col(rc, 'FP_C1')), sum(col(nc, 'FP_C1')), 0)
for name, k in (('FP volume mean mL', 'FPV_ml'), ('FN volume mean mL', 'FNV_ml'), ('TMTV abs error mean mL', 'TMTV_ml_absolute_error'), ('TMTV signed error mean mL', 'TMTV_ml_signed_error')):
    row(name, st.mean(col(rc, k)), st.mean(col(nc, k)))

diff = {i: float(nc[i]['DSC']) - float(rc[i]['DSC']) for i in ids}
by = defaultdict(list)
for i in ids:
    by[rc[i]['patient']].append(diff[i])
P, rng, boot = list(by), random.Random(0), []
for _ in range(10000):
    boot.append(st.mean([d for p in rng.choices(P, k=len(P)) for d in by[p]]))
boot.sort()
print(f'\nPaired Dice difference: mean {st.mean(diff.values()):+.3f}, median {st.median(diff.values()):+.3f}, 95 % patient bootstrap [{boot[250]:+.3f}, {boot[9749]:+.3f}]')
print(f'Norm better by > 0.01 on {sum(d > .01 for d in diff.values())} exams, raw better on {sum(d < -.01 for d in diff.values())}, within 0.01 on {sum(abs(d) <= .01 for d in diff.values())}')
both = [(int(rl[k]['found_C1']), int(nl[k]['found_C1'])) for k in rl]
print(f'Lesions: both found {both.count((1, 1))}, only raw {both.count((1, 0))}, only norm {both.count((0, 1))}, neither {both.count((0, 0))}')
print('\nLargest per-exam changes (norm - raw):')
for i in sorted(ids, key=lambda i: -abs(diff[i]))[:6]:
    print(f"  {rc[i]['patient']}: raw {float(rc[i]['DSC']):.3f}, norm {float(nc[i]['DSC']):.3f}, {diff[i]:+.3f}")
ok = st.mean(diff.values()) >= .02 and recall(nl, .1) >= recall(rl, .1)
print(f"\nPre-declared rule on fold 0 only (exploratory): {'met' if ok else 'not met'}")
