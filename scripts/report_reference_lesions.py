"""Build private RQ-U2 aggregate tables, figures and a local research report.

Reads completed reference-analysis artifacts only. Uses the unchanged study
patient-cluster bootstrap, seed and categories. Never reads source scans,
checkpoints or historical predictions, and never runs training or inference.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from scripts.analyze_reference_lesions import (ROOT, PROTOCOL, SEED, BOOTSTRAPS, VOLUME_NAMES, VOLUME_LIMITS, category,
    VOXEL_NAMES, STATUSES, cluster_indices, distribution, ratio_interval, resources, stage_record, verify_stage)
from scripts.analysis_common import write_csv
from methods.manu_unet.training_runtime import atomic_json, file_hash

VOLUME_LABELS = ('<0.05', '0.05–<0.1', '0.1–<0.25', '0.25–<0.5', '0.5–<1', '1–<10', '≥10')
VOXEL_LABELS = ('1', '2', '3–4', '5–9', '10–19', '20–49', '≥50')


def boundary_precision_review(lesions):
    """Flag numerical boundary sensitivity without changing primary volumes/bins."""
    flags = []
    for row in lesions:
        for grid, field, category_field in [('native', 'native_ml', 'volume_category'),
                                            ('target', 'target_ml', 'target_category')]:
            value = row[field]
            if value <= 0:
                continue
            for threshold in VOLUME_LIMITS:
                if abs(value - threshold) <= 1e-12:
                    flags.append({'component_id': row['component_id'], 'case_id': row['case_id'],
                                  'grid': grid, 'threshold_ml': threshold, 'stored_ml': value,
                                  'primary_category': row[category_field],
                                  'nominal_2mm_target_ml': row['target_voxels'] / 125 if grid == 'target' else None,
                                  'nominal_2mm_target_category': category(row['target_voxels'] / 125) if grid == 'target' else None})
    return {'primary_categories_changed': False, 'QC_proximity_tolerance_ml': 1e-12,
            'native_components_near_prespecified_boundaries': sum(r['grid'] == 'native' for r in flags),
            'target_components_near_prespecified_boundaries': sum(r['grid'] == 'target' for r in flags),
            'target_category_differences_from_nominal_2mm_grid': sum(r['grid'] == 'target' and
                r['primary_category'] != r['nominal_2mm_target_category'] for r in flags),
            'target_components_with_125_voxels': sum(r['target_voxels'] == 125 for r in lesions),
            'target_components_with_1250_voxels': sum(r['target_voxels'] == 1250 for r in lesions),
            'primary_target_ge1_count': sum(r['target_ml'] >= 1 for r in lesions),
            'nominal_2mm_target_ge1_count_for_QC_only': sum(r['target_voxels'] >= 125 for r in lesions),
            'primary_native_lt1_to_target_ge1': sum(r['native_ml'] < 1 and r['target_ml'] >= 1 for r in lesions),
            'nominal_target_native_lt1_to_target_ge1_for_QC_only': sum(r['native_ml'] < 1 and r['target_voxels'] >= 125 for r in lesions),
            'primary_native_ge1_to_surviving_target_lt1': sum(r['native_ml'] >= 1 and 0 < r['target_ml'] < 1 for r in lesions),
            'nominal_target_native_ge1_to_surviving_target_lt1_for_QC_only': sum(r['native_ml'] >= 1 and 0 < r['target_voxels'] < 125 for r in lesions),
            'interpretation': 'QC only: primary strict comparisons use recorded affine-determinant float volumes unchanged; '
                              'nominal 2mm target volume is voxel_count / 125 mL. No retrospective rounding or bin reassignment.'}, flags


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def supplemental_statistics(lesions, exams, native, target_exams, edges):
    patients, draws = cluster_indices([r['patient'] for r in exams])

    def ratio(rows, numerator, denominator):
        return ratio_interval([sum(numerator(r) for r in rows if r['patient'] == p) for p in patients],
                              [sum(denominator(r) for r in rows if r['patient'] == p) for p in patients], draws)

    categorical, suv, changes, transitions = [], [], [], []
    for field, names, labels in [('volume_category', VOLUME_NAMES, VOLUME_LABELS),
                                 ('voxel_category', VOXEL_NAMES, VOXEL_LABELS)]:
        for name, label in zip(names, labels):
            rows = [r for r in lesions if r[field] == name]
            counts = ratio(lesions, lambda r: r[field] == name, lambda r: 1)
            share = ratio(lesions, lambda r: r['native_ml'] if r[field] == name else 0., lambda r: r['native_ml'])
            categorical.append({'stratum': field, 'category': name, 'label': label, 'components': len(rows),
                'native_TMTV_ml': sum(r['native_ml'] for r in rows),
                **{f'count_share_{k}': v for k, v in counts.items()},
                **{f'TMTV_share_{k}': v for k, v in share.items()}})
            suv.append({'stratum': field, 'category': name, **distribution([r['SUVmax'] for r in rows])})
    suv.insert(0, {'stratum': 'all_components', 'category': 'all', **distribution([r['SUVmax'] for r in lesions])})
    for category in ('all', *VOLUME_NAMES):
        rows = lesions if category == 'all' else [r for r in lesions if r['volume_category'] == category]
        for field in ('signed_change_ml', 'absolute_change_ml', 'relative_change'):
            estimate = ratio(rows, lambda r: r[field], lambda r: 1)
            changes.append({'native_volume_category': category, 'measure': field,
                            **distribution([r[field] for r in rows]),
                            **{f'mean_{k}': v for k, v in estimate.items()}})
    for ncat in VOLUME_NAMES:
        rows = [r for r in lesions if r['volume_category'] == ncat]
        for tcat in ('absent', *VOLUME_NAMES):
            estimate = ratio(rows, lambda r: r['target_category'] == tcat, lambda r: 1)
            transitions.append({'native_category': ncat, 'attributed_target_category': tcat,
                                'components': sum(r['target_category'] == tcat for r in rows), **estimate})
    below = [r for r in lesions if r['native_ml'] < 1]
    above = [r for r in lesions if r['native_ml'] >= 1]
    threshold = {
        'native_lt1_to_target_ge1': ratio(below, lambda r: r['target_ml'] >= 1, lambda r: 1),
        'native_ge1_to_surviving_target_lt1': ratio(above, lambda r: 0 < r['target_ml'] < 1, lambda r: 1),
        'native_lt1_to_absent': ratio(below, lambda r: r['target_ml'] == 0, lambda r: 1),
        'native_ge1_to_absent': ratio(above, lambda r: r['target_ml'] == 0, lambda r: 1),
    }
    topology = [{'status': name, 'native_components': sum(r['status'] == name for r in lesions),
                 **ratio(lesions, lambda r: r['status'] == name, lambda r: 1)} for name in STATUSES]
    groups = []
    for exam in exams:
        rows = [r for r in lesions if r['case_id'] == exam['case_id']]
        case_edges = [r for r in edges if r['case_id'] == exam['case_id']]
        n_adj = {r['native_id']: set() for r in rows}
        t_adj = {}
        for edge in case_edges:
            n, t = int(edge['native_id']), int(edge['target_id'])
            n_adj[n].add(t)
            t_adj.setdefault(t, set()).add(n)
        visited = set()
        for n in sorted(n_adj):
            if n in visited:
                continue
            ns, ts, todo = set(), set(), [n]
            while todo:
                node = todo.pop()
                if node in ns:
                    continue
                ns.add(node)
                for target in n_adj[node]:
                    ts.add(target)
                    todo.extend(t_adj[target] - ns)
            visited |= ns
            split, merge = any(len(n_adj[x]) > 1 for x in ns), any(len(t_adj[t]) > 1 for t in ts)
            status = ('disappearance' if not ts else 'complex' if split and merge else 'splitting' if split
                      else 'merging' if merge else 'survival')
            assert all(r['status'] == status for r in rows if r['native_id'] in ns)
            groups.append({'case_id': exam['case_id'], 'patient': exam['patient'],
                           'group_id': len(groups) + 1, 'status': status,
                           'native_components': len(ns), 'target_components': len(ts)})
        target_count = next(int(r['target_components']) for r in target_exams if r['case_id'] == exam['case_id'])
        assert len(t_adj) == target_count
        assert sum(r['native_components'] for r in groups if r['case_id'] == exam['case_id']) == len(rows)
        assert sum(r['target_components'] for r in groups if r['case_id'] == exam['case_id']) == target_count
    geometry = []
    for axis in range(3):
        geometry.append({'measure': f'native_spacing_axis_{axis}_mm',
                         **distribution([r['native_spacing_mm'][axis] for r in native['cases']])})
    geometry.append({'measure': 'native_voxel_ml', **distribution([r['native_voxel_ml'] for r in native['cases']])})
    extra_estimates = {
        'examinations_without_small_components': ratio(exams, lambda r: r['small_lesions'] == 0, lambda r: 1),
        'examinations_only_small_components': ratio(exams, lambda r: r['small_lesions'] == r['lesions'], lambda r: 1),
        'mean_examination_hypothetical_Dice': ratio(exams, lambda r: r['hypothetical_Dice'], lambda r: 1),
        'mean_examination_hypothetical_recall': ratio(exams, lambda r: r['hypothetical_component_recall'], lambda r: 1),
        'mean_examination_signed_TMTV_change_ml': ratio(exams, lambda r: r['paired_TMTV_signed_change_ml'], lambda r: 1),
        'mean_examination_relative_TMTV_change': ratio(exams, lambda r: r['paired_TMTV_relative_change'], lambda r: 1),
    }
    exam_suv = [max(r['SUVmax'] for r in lesions if r['case_id'] == exam['case_id']) for exam in exams]
    suv.append({'stratum': 'examination', 'category': 'maximum_reference_SUV', **distribution(exam_suv)})
    totals = {'native_TMTV_ml': sum(r['native_ml'] for r in lesions),
              'small_TMTV_ml': sum(r['native_ml'] for r in below),
              'target_TMTV_ml': sum(r['target_ml'] for r in lesions),
              'native_components': len(lesions), 'small_components': len(below),
              'target_components': sum(int(r['target_components']) for r in target_exams),
              'target_attributed_small_components': sum(0 < r['target_ml'] < 1 for r in lesions),
              'examinations_no_small_components': sum(r['small_lesions'] == 0 for r in exams),
              'examinations_only_small_components': sum(r['small_lesions'] == r['lesions'] for r in exams)}
    history = {'expected_components': 3304, 'observed_components': len(lesions),
               'difference_components': len(lesions) - 3304, 'expected_small_components': 1957,
               'observed_small_components': len(below), 'difference_small_components': len(below) - 1957,
               'exact_agreement': len(lesions) == 3304 and len(below) == 1957,
               'definition': 'strict native binary reference, 18-connectivity, determinant mL, no filtering'}
    supplemental = {'protocol': PROTOCOL, 'bootstrap_resamples': BOOTSTRAPS, 'seed': SEED,
                    'totals': totals, 'threshold_crossings': threshold, 'extra_estimates': extra_estimates,
                    'topology_groups': {status: sum(r['status'] == status for r in groups) for status in STATUSES},
                    'historical_count_check': history,
                    'interpretation': 'Descriptive reference-only EDA; attributed target volumes belong to native IDs, '
                                      'not to merged/split target components. No model-linked measurements.'}
    return supplemental, {'volume_categories.csv': [r for r in categorical if r['stratum'] == 'volume_category'],
        'voxel_count_categories.csv': [r for r in categorical if r['stratum'] == 'voxel_category'],
        'SUVmax_distributions.csv': suv, 'physical_volume_changes.csv': changes,
        'volume_category_transitions.csv': transitions, 'component_topology.csv': topology,
        'correspondence_groups.csv': groups, 'native_geometry_distributions.csv': geometry}


def supplemental_figures(output, lesions, tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})

    def save(fig, name):
        fig.suptitle('RQ-U2 whole-cohort reference analysis — descriptive only', fontsize=10)
        fig.tight_layout()
        fig.savefig(output / f'{name}.pdf')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    values = [sum(r['voxel_category'] == name for r in lesions) for name in VOXEL_NAMES]
    ax.bar(range(7), values)
    ax.set_xticks(range(7), VOXEL_LABELS)
    ax.set(xlabel='Native voxel count per reference component', ylabel='Components')
    save(fig, 'voxel_count_categories')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist([r['SUVmax'] for r in lesions], bins=40)
    axes[0].set(xlabel='Native quantitative SUVmax', ylabel='Components')
    for i, name in enumerate(VOLUME_NAMES):
        values = [r['SUVmax'] for r in lesions if r['volume_category'] == name]
        if values:
            axes[1].boxplot([values], positions=[i], widths=.6, showfliers=False)
    axes[1].set_xticks(range(7), VOLUME_LABELS, rotation=35, ha='right')
    axes[1].set(xlabel='Native volume category (mL)', ylabel='SUVmax (median / IQR / 1.5×IQR whiskers)')
    save(fig, 'SUVmax_distributions')
    fig, ax = plt.subplots(figsize=(9, 6))
    matrix = np.array([[sum(r['volume_category'] == n and r['target_category'] == t for r in lesions)
                        for t in ('absent', *VOLUME_NAMES)] for n in VOLUME_NAMES])
    plot = ax.imshow(np.log1p(matrix), cmap='Blues', aspect='auto')
    for i in range(7):
        for j in range(8):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center',
                    color='white' if np.log1p(matrix[i, j]) > np.log1p(matrix.max()) * .65 else 'black', fontsize=8)
    ax.set_xticks(range(8), ('Absent', *VOLUME_LABELS), rotation=35, ha='right')
    ax.set_yticks(range(7), VOLUME_LABELS)
    ax.set(xlabel='Attributed target volume category (mL)', ylabel='Native volume category (mL)')
    fig.colorbar(plot, ax=ax, label='log(1 + count); cells show exact component counts')
    save(fig, 'volume_category_transitions')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, name in enumerate(VOLUME_NAMES):
        values = [100 * r['relative_change'] for r in lesions if r['volume_category'] == name]
        if values:
            axes[0].boxplot([values], positions=[i], widths=.6, showfliers=False)
    axes[0].axhline(0, color='black', linewidth=.7)
    axes[0].set_xticks(range(7), VOLUME_LABELS, rotation=35, ha='right')
    axes[0].set(xlabel='Native volume category (mL)', ylabel='Relative attributed-volume change (%)')
    axes[1].hist([r['signed_change_ml'] for r in lesions], bins=50)
    axes[1].set(xlabel='Signed attributed-volume change (mL)', ylabel='Components', yscale='log')
    save(fig, 'physical_volume_changes')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter([r['native_voxels'] for r in lesions], [r['SUVmax'] for r in lesions], s=7, alpha=.35)
    ax.set(xscale='log', xlabel='Native reference voxel count', ylabel='Native quantitative SUVmax')
    save(fig, 'SUVmax_vs_voxel_count')


def number(value, digits=3):
    return 'not estimable' if value is None else f'{value:,.{digits}f}'


def interval(estimate, percent=False):
    factor, suffix = (100, '%') if percent else (1, '')
    if estimate['estimate'] is None:
        return 'not estimable (zero denominator)'
    return (f"{number(factor * estimate['estimate'])}{suffix} "
            f"[{number(factor * estimate['ci95_low'])}, {number(factor * estimate['ci95_high'])}]{suffix}")


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |',
                      *['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows]])


def render_report(output, summary, extra, tables, native, resampling, stages, qc):
    major = summary['major_estimates']
    totals = extra['totals']
    top = {r['status']: r for r in tables['component_topology.csv']}
    changes = summary['lesion_distributions']
    exdist = summary['examination_distributions']
    historical = extra['historical_count_check']
    precision = extra['boundary_precision_QC']
    hist_text = ('Both historical counts agree exactly; no filtering or definition changes were needed.'
                 if historical['exact_agreement'] else
                 'Historical counts differ. See the discrepancy review below; observed values have not been adjusted to force agreement.')
    math = summary['pooled_mathematical_illustration']
    processing = sum(stage['resources']['wall_seconds'] for stage in stages.values())
    peak = max(stage['resources']['peak_process_RSS_MiB'] for stage in stages.values())
    headings = []
    headings.append(f'''# RQ-U2 full-cohort research results

**Draft for joint research review.** Completed local reference-only descriptive analysis under {PROTOCOL}; no model evaluation, training or inference. Existing autoPET and U-Net work remains preliminary. This study does not select a final segmentation methodology.

Run: `{output.name}`. Source/protocol/input identities and dependency versions are recorded in the linked manifests. Patient-level tables and scan-derived artifacts remain private in this ignored run directory. No raw identifiers are reproduced in this aggregate report.

## 1. Executive summary

The analysis includes **{summary['examinations']} examinations from {summary['patients']} patients** and **{summary['components']:,} native 18-connected reference components**, including **{totals['small_components']:,} below 1 mL**. {hist_text}

Sub-mL components constitute **{interval(major['small_component_share'], True)}** of component count but **{interval(major['pooled_small_TMTV_share'], True)}** of pooled native TMTV (95% patient-cluster bootstrap intervals). The examination-level small-lesion TMTV share has median **{number(100 * exdist['small_TMTV_share']['median'])}%**, IQR **{number(100 * exdist['small_TMTV_share']['q25'])}–{number(100 * exdist['small_TMTV_share']['q75'])}%**; {totals['examinations_no_small_components']} examinations have zero small-lesion share and are retained.

Current specified deterministic preprocessing produced {totals['target_components']:,} target connected components. Native-ID correspondence counts: survival {top['survival']['native_components']:,}; disappearance {top['disappearance']['native_components']:,}; splitting {top['splitting']['native_components']:,}; merging {top['merging']['native_components']:,}; complex {top['complex']['native_components']:,}. These are native-component counts, not event counts. Preprocessing changes physical volume even when topology is unchanged.

Removing all sub-mL components from otherwise perfect reference-shaped predictions gives pooled hypothetical Dice **{math['hypothetical_Dice']:.6f}** and component recall **{100 * math['hypothetical_component_recall']:.3f}%**. This illustrates metric weighting only; it is not measured model performance or an achievable-performance bound.

## 2. Verified numerical results

Definitions: a “lesion” here is a computational 18-connected component, not necessarily a clinically verified individual lesion. Every nonempty component is retained. Native physical volume uses `abs(det(affine[:3,:3])) / 1000` mL per voxel. SUVmax is the maximum quantitative native PET value inside each component, without normalization or clipping. All below/at-threshold comparisons use the recorded physical-volume values.

### Cohort burden and geometry

{markdown_table(['Measure', 'Value'], [
    ('Examinations / patients', f"{summary['examinations']} / {summary['patients']}"),
    ('Native components / components <1 mL', f"{totals['native_components']:,} / {totals['small_components']:,}"),
    ('Native pooled TMTV / sub-mL TMTV (mL)', f"{number(totals['native_TMTV_ml'])} / {number(totals['small_TMTV_ml'])}"),
    ('Target pooled TMTV (mL)', number(totals['target_TMTV_ml'])),
    ('Examinations with no sub-mL components', totals['examinations_no_small_components']),
    ('Examinations containing only sub-mL components', totals['examinations_only_small_components']),
])}

{markdown_table(['Examination measure', 'Median [Q1, Q3]', 'Range', 'Mean'], [
    (field, f"{number(stats['median'])} [{number(stats['q25'])}, {number(stats['q75'])}]",
     f"{number(stats['min'])}–{number(stats['max'])}", number(stats['mean']))
    for field, stats in exdist.items()])}

Native geometry distributions (145 examinations; original axes):

{markdown_table(['Measure', 'Median [Q1, Q3]', 'Range'], [
    (r['measure'], f"{number(r['median'], 6)} [{number(r['q25'], 6)}, {number(r['q75'], 6)}]",
     f"{number(r['min'], 6)}–{number(r['max'], 6)}") for r in tables['native_geometry_distributions.csv']])}

The target spacing is 2×2×2 mm, with RAS orientation and no foreground crop. This must be interpreted against native spacing, not assumed to be downsampling. CT clipping/scaling, float32 loading and interpolation match the actual production transform. The current MONAI 1.5.1 implementation is verified; it does not establish the historical 128³ environment.

### Native volume categories

Shares and brackets below are estimates and 95% patient-cluster intervals; every empty category is retained.

{category_table(tables['volume_categories.csv'])}

### Native voxel-count categories

{category_table(tables['voxel_count_categories.csv'])}

### Quantitative SUVmax distributions

{markdown_table(['Native volume category / level', 'Components or examinations', 'Median [Q1, Q3]', 'P5–P95', 'Range'], [
    (r['category'] if r['stratum'] != 'all_components' else 'All native components', r['n'],
     f"{number(r['median'])} [{number(r['q25'])}, {number(r['q75'])}]",
     f"{number(r['p05'])}–{number(r['p95'])}", f"{number(r['min'])}–{number(r['max'])}")
    for r in tables['SUVmax_distributions.csv'] if r['stratum'] != 'voxel_category'])}

SUVmax by voxel-count category is also retained in `SUVmax_distributions.csv`. The size/SUVmax and voxel-count/SUVmax scatter plots show reference-only associations without significance tests or claims about lesion conspicuity, clinical importance or model misses. Physical volume equals voxel count times the examination-specific native voxel volume; their association is partly definitional.

### Survival, splitting, merging and correspondence events

{markdown_table(['Status', 'Native components', 'Share [95% CI]', 'Bipartite groups/events'], [
    (status, top[status]['native_components'], interval(top[status], True), extra['topology_groups'][status]) for status in STATUSES])}

Status is assigned to the whole connected native-ID / target-component graph group. A group containing both splitting and merging is complex. A surviving component may change physical volume or size category. Each target foreground voxel is assigned to one native ID; target labels are independently recomputed using the shared 18-connectivity. Merging/splitting counts should not be interpreted as observed model false positives/negatives.

### Physical volume changes and 1 mL crossings

{markdown_table(['Component measure', 'Mean [95% CI]', 'Median [Q1, Q3]', 'P5–P95', 'Range'], [
    (field, interval(major['mean_paired_' + field]),
     f"{number(changes[field]['median'], 6)} [{number(changes[field]['q25'], 6)}, {number(changes[field]['q75'], 6)}]",
     f"{number(changes[field]['p05'], 6)}–{number(changes[field]['p95'], 6)}",
     f"{number(changes[field]['min'], 6)}–{number(changes[field]['max'], 6)}")
    for field in ('signed_change_ml', 'absolute_change_ml', 'relative_change')])}

Relative changes in the table are dimensionless; multiply by 100 for percent. Absolute change is `abs(target − native)` per native ID; it does not cancel positive and negative changes. Mean signed change and relative pooled TMTV change can therefore look small while individual changes are appreciable. Disappearance contributes relative change −1. The target volume here is **attributed to a native component**, not the full volume of a merged target connected component.

Pooled TMTV relative change: **{interval(major['pooled_paired_TMTV_relative_change'], True)}**. Mean examination-relative TMTV change: **{interval(extra['extra_estimates']['mean_examination_relative_TMTV_change'], True)}**. All-category crossing share: **{interval(major['category_crossing_share'], True)}**.

{markdown_table(['1 mL transition', 'Count / native-stratum denominator', 'Conditional share [95% CI]'], [
    (name, f"{int(estimate['numerator'])} / {int(estimate['denominator'])}", interval(estimate, True))
    for name, estimate in extra['threshold_crossings'].items()])}

The full seven-by-eight transition table includes disappearance as a separate target state. Stratum-specific paired distributions and means/intervals are in `physical_volume_changes.csv`; the original paired estimates are also in `category_estimates.csv`.

**Numerical boundary QC; primary categories unchanged.** There are {precision['native_components_near_prespecified_boundaries']} native and {precision['target_components_near_prespecified_boundaries']} attributed target components within 1e-12 mL of a prespecified boundary. The inherited determinant calculation can represent 125 nominal 2 mm voxels as 0.9999999999999998 mL, and 1,250 voxels just below 10 mL. The original strict floating-point comparisons are preserved, with no retrospective rounding. {precision['target_category_differences_from_nominal_2mm_grid']} target category labels differ from a nominal exact-2-mm-grid tally. The primary <1-to-≥1 count is {precision['primary_native_lt1_to_target_ge1']}; the nominal-target-grid QC tally is {precision['nominal_target_native_lt1_to_target_ge1_for_QC_only']}. The primary ≥1-to-surviving-<1 count is {precision['primary_native_ge1_to_surviving_target_lt1']}; the nominal-target-grid QC tally is {precision['nominal_target_native_ge1_to_surviving_target_lt1_for_QC_only']}. These QC tallies are not replacements for primary estimates or an alternative bootstrap analysis. Flagged records and exact stored values are in `boundary_precision_flags.csv` and `boundary_precision_QC.json`. Boundary-only label changes should not be interpreted as meaningful physical-volume effects.

### Examination-level versus pooled small-lesion shares and metric illustrations

{markdown_table(['Quantity', 'Estimate [95% CI]'], [
    ('Pooled small-lesion TMTV share', interval(major['pooled_small_TMTV_share'], True)),
    ('Mean examination small-lesion TMTV share', interval(major['mean_examination_small_TMTV_share'], True)),
    ('Pooled mathematical Dice', interval(major['pooled_mathematical_Dice'])),
    ('Mean examination mathematical Dice', interval(extra['extra_estimates']['mean_examination_hypothetical_Dice'])),
    ('Pooled mathematical component recall', interval(major['pooled_mathematical_component_recall'], True)),
    ('Mean examination mathematical component recall', interval(extra['extra_estimates']['mean_examination_hypothetical_recall'], True)),
])}

For total reference volume V and removed sub-mL volume S, `Dice = 2(V − S)/(2V − S)`. Pooled calculations aggregate physical volume (or component counts for recall), whereas examination means weight each examination equally. Neither estimates model performance. Examination-specific calculations, including zero small-lesion shares, are preserved.
''')
    return '\n'.join(headings)


def category_table(rows):
    return markdown_table(['Category', 'Components', 'Count share [95% CI]', 'Native TMTV (mL)', 'TMTV share [95% CI]'], [
        (r['label'], r['components'], interval({k: r['count_share_' + k] for k in ('estimate', 'ci95_low', 'ci95_high')}, True),
         number(r['native_TMTV_ml']), interval({k: r['TMTV_share_' + k] for k in ('estimate', 'ci95_low', 'ci95_high')}, True)) for r in rows])


def report_tail(output, summary, extra, tables, stages, qc):
    total_changed = sum(r['native_components'] for r in tables['component_topology.csv'] if r['status'] != 'survival')
    events = ('Topology changes occurred and are quantified above.' if total_changed else
              'No disappearance, splitting, merging or complex correspondence was observed in this cohort under the specified transform.')
    change_support = ('Observed: the attributed-volume changes above quantify this effect.' if
                      summary['lesion_distributions']['absolute_change_ml']['max'] > 0 else 'Not observed in these data.')
    pdfs = ('native_distributions', 'cumulative_shares', 'small_TMTV_contributions', 'native_vs_resampled',
            'resampling_topology', 'SUVmax_vs_size', 'mathematical_Dice_vs_recall', 'voxel_count_categories',
            'SUVmax_distributions', 'volume_category_transitions', 'physical_volume_changes', 'SUVmax_vs_voxel_count')
    descriptions = ('Native volume and voxel-count distributions', 'Cumulative component-count and TMTV shares',
        'Examination-specific sub-mL TMTV shares', 'Native versus attributed target volume',
        'Native-ID topology counts by native volume', 'SUVmax versus native volume',
        'Mathematical Dice versus component recall', 'Native voxel-count categories',
        'SUVmax histogram and volume-stratified boxplots', 'Native-to-attributed-target category transition matrix',
        'Physical-volume changes by native size', 'SUVmax versus native voxel count')
    process_seconds = sum(v['resources']['wall_seconds'] for v in stages.values())
    runner_seconds = sum(json.loads((output / f'guard-audit-{stage}.json').read_text())['runner_wall_seconds']
                         for stage in ('native', 'resampling', 'summarize'))
    native_started = datetime.fromisoformat(json.loads((output / 'guard-audit-native.json').read_text())['utc_started'])
    elapsed_to_report = (datetime.now(timezone.utc) - native_started).total_seconds()
    peak = max(v['resources']['peak_process_RSS_MiB'] for v in stages.values())
    return f'''
## 3. Tables, figures and exact locations

All paths below are relative to this report in `{output}`. Everything in this directory is private and ignored by Git. Tables containing component, patient or examination records must not be published. This aggregate report is a research-review draft.

{markdown_table(['Table / artifact', 'Contents'], [
    ('[summary.json](summary.json)', 'Primary estimates, uncertainty and continuous distributions'),
    ('[supplementary_summary.json](supplementary_summary.json)', 'Totals, historical validation, threshold crossings and examination-weighted estimates'),
    ('[volume_categories.csv](volume_categories.csv)', 'Seven native volume categories; counts and TMTV with interval estimates'),
    ('[voxel_count_categories.csv](voxel_count_categories.csv)', 'Seven native voxel-count categories; counts and TMTV with interval estimates'),
    ('[SUVmax_distributions.csv](SUVmax_distributions.csv)', 'Continuous SUVmax distributions overall, by native size/voxels and examination maxima'),
    ('[continuous_distributions.csv](continuous_distributions.csv)', 'Component and examination distributions: medians, IQRs, percentiles and ranges'),
    ('[component_topology.csv](component_topology.csv)', 'Native-ID correspondence status counts and proportions'),
    ('[physical_volume_changes.csv](physical_volume_changes.csv)', 'Signed, absolute and relative paired changes overall and by native volume'),
    ('[volume_category_transitions.csv](volume_category_transitions.csv)', 'All native/target category pairs, including absence and zero cells'),
    ('[category_estimates.csv](category_estimates.csv)', 'Original stratified proportions, TMTV shares and paired mean intervals'),
    ('[native_geometry_distributions.csv](native_geometry_distributions.csv)', 'Native spacing and determinant voxel-volume distributions'),
    ('[historical_count_check.json](historical_count_check.json)', 'Observed versus historical component counts, without forced agreement'),
    ('[qc.json](qc.json)', 'Artifact integrity, scope, patient clustering, attribution and TMTV checks'),
    ('[boundary_precision_QC.json](boundary_precision_QC.json), [boundary_precision_flags.csv](boundary_precision_flags.csv)', 'Numerical category-boundary QC; primary volumes and categories remain unchanged'),
    ('[native.json](native.json), [resampling.json](resampling.json), [summary-stage.json](summary-stage.json)', 'Stage provenance, resolved transforms, versions, hashes, completion and resources'),
    ('[report-stage.json](report-stage.json)', 'Report/extra-output source hashes and artifact manifest'),
    ('[source-snapshot.zip](source-snapshot.zip)', 'Exact local execution/report sources, protocol, tests and preflight evidence'),
    ('[examinations.csv](examinations.csv), [lesions.csv](lesions.csv)', 'PRIVATE examination/component measurements; not for publication'),
    ('[correspondence_edges.csv](correspondence_edges.csv), [correspondence_groups.csv](correspondence_groups.csv)', 'PRIVATE native-ID/target topology and event grouping; not for publication'),
])}

Vector PDF figures:

{markdown_table(['Figure', 'Description'], [(f'[{name}.pdf]({name}.pdf)', description) for name, description in zip(pdfs, descriptions)])}

## 4. Statistical uncertainty

All interval estimates use **10,000 patient-cluster bootstrap resamples**, seed **20261207**, percentile 2.5 and 97.5 endpoints. Each sampled patient brings every examination and every component; the repeated patient's two visits are never sampled independently. Ratios are recomputed within every resample. Pooled lesion estimates weight components; examination means weight examinations. Sampling a repeated patient repeats both visits, so the effective unit remains patient even for examination summaries.

Counts and denominators accompany proportions. Empty categories are retained; zero denominators produce null estimates, with the number of valid bootstrap samples recorded. Medians, IQRs, P1/P5/P95/P99 and ranges are descriptive; the reported paired confidence intervals are for means and pooled changes, rather than unlabelled intervals attached to medians. No significance tests or p-value thresholds were used. A degenerate interval for an unobserved event is not proof that the event cannot occur in other data or preprocessing settings.

These intervals quantify between-patient sampling uncertainty under this fixed cohort/annotation/processing setup. They do not capture annotation uncertainty, clinical diagnostic uncertainty, model-training variation, missing historical provenance, or the uncertainty of transferring results to other cohorts. The lesion-positive selection and the development/held-out reference exposure further limit interpretation.

## 5. Quality control, reproducibility and resources

{markdown_table(['Check', 'Result'], [(key, str(value)) for key, value in qc.items() if key not in ('resources', 'artifact_bytes', 'artifact_files')])}

Native CT/PET/reference correspondence, finite images, nonnegative quantitative PET, strict positive binary reference masks, native affine agreement and spatial units were checked for every examination before analysis. PET requires millimetre units; CT/reference headers may be unknown only under the existing shared convention with an affine matching PET. Actual header-unit counts are recorded in QC rather than silently converted. Every input file is hashed before and after its native read and again before and after production resampling. Production CT/PET/reference shapes and affines are checked for alignment; tagged foreground must exactly equal the independently produced binary foreground. All target foreground voxels are attributed to known native IDs. Native and target component volumes sum to examination TMTV.

{markdown_table(['Stage', 'Measured seconds', 'Peak process RSS (MiB)'], [(name, number(record['resources']['wall_seconds']), number(record['resources']['peak_process_RSS_MiB'])) for name, record in stages.items()])}

Measured scientific-stage function time totals **{process_seconds:,.3f} seconds ({process_seconds / 60:,.2f} minutes)**. Guarded-runner time totals **{runner_seconds:,.3f} seconds** and includes module import overhead after wrapper startup; neither sum includes pauses between stages or final report generation. Maximum recorded scientific-stage peak RSS is **{peak / 1024:.3f} GiB**. Report generation has its own timing and peak memory in `report-stage.json`. RSS is Linux process-lifetime `ru_maxrss`, not Python allocation size or GPU memory. The final file count and byte size, including the final report manifest, are recorded in the handoff and incremental research record; stage byte totals are explicitly measured before their own final manifest writes.

Elapsed wall time from native-runner startup to report text generation is approximately **{elapsed_to_report / 60:,.2f} minutes**, including processing, intervening checks and coordination pauses. The report manifest records its completion timestamp separately.

The full run uses the same existing environments as the smoke test: autopet3 for native components/statistics/plots (NumPy 2.4.6, nibabel 5.4.2, cc3d 4.1.0, Matplotlib 3.11.2), manu500 for production deterministic transforms (MONAI 1.5.1, PyTorch 2.12.1+cu130, NumPy 2.4.6, nibabel 5.3.2). No package directories were mixed and no installs occurred. Native and target array intermediates are lossless compressed files with recorded identities. Sources are archived because the branch remains uncommitted.

The optional pytest package is unavailable, so the repository pytest suite is not claimed to pass. All 17 original focused tests were reconfirmed, with two further full-scope regression checks. An unchanged original-checkout migration test fails because CRLF source-byte hashes differ from the approved LF-byte trainer pin. An LF-normalized diagnostic hash matches that pin exactly. No source normalization or pin update was applied. This concerns trainer resume authorization, which RQ-U2 never calls. Fail-on-call guards around the trainer migration/resume functions remained active during all three full analysis stages; their audits record zero calls. Reference component definitions, physical-volume/SUV calculations, bootstrap and production spatial mapping are independently covered by the focused tests. The migration fixture failure therefore does not affect this reference-only execution or its scientific calculations.

Four additional synthetic reporting tests cover threshold crossings, merge-component versus merge-event counts, empty categories, preserving historical-count discrepancies and flagging numerical-boundary sensitivity without reclassifying primary results. All ten report sections and the five supplementary vector figure layouts were also rendered from synthetic fixtures before cohort reporting.

### Historical count comparison

{markdown_table(['Quantity', 'Historical', 'Observed', 'Difference'], [
    ('All native components', 3304, extra['historical_count_check']['observed_components'], extra['historical_count_check']['difference_components']),
    ('Native components below 1 mL', 1957, extra['historical_count_check']['observed_small_components'], extra['historical_count_check']['difference_small_components']),
])}

{'Exact count agreement was obtained using the approved definitions; no discrepancy correction was applied.' if extra['historical_count_check']['exact_agreement'] else 'The discrepancy must be interpreted from the explicit count review recorded with this report; observed counts remain unchanged.'}

## 6. Scientific interpretation

The contrast between component-count share and physical-volume share quantifies why a voxel-weighted overlap score and lesion recall answer different questions. An otherwise perfect mask can lose many small components while losing little volume. This arithmetic helps interpret the preliminary research scores, but it does not demonstrate which lesions those models actually missed. A model-linked statement still requires the missing predictions, matching definitions and provenance.

{events} Current spacing/orientation and sampling-grid geometry must be considered when interpreting this result. Resampling can alter per-component attributed volume without changing connectivity; aggregate signed changes can conceal larger absolute or relative per-component changes. Changes near 1 mL can alter category membership, which is why native categories remain the prespecified analysis strata and threshold transitions are reported explicitly.

SUVmax and native size/voxel-count distributions describe reference annotation objects and uptake. They cannot establish lesion conspicuity without background/context measurements, or clinical importance without appropriate clinical validation. The scatter plots and stratified summaries are reference-only associations and are not causal explanations of trained-model failures.

## 7. Limitations

- Components are computational objects and may merge multiple clinical lesions or split one clinically considered lesion. Tiny components were not filtered or declared annotation errors.
- This is a fixed lesion-positive cohort. It cannot estimate patient-level specificity, negative-examination behaviour, diagnostic performance or external validity.
- The entire reference cohort is now exposed for descriptive EDA. The unavailable exact 128³ split cannot be reconstructed or invented. Future development must acknowledge this exposure; an untouched external or prospective test cohort would be preferable for final evaluation where feasible. Reusing these references in a new split cannot undo this exposure and must remain explicitly exploratory.
- Current specified MONAI 1.5.1 preprocessing is verified; the environment used by the historical 128³ run remains unverified. The results are not a retrospective reproduction claim for that historical preprocessing.
- Random augmentation, patch extraction, sampler coverage, network downsampling, optimization, checkpoint selection and actual model predictions were outside this primary study. No reference-only result can apportion causal responsibility among them.
- Threshold crossings use attributed target volume per native ID; they do not redefine the clinical identity or total volume of a merged target object. Size and voxel-count thresholds are research categories, not clinical importance thresholds.
- Primary categories preserve the inherited strict comparison of affine-determinant floating-point volumes. Nominal 1/10 mL target-grid boundaries can fall just below their mathematical threshold numerically. The explicit QC tallies quantify this sensitivity; a different numerical-boundary convention would require a separately versioned analysis rather than silently changing this run.
- Bootstrap intervals omit annotation uncertainty and model-training variation. Unobserved topology events cannot be ruled out under other native spacings, transforms or cohorts.
- The broad pytest suite remains unrun, with the isolated pre-existing migration fixture issue documented above. Focused scientific/QC checks do not establish model quality.

## 8. Supported, unsupported and inconclusive hypotheses

{markdown_table(['Hypothesis', 'Assessment'], [
    ('Sub-mL components can make a much larger contribution to component count than TMTV', 'Supported descriptively by the quantified count/volume shares; the direction follows size weighting, while this cohort establishes the magnitude.'),
    ('Loss of sub-mL components can reduce recall much more than mathematical Dice', 'Supported as a mathematical illustration on these references; not a model-performance result or bound.'),
    ('The specified deterministic preprocessing changes physical lesion representation', change_support),
    ('Current preprocessing causes disappearing/split/merged reference components', events + ' This says nothing causal about model misses.'),
    ('Size, voxel count or SUVmax explains the historical U-Net misses', 'Inconclusive: missing model artifacts and reference-only study design prevent this conclusion.'),
    ('RQ-U2 identifies the final segmentation architecture or methodology', 'Unsupported: no candidate methods were trained or compared in this study.'),
])}

## 9. Implications for subsequent experiments

The next experiments should distinguish detection sensitivity from delineation quality rather than promote a recipe by Dice alone. Prespecify lesion recall by native volume and native voxel count alongside Dice, unmatched false-positive volume and examination burden. Keep checkpoint selection and method promotion inside an explicit development/validation design, with patient-level grouping and the prior EDA exposure acknowledged. Compare candidate methods using common inputs, metric definitions, matching rules and checkpoint rules. Reserve genuinely untouched data for final evaluation when available; a newly assigned split of this already inspected cohort does not become an unseen test set retroactively.

Reference preservation is a prerequisite for spatial preprocessing, not sufficient evidence that a trained model will detect the represented object. If topology loss is absent or rare, a hypothesis that deterministic resampling alone erases the missed lesions receives less support for this verified setup; sampling, context, representation and loss/checkpoint tradeoffs remain separate questions. Physical-volume changes and 1 mL crossings still justify care in native-grid evaluation and stable native size strata.

The earlier sampling/loss pilot's recorded Dice/recall tradeoff remains preliminary and should motivate a controlled follow-up question, not an automatic promotion or rejection. Historical predictions and source/split records would permit a more direct C1/C2/C3 analysis by native size, voxel count, SUVmax and correspondence status. This report does not execute or implement that extension.

## 10. Prioritised recommendations for investigation

1. **Resolve evaluation provenance and future development roles.** Recover existing 128³ predictions, evaluation artifacts and split/checkpoint metadata if available; do not rerun inference as a substitute without separate approval. Define development-only analyses and how previous whole-cohort reference exposure will be acknowledged before any tuning or method promotion.
2. **Prespecify detection-aware evaluation and selection.** Plan a controlled development study using native small-component recall and false-positive volume alongside Dice, with explicit denominators, component matching and checkpoint rules. This is a proposed protocol, not authorization to train.
3. **Investigate sampler/patch coverage and objective tradeoffs separately.** The reference size/voxel distributions can motivate hypotheses about small-object coverage, context and weighting. Test one change at a time against the reproducible comparator under matched splits/resources; do not assume the previous pilot already settled the question.
4. **Evaluate preprocessing hypotheses conditionally on the observed geometry.** Use the recorded spacing, physical-volume changes and topology results to prioritize a controlled spacing/interpolation or representation study if justified. Retain quantitative SUV, alignment, full field of view and native-grid outputs. Absence of observed disappearance should reduce priority for explanations relying specifically on erased reference components, without ruling out other preprocessing effects.
5. **Consider architectural or other segmentation approaches only through additional matched studies.** Multi-scale context, representations or other methods remain candidate hypotheses. RQ-U2 provides input/evaluation context and does not select an architecture or final methodology. Do not start SAM 3, MedSAM2, MedGemma or any additional experiment under this authorization.

No training, inference, additional experiment, installation, manuscript edit, staging, commit or push was performed. Stop here for joint review of these findings and recommendations.
'''


def run(output):
    started = time.perf_counter()
    if (output / 'report-stage.json').exists():
        raise ValueError('Report already exists; preserve the completed report')
    stages = {name: verify_stage(output, name) for name in ('native', 'resampling', 'summary-stage')}
    native, resampling = stages['native'], stages['resampling']
    if native.get('cohort_scope') != 'full':
        raise ValueError('This research report requires the approved full cohort')
    summary = json.loads((output / 'summary.json').read_text())
    lesions = json.loads((output / 'lesions.json').read_text())
    exams = [{k: v if k in ('patient', 'case_id') else float(v) for k, v in row.items()}
             for row in read_csv(output / 'examinations.csv')]
    target_exams = read_csv(output / 'resampling_examinations.csv')
    edges = read_csv(output / 'correspondence_edges.csv')
    assert summary['examinations'] == 145 and summary['patients'] == 144
    assert len({r['component_id'] for r in lesions}) == len(lesions) == summary['components']
    assert len(exams) == len(native['cases']) == len(resampling['cases']) == 145
    assert {r['case_id'] for r in exams} == {r['case_id'] for r in native['cases']}
    multiplicity = {patient: sum(r['patient'] == patient for r in exams) for patient in {r['patient'] for r in exams}}
    assert sorted(multiplicity.values()) == [1] * 143 + [2]
    for exam in exams:
        rows = [r for r in lesions if r['case_id'] == exam['case_id']]
        assert len(rows) == exam['lesions']
        assert np.isclose(sum(r['native_ml'] for r in rows), exam['TMTV_ml'], rtol=1e-12, atol=1e-8)
        assert np.isclose(sum(r['target_ml'] for r in rows), exam['target_TMTV_ml'], rtol=1e-12, atol=1e-8)
    audits = [json.loads((output / f'guard-audit-{stage}.json').read_text()) for stage in ('native', 'resampling', 'summarize')]
    assert all(not any(audit['calls_to_guarded_migration_functions'].values()) for audit in audits)
    assert all(case['foreground_exact_agreement'] for case in resampling['cases'])
    compatibility = json.loads((output / 'cross_environment_geometry.json').read_text())
    assert compatibility['status'] == 'complete' and compatibility['images_checked'] == 435
    assert compatibility['native_PET_affines_exactly_equal_across_environments']
    smoke = ROOT / 'runs/analysis/reference-lesion-analysis/2026-12-07-smoke-v1'
    preflight = json.loads((ROOT / '.scratch/full-cohort-preflight/preflight-original.json').read_text())
    for name, expected in preflight['smoke_files'].items():
        assert file_hash(smoke / name) == expected, f'Preserved smoke artifact changed: {name}'
    smoke_lesions = json.loads((smoke / 'lesions.json').read_text())
    current_by_id = {row['component_id']: row for row in lesions}
    assert len(smoke_lesions) == 153
    for row in smoke_lesions:
        assert current_by_id[row['component_id']] == row, 'Full-cohort result differs from matched smoke component'
    for case in resampling['cases']:
        for affine in case['target_affines'].values():
            assert np.isclose(abs(np.linalg.det(np.array(affine)[:3, :3])) / 1000, .008, rtol=0, atol=1e-12)
    extra, tables = supplemental_statistics(lesions, exams, native, target_exams, edges)
    precision, precision_flags = boundary_precision_review(lesions)
    extra['boundary_precision_QC'] = precision
    qc = {'status': 'passed', 'patients': 144, 'examinations': 145, 'input_files_hashed': 435,
          'repeated_patient_visits': 'one patient has two examinations; clustered together',
          'unique_component_IDs': True, 'foreground_exact_agreement_examinations': 145,
          'attribution_and_TMTV_checks': 'passed for every examination',
          'target_voxel_ml': .008, 'migration_function_calls': 0,
          'source_and_artifact_hash_chains': 'passed',
          'cross_environment_geometry_images_checked': 435,
          'native_PET_affines_exact_across_nibabel_versions': True,
          'smoke_artifact_files_preserved': len(preflight['smoke_files']),
          'matched_smoke_component_results_exactly_equal': len(smoke_lesions),
          'boundary_precision_primary_categories_changed': False,
          'target_boundary_precision_label_flags': precision['target_category_differences_from_nominal_2mm_grid'],
          'spatial_units_by_modality': {name: {unit: sum(case['spatial_units'][i] == unit for case in native['cases'])
                                              for unit in sorted({case['spatial_units'][i] for case in native['cases']})}
                                       for i, name in enumerate(('CT', 'PET', 'reference'))}}
    for filename, rows in tables.items():
        write_csv(output / filename, rows)
    atomic_json(output / 'supplementary_summary.json', extra)
    atomic_json(output / 'historical_count_check.json', extra['historical_count_check'])
    atomic_json(output / 'qc.json', qc)
    atomic_json(output / 'boundary_precision_QC.json', precision)
    if precision_flags:
        write_csv(output / 'boundary_precision_flags.csv', precision_flags)
    else:
        (output / 'boundary_precision_flags.csv').write_text('component_id,case_id,grid,threshold_ml,stored_ml,primary_category,nominal_2mm_target_ml,nominal_2mm_target_category\n')
    supplemental_figures(output, lesions, tables)
    report = render_report(output, summary, extra, tables, native, resampling, stages, qc)
    report += report_tail(output, summary, extra, tables, stages, qc)
    (output / 'research_report.md').write_text(report, encoding='utf-8')
    pdfs = list(output.glob('*.pdf'))
    assert len(pdfs) == 12
    for path in pdfs:
        contents = path.read_bytes()
        assert contents.startswith(b'%PDF-') and b'%%EOF' in contents[-100:]
    record = stage_record('report', cohort_scope='full', status='complete',
                           completed_utc=datetime.now(timezone.utc).isoformat(),
                           summary_manifest_sha256=file_hash(output / 'summary-stage.json'),
                           resources=resources(started, output), historical_check=extra['historical_count_check'],
                           supplemental_method='same 10,000 patient-cluster samples and seed; descriptive tables, no new matching or model analysis',
                           artifacts={p.relative_to(output).as_posix(): file_hash(p) for p in output.rglob('*') if p.is_file()})
    atomic_json(output / 'report-stage.json', record)
    print(json.dumps({'status': 'complete', 'historical_counts': extra['historical_count_check'],
                      'PDF_figures': len(pdfs), 'resources': record['resources']}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.parent != (ROOT / 'runs/analysis/reference-lesion-analysis').resolve():
        parser.error('Use the existing study output directory')
    run(output)


if __name__ == '__main__':
    main()
