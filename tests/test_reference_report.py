"""Synthetic regression checks for the reference-only research report."""
import tempfile
from pathlib import Path
import unittest

from scripts.analyze_reference_lesions import category, illustration, statistical_summary
from scripts.report_reference_lesions import supplemental_statistics, render_report, boundary_precision_review


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.lesions = []
        self.edges = []
        specifications = [('a/e1', 1, .9, 1.1, 'survival', 1),
                          ('a/e2', 1, 1.1, .8, 'survival', 1),
                          ('b/e1', 1, .2, 0., 'disappearance', None),
                          ('c/e1', 1, .5, .6, 'merging', 1),
                          ('c/e1', 2, .5, .4, 'merging', 1)]
        for case, component, volume, target, status, target_id in specifications:
            self.lesions.append({'case_id': case, 'patient': case.split('/')[0], 'native_id': component,
                'component_id': f'{case}:{component}', 'native_ml': volume, 'native_voxels': round(volume * 100),
                'target_ml': target, 'target_voxels': round(target * 100), 'SUVmax': volume * 4,
                'volume_category': category(volume), 'voxel_category': 'ge50' if volume >= .5 else '20-49',
                'target_category': category(target) if target else 'absent', 'status': status,
                'signed_change_ml': target - volume, 'absolute_change_ml': abs(target - volume),
                'relative_change': (target - volume) / volume,
                'category_crossing': not target or category(target) != category(volume)})
            if target_id:
                self.edges.append({'case_id': case, 'native_id': component, 'target_id': target_id})
        self.exams, self.target_exams, self.native = [], [], {'cases': []}
        for case in ('a/e1', 'a/e2', 'b/e1', 'c/e1'):
            rows = [r for r in self.lesions if r['case_id'] == case]
            volume = sum(r['native_ml'] for r in rows)
            target = sum(r['target_ml'] for r in rows)
            small = [r for r in rows if r['native_ml'] < 1]
            small_volume = sum(r['native_ml'] for r in small)
            self.exams.append({'patient': case.split('/')[0], 'case_id': case, 'lesions': len(rows),
                'TMTV_ml': volume, 'small_TMTV_ml': small_volume, 'small_TMTV_share': small_volume / volume,
                'small_lesions': len(small), 'paired_TMTV_signed_change_ml': target - volume,
                'paired_TMTV_relative_change': (target - volume) / volume,
                **illustration(volume, small_volume, len(rows), len(small))})
            self.target_exams.append({'case_id': case, 'target_components': int(target > 0)})
            self.native['cases'].append({'native_spacing_mm': [2, 2, 2.5], 'native_voxel_ml': .01})

    def test_threshold_crossings_and_event_counts(self):
        summary, tables = supplemental_statistics(self.lesions, self.exams, self.native, self.target_exams, self.edges)
        self.assertEqual(summary['threshold_crossings']['native_lt1_to_target_ge1']['numerator'], 1)
        self.assertEqual(summary['threshold_crossings']['native_lt1_to_target_ge1']['denominator'], 4)
        self.assertEqual(summary['threshold_crossings']['native_ge1_to_surviving_target_lt1']['numerator'], 1)
        merging = next(r for r in tables['component_topology.csv'] if r['status'] == 'merging')
        self.assertEqual(merging['native_components'], 2)
        self.assertEqual(summary['topology_groups']['merging'], 1)
        self.assertEqual(summary['totals']['target_components'], 3)

    def test_empty_transitions_and_historical_discrepancy_not_forced(self):
        summary, tables = supplemental_statistics(self.lesions, self.exams, self.native, self.target_exams, self.edges)
        self.assertEqual(len(tables['volume_category_transitions.csv']), 56)
        empty = next(r for r in tables['volume_category_transitions.csv'] if r['native_category'] == 'ge10')
        self.assertEqual(empty['components'], 0)
        self.assertIsNone(empty['estimate'])
        self.assertFalse(summary['historical_count_check']['exact_agreement'])
        self.assertEqual(summary['historical_count_check']['observed_components'], 5)
        self.assertEqual(summary['historical_count_check']['difference_components'], 5 - 3304)

    def test_report_keeps_mathematical_and_model_results_distinct(self):
        extra, tables = supplemental_statistics(self.lesions, self.exams, self.native, self.target_exams, self.edges)
        extra['boundary_precision_QC'] = boundary_precision_review(self.lesions)[0]
        summary, _ = statistical_summary(self.lesions, self.exams)
        report = render_report(Path('/private/synthetic-run'), summary, extra, tables, self.native, {},
                               {'native': {'resources': {'wall_seconds': 1., 'peak_process_RSS_MiB': 100.}}}, {})
        self.assertIn('not measured model performance', report)
        self.assertIn('not the full volume of a merged target', report)
        self.assertIn('Historical counts differ', report)

    def test_boundary_precision_flags_do_not_reclassify_primary_results(self):
        row = dict(self.lesions[0], target_voxels=125, target_ml=.9999999999999998,
                   target_category=category(.9999999999999998))
        original = row.copy()
        review, flags = boundary_precision_review([row])
        self.assertFalse(review['primary_categories_changed'])
        self.assertEqual(row, original)
        self.assertEqual(review['target_category_differences_from_nominal_2mm_grid'], 1)
        self.assertEqual(review['primary_native_lt1_to_target_ge1'], 0)
        self.assertEqual(review['nominal_target_native_lt1_to_target_ge1_for_QC_only'], 1)
        self.assertEqual(flags[0]['nominal_2mm_target_ml'], 1.)


if __name__ == '__main__':
    unittest.main()
