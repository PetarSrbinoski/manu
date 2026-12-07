"""CPU synthetic scientific-contract checks; stdlib unittest, no pytest needed."""
import hashlib
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import nibabel as nib
import numpy as np

from scripts.analyze_reference_lesions import (category, cluster_indices, correspondence,
    illustration, native_components, ratio_interval, selected_cases, statistical_summary,
    validate_images, voxel_volume, VOLUME_NAMES, stage_record, verify_stage, cohort_cases)
from methods.manu_unet.training_data import Case
from scripts.segmentation_metrics import components


def native_row(n, volume=.1, patient='p'):
    return {'native_id': n, 'native_ml': volume, 'patient': patient, 'case_id': 'p/e',
            'native_voxels': 1, 'SUVmax': 3., 'volume_category': category(volume), 'voxel_category': '1'}


class NativeTests(unittest.TestCase):
    def test_full_cohort_scope_preserves_repeated_patient(self):
        cases = [Case(f'p{i}', 'visit1') for i in range(144)] + [Case('p0', 'visit2')]
        with patch('scripts.analyze_reference_lesions.discover_cases', return_value=cases):
            recovered, patients, exams, count = cohort_cases(Path('/synthetic'), 'full')
        self.assertEqual(recovered, cases)
        self.assertEqual((exams, count), (145, 144))
        self.assertEqual(len(patients), 144)

    def test_full_cohort_rejects_unexpected_inventory(self):
        with patch('scripts.analyze_reference_lesions.discover_cases', return_value=[Case('p', 'e')]):
            with self.assertRaisesRegex(ValueError, '145 examinations'):
                cohort_cases(Path('/synthetic'), 'full')

    def test_affine_determinant_not_spacing_product(self):
        affine = np.array([[-2, 1, 0, 5], [0, 3, 0, 0], [0, 0, 4, 0], [0, 0, 0, 1.]])
        self.assertAlmostEqual(voxel_volume(affine), .024)
        with self.assertRaises(ValueError):
            voxel_volume(np.zeros((4, 4)))

    def test_18_connectivity_suv_and_TMTV(self):
        mask = np.zeros((7, 7, 7), np.uint8)
        mask[1, 1, 1] = mask[2, 2, 1] = mask[3, 3, 2] = 1
        pet = np.zeros(mask.shape, float)
        pet[1, 1, 1], pet[2, 2, 1], pet[3, 3, 2] = 2, 17.125, 6
        labels, rows = native_components(mask, pet, np.diag([2, 3, 4, 1]), 'p/e', 'p')
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['SUVmax'], 17.125)
        self.assertEqual(rows[0]['native_voxels'], 2)
        self.assertAlmostEqual(sum(r['native_ml'] for r in rows), .072)
        np.testing.assert_array_equal(labels, native_components(np.asfortranarray(mask), pet,
                                     np.diag([2, 3, 4, 1]), 'p/e', 'p')[0])
        with self.assertRaises(ValueError):
            native_components(mask.astype(float) + .1, pet, np.eye(4), 'p/e', 'p')
        with self.assertRaises(ValueError):
            native_components(mask, pet - 1, np.eye(4), 'p/e', 'p')

    def test_boundaries_and_illustration(self):
        self.assertEqual(category(.05), '0.05_to_lt0.1')
        self.assertEqual(category(1.), '1_to_lt10')
        result = illustration(100, 1, 100, 90)
        self.assertAlmostEqual(result['hypothetical_Dice'], 198 / 199)
        self.assertEqual(result['hypothetical_component_recall'], .1)
        self.assertEqual(illustration(1, 1, 2, 2)['hypothetical_Dice'], 0)

    def test_geometry_units_binary_and_pet(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('CT.nii.gz', 'SUV.nii.gz', 'SEG.nii.gz')]
            for path in paths:
                image = nib.Nifti1Image(np.ones((3, 3, 3), np.float32), np.diag([2., 2., 2., 1.]))
                image.header.set_xyzt_units('mm')
                nib.save(image, path)
            validate_images(paths)
            bad = nib.Nifti1Image(-np.ones((3, 3, 3), np.float32), np.diag([2., 2., 2., 1.]))
            bad.header.set_xyzt_units('mm')
            nib.save(bad, paths[1])
            with self.assertRaises(ValueError):
                validate_images(paths)

    def test_selection_includes_all_visits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for patient in ('a', 'b', 'c', 'd', 'e', 'f'):
                for exam in ('visit1', 'visit2'):
                    folder = root / patient / exam
                    folder.mkdir(parents=True)
                    for name in ('CTres.nii.gz', 'SUV.nii.gz', 'SEG.nii.gz'):
                        (folder / name).touch()
            cases, patients, _, _ = selected_cases(root)
            expected = sorted('abcdef', key=lambda p: hashlib.sha256(f'RQ-U2-smoke-v1|{p}'.encode()).hexdigest())[:5]
            self.assertEqual(patients, expected)
            self.assertEqual(len(cases), 10)


class GraphTests(unittest.TestCase):
    def graph(self, tags, ids):
        return correspondence([native_row(n) for n in ids], tags, tags > 0, np.diag([2, 2, 2, 1]))

    def test_disappearance_and_survival(self):
        tags = np.zeros((5, 5, 5), np.uint32)
        tags[1, 1, 1] = 1
        rows, _, _ = self.graph(tags, (1, 2))
        self.assertEqual([r['status'] for r in rows], ['survival', 'disappearance'])
        self.assertEqual(rows[1]['relative_change'], -1)
        self.assertAlmostEqual(rows[0]['target_ml'], .008)

    def test_merging(self):
        tags = np.zeros((5, 5, 5), np.uint32)
        tags[1, 1, 1], tags[2, 1, 1] = 1, 2
        rows, edges, count = self.graph(tags, (1, 2))
        self.assertEqual([r['status'] for r in rows], ['merging', 'merging'])
        self.assertEqual(count, 1)
        self.assertEqual(sum(e['voxels'] for e in edges), 2)
        self.assertAlmostEqual(sum(r['target_ml'] for r in rows), .016)

    def test_splitting(self):
        tags = np.zeros((7, 7, 7), np.uint32)
        tags[1, 1, 1] = tags[5, 5, 5] = 1
        rows, _, count = self.graph(tags, (1,))
        self.assertEqual(rows[0]['status'], 'splitting')
        self.assertEqual(count, 2)

    def test_complex_connected_graph(self):
        tags = np.zeros((8, 8, 8), np.uint32)
        tags[1, 1, 1], tags[2, 1, 1], tags[6, 6, 6] = 1, 2, 1
        rows, _, count = self.graph(tags, (1, 2))
        self.assertEqual([r['status'] for r in rows], ['complex', 'complex'])
        self.assertEqual(count, 2)

    def test_foreground_attribution_failures(self):
        tags = np.zeros((3, 3, 3), np.uint32)
        tags[1, 1, 1] = 2
        with self.assertRaises(ValueError):
            self.graph(tags, (1,))
        with self.assertRaises(ValueError):
            correspondence([native_row(2)], tags, np.zeros_like(tags), np.eye(4))
        with self.assertRaises(ValueError):
            correspondence([native_row(2)], tags.astype(float) / 3, tags > 0, np.eye(4))


class StatisticsTests(unittest.TestCase):
    def test_stage_provenance_and_intermediate_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            artifact = output / 'fixture.txt'
            artifact.write_text('native component IDs')
            checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
            record = stage_record('native', status='complete', artifacts={'fixture.txt': checksum})
            (output / 'native.json').write_text(json.dumps(record))
            self.assertEqual(verify_stage(output, 'native')['protocol'], 'RQ-U2-v1')
            artifact.write_text('corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                verify_stage(output, 'native')

    def test_cluster_ratios_recompute_with_repeated_visits(self):
        # Patient A contributes two visits, B one. A is sampled as one cluster.
        patients, draws = cluster_indices(['a', 'a', 'b'])
        self.assertEqual(patients, ['a', 'b'])
        np.testing.assert_array_equal(draws, cluster_indices(['b', 'a'])[1])
        result = ratio_interval([2, 0], [4, 1], draws)
        self.assertEqual(result['estimate'], .4)
        self.assertEqual(result['ci95_low'], 0.)
        self.assertEqual(result['ci95_high'], .5)
        self.assertEqual(result['valid_bootstrap_resamples'], 10000)
        expected = np.array([0., .4, .5])
        observed = np.unique(np.array([2, 0])[draws].sum(1) / np.array([4, 1])[draws].sum(1))
        np.testing.assert_array_equal(observed, expected)

    def test_zero_categories_and_zero_small_share_are_retained(self):
        rows = []
        exams = []
        for patient, volume in [('a', 2.), ('b', .1)]:
            row = native_row(1, volume, patient)
            row.update(target_ml=volume, target_voxels=1, signed_change_ml=0., absolute_change_ml=0.,
                       relative_change=0., status='survival', category_crossing=False)
            rows.append(row)
            small = volume if volume < 1 else 0.
            exams.append({'patient': patient, 'lesions': 1, 'TMTV_ml': volume,
                          'small_TMTV_ml': small, 'small_TMTV_share': small / volume,
                          **illustration(volume, small, 1, int(volume < 1))})
        summary, table = statistical_summary(rows, exams)
        self.assertEqual(summary['examination_distributions']['small_TMTV_share']['min'], 0.)
        empty = [r for r in table if r['stratum'] == 'volume_category' and r['category'] == VOLUME_NAMES[0]]
        self.assertEqual(len(empty), 2)
        self.assertTrue(all(r['estimate'] == 0 for r in empty))


if __name__ == '__main__':
    unittest.main()
