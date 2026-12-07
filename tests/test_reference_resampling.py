"""Production MONAI synthetic mapping checks; run in specified 1.5.1 environment."""
import tempfile
from pathlib import Path
import unittest

import nibabel as nib
import numpy as np

from methods.manu_unet.analyze_reference_resampling import preprocess


class ProductionMappingTests(unittest.TestCase):
    def check(self, affine, mask):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ('CT.nii.gz', 'SUV.nii.gz', 'SEG.nii.gz')]
            for path, data in zip(paths, (np.zeros(mask.shape, np.float32), np.full(mask.shape, 4.25, np.float32), mask > 0)):
                image = nib.Nifti1Image(data.astype(np.float32), affine)
                image.header.set_xyzt_units('mm')
                nib.save(image, path)
            tags, binary, target_affine, shapes, _, params = preprocess(paths, mask)
            np.testing.assert_array_equal(tags > 0, binary > 0)
            np.testing.assert_allclose(nib.affines.voxel_sizes(target_affine), (2, 2, 2))
            self.assertEqual(params['mode'], ['bilinear', 'bilinear', 'nearest'])
            self.assertEqual(len(set(tuple(s) for s in shapes.values())), 1)
            return tags, binary, target_affine

    def test_flipped_anisotropic_nontrivial_orientation(self):
        mask = np.zeros((9, 11, 13), np.uint32)
        mask[1:3, 2:5, 4:7] = 1
        mask[7, 8, 10] = 2
        affine = np.array([[0, -3, 0, 30], [1.5, 0, 0, -7], [0, 0, -4, 48], [0, 0, 0, 1.]])
        self.check(affine, mask)

    def test_subvoxel_component_can_disappear(self):
        mask = np.zeros((9, 9, 9), np.uint32)
        mask[1, 1, 1] = 1
        tags, _, _ = self.check(np.eye(4), mask)
        self.assertFalse((tags == 1).any())

    def test_bridge_loss_splits_representation(self):
        # Native connected blocks with a 1-mm bridge missing at the 2-mm grid.
        mask = np.zeros((13, 9, 9), np.uint32)
        mask[0:5, 0:5, 0:5] = 1
        mask[8:13, 0:5, 0:5] = 1
        mask[4:9, 1, 1] = 1
        tags, _, _ = self.check(np.eye(4), mask)
        self.assertTrue((tags[:3] > 0).any())
        self.assertTrue((tags[4:] > 0).any())
        self.assertFalse((tags[3] > 0).any())

    def test_two_native_ids_remain_fully_attributed(self):
        mask = np.zeros((9, 9, 9), np.uint32)
        mask[0:3, :, :] = 1
        mask[4:7, :, :] = 2
        tags, _, _ = self.check(np.eye(4), mask)
        self.assertEqual(set(np.unique(tags)), {0, 1, 2})


if __name__ == '__main__':
    unittest.main()
