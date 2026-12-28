"""An axial display [slice, row, column] and its exact native PET transform."""
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
from nibabel import orientations as orient
import numpy as np

from methods.manu_unet.training_runtime import file_hash


PET = 'SUV.nii.gz'
CT = 'CTres.nii.gz'
REFERENCE = 'SEG.nii.gz'
AFFINE_ATOL = 1e-4


def same_grid(image, pet):
    return (image.shape == pet.shape and image.header.get_xyzt_units()[0] in ('mm', 'unknown')
            and np.allclose(image.affine, pet.affine, rtol=0, atol=AFFINE_ATOL))


@dataclass
class Exam:
    pet: nib.Nifti1Image
    ct: nib.Nifti1Image
    sources: dict[str, str]

    @classmethod
    def load(cls, folder: Path):
        pet, ct = (nib.load(folder / name) for name in (PET, CT))
        if (len(pet.shape) != 3 or min(pet.shape) < 1 or not np.isfinite(pet.affine).all()
                or abs(np.linalg.det(pet.affine[:3, :3])) < 1e-8 or pet.header.get_xyzt_units()[0] != 'mm'):
            raise ValueError('PET must have a finite invertible 3D grid in millimetres')
        if not same_grid(ct, pet):
            raise ValueError('CT is not aligned to the native PET grid')
        return cls(pet, ct, {name: file_hash(folder / name) for name in (PET, CT)})

    @property
    def orientation(self):
        # Columns increase toward right, rows toward posterior, slices toward superior.
        return orient.ornt_transform(orient.io_orientation(self.pet.affine),
                                     orient.axcodes2ornt(('R', 'P', 'S')))

    @property
    def display_to_native(self):
        return orient.inv_ornt_aff(self.orientation, self.pet.shape)

    def display(self, array):
        return orient.apply_orientation(array, self.orientation).transpose(2, 1, 0)

    def native(self, array):
        inverse = orient.ornt_transform(orient.axcodes2ornt(('R', 'P', 'S')),
                                        orient.io_orientation(self.pet.affine))
        return orient.apply_orientation(array.transpose(2, 1, 0), inverse)

    def volumes(self):
        suv, ct = (image.get_fdata(dtype=np.float32, caching='unchanged') for image in (self.pet, self.ct))
        if not np.isfinite(suv).all() or not np.isfinite(ct).all() or (suv < 0).any():
            raise ValueError('Expected finite CT and finite, nonnegative quantitative SUV')
        return self.display(suv), self.display(ct)

    def signature(self):
        return {'sources': self.sources, 'native_shape': list(self.pet.shape),
                'native_affine': self.pet.affine.tolist(), 'display_to_native': self.display_to_native.tolist()}

    def save_mask(self, path, display_mask):
        header = self.pet.header.copy()
        header.set_data_dtype(np.uint8)
        header.set_slope_inter(1.0, 0.0)
        mask = np.ascontiguousarray(self.native(display_mask), dtype=np.uint8)
        temporary = path.with_name('SEG_pred.tmp.nii.gz')
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(mask, self.pet.affine, header), temporary)
        temporary.replace(path)
