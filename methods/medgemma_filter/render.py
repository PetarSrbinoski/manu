"""What MedGemma sees for one candidate: four views and a short text. Nothing here reads the reference mask.

Views: whole-body coronal PET projection with the candidate boxed, axial PET crop, axial CT crop, coronal PET crop.
The model card says MedGemma was mainly evaluated on single images, so the default is one 896x896 picture with four
panels; `separate` passes four images instead.

PET display modes (the preprocessing menu for this model; PET is shown dark on white, 0 to the maximum below):
  suv   : 0-10 SUV;             text in SUV
  liver : 0-5 x liver median;   text in multiples of liver uptake
  p99   : 0 to the 99th percentile of SUV inside this examination's body; text in SUV. Air must be left out: over
          all positive voxels the percentile is about SUV 2.4 and nearly the whole body turns black.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from methods.medgemma_filter.candidates import DISTANCE_ORGANS, FAR_MM, ORGAN_NAMES

PET_MODES = ('suv', 'liver', 'p99')
LAYOUTS = ('panel', 'separate')
CT_WINDOW = (-160.0, 240.0)
CROP_MM = 160.0
SIZE = 896                       # MedGemma input size
VIEWS = ('whole-body PET projection, front view', 'axial PET', 'axial CT', 'coronal PET')
BOX = (220, 30, 30)


def pet_max(mode: str, pet: np.ndarray, ct: np.ndarray, liver: float) -> float:
    if mode == 'suv':
        return 10.0
    if mode == 'liver':
        return 5.0 * liver
    if mode == 'p99':
        body = pet[(ct > -300) & (pet > 0.1)]
        if not body.size:
            raise ValueError('no body voxels for the p99 window')
        return float(np.percentile(body, 99))
    raise ValueError(f'unknown PET mode {mode!r}; choose from {PET_MODES}')


def _pet(a, top):
    return (255 * (1 - np.clip(a / top, 0, 1))).astype(np.uint8)


def _ct(a):
    lo, hi = CT_WINDOW
    return (255 * np.clip((a - lo) / (hi - lo), 0, 1)).astype(np.uint8)


def _view(plane: np.ndarray, spacing: tuple, box: tuple, size: int, crop_mm: float | None, fill: int) -> Image.Image:
    """`plane` is [horizontal, vertical] in canonical axes. Shown in radiological convention: patient right on the
    image left, and anterior (axial) or head (coronal) at the top."""
    (h0, h1), (v0, v1) = box
    if crop_mm:
        half = max(crop_mm / 2, 0.6 * max((h1 - h0) * spacing[0], (v1 - v0) * spacing[1]))   # large lesions still fit
        ch, cv = (h0 + h1) / 2 * spacing[0], (v0 + v1) / 2 * spacing[1]
    else:
        half = max(plane.shape[0] * spacing[0], plane.shape[1] * spacing[1]) / 2
        ch, cv = plane.shape[0] * spacing[0] / 2, plane.shape[1] * spacing[1] / 2
    right, top = ch + half, cv + half                     # image x = 0 and y = 0, in mm
    scale = size / (2 * half)
    # Output pixel -> pixel of the flipped plane, physical aspect ratio kept.
    affine = (1 / (scale * spacing[0]), 0, plane.shape[0] - right / spacing[0],
              0, 1 / (scale * spacing[1]), plane.shape[1] - top / spacing[1])
    flipped = Image.fromarray(np.ascontiguousarray(plane.T[::-1, ::-1]))
    image = flipped.transform((size, size), Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR,
                              fillcolor=fill).convert('RGB')
    pad = 0.012 * size                                    # the box stays outside the uptake it marks
    ImageDraw.Draw(image).rectangle(((right - h1 * spacing[0]) * scale - pad, (top - v1 * spacing[1]) * scale - pad,
                                     (right - h0 * spacing[0]) * scale + pad, (top - v0 * spacing[1]) * scale + pad),
                                    outline=BOX, width=max(2, size // 220))
    return image


class ExamViews:
    """Holds one examination's arrays, projection and display maximum for all of its candidates."""

    def __init__(self, exam: dict, liver: float, mode: str):
        self.pet, self.ct, self.sp = exam['pet'], exam['ct'], tuple(float(s) for s in exam['spacing'])
        self.top = pet_max(mode, self.pet, self.ct, liver)
        self.mip = _pet(self.pet.max(axis=1), self.top)

    def images(self, box: tuple[slice, ...], hot: tuple[int, int, int], layout: str = 'panel') -> list[Image.Image]:
        if layout not in LAYOUTS:
            raise ValueError(f'unknown layout {layout!r}')
        size = SIZE // 2 if layout == 'panel' else SIZE
        (x, y, z), sp = [(s.start, s.stop) for s in box], self.sp
        _, hy, hz = hot                                    # slices through the hottest voxel
        views = [_view(self.mip, (sp[0], sp[2]), (x, z), size, None, 255),
                 _view(_pet(self.pet[:, :, hz], self.top), (sp[0], sp[1]), (x, y), size, CROP_MM, 255),
                 _view(_ct(self.ct[:, :, hz]), (sp[0], sp[1]), (x, y), size, CROP_MM, 0),
                 _view(_pet(self.pet[:, hy, :], self.top), (sp[0], sp[2]), (x, z), size, CROP_MM, 255)]
        if layout == 'separate':
            return views
        panel = Image.new('RGB', (SIZE, SIZE), 'white')
        for i, v in enumerate(views):
            panel.paste(v, ((i % 2) * size, (i // 2) * size))
        draw = ImageDraw.Draw(panel)
        draw.line([(size, 0), (size, SIZE)], fill=(90, 90, 90), width=3)
        draw.line([(0, size), (SIZE, size)], fill=(90, 90, 90), width=3)
        return [panel]


def location(row) -> str:
    inside = sorted(((float(row[f'in_{o}']), o) for o in ORGAN_NAMES), reverse=True)
    parts = [f'{100 * f:.0f}% inside the {o.replace("_", " ")}' for f, o in inside if f >= 0.05]
    if parts:
        return ', '.join(parts)
    distance, name = min((float(row[f'mm_{o}']), o) for o in DISTANCE_ORGANS)
    if distance >= FAR_MM:
        return 'outside the segmented organs'
    return f'outside the segmented organs, {distance:.0f} mm from the {name.replace("_", " ")}'


LESION = 'lymphoma lesion'
OTHER = 'normal physiological uptake or another non-lymphoma finding'


def prompt(row, mode: str, layout: str = 'panel', lesion_first: bool = True) -> str:
    where = ('The picture has four panels: top left, {}; top right, {}; bottom left, {}; bottom right, {}.'
             if layout == 'panel' else 'The images are, in order: {}; {}; {}; {}.').format(*VIEWS)
    if mode == 'liver':
        uptake = (f"maximum uptake {float(row['suvmax_liver']):.1f} x liver, "
                  f"mean uptake {float(row['suvmean_liver']):.1f} x liver")
    else:
        uptake = f"SUVmax {float(row['suvmax']):.1f}, SUVmean {float(row['suvmean']):.1f}"
    a, b = (LESION, OTHER) if lesion_first else (OTHER, LESION)
    return ('This is an FDG PET/CT examination of a patient with lymphoma. ' + where +
            ' PET is shown with high uptake dark. The red box marks one region of uptake.\n'
            f"Measurements of the marked region: {uptake}, volume {float(row['volume_ml']):.2f} mL. "
            f'Location: {location(row)}.\n'
            f'What is the marked region?\nA: {a}\nB: {b}\nAnswer with the letter A or B only.')
