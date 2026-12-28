"""Slice-local boxes and point-prompted propagation, without reference masks."""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from methods.promptable_click.core import EmbeddingCache, predict_point, to_rgb
from .models import parse_boxes, validate_box


def pad_frame(rgb):
    height, width = rgb.shape[:2]
    size = max(height, width)
    top, left = (size - height) // 2, (size - width) // 2
    image = Image.new('RGB', (size, size))
    image.paste(Image.fromarray(rgb), (left, top))
    return image, top, left


def box_to_prompt(box, height, width, top, left, size, z, display_to_native):
    y0, x0, y1, x1 = box
    y0, y1 = max(0, math.floor(y0 * size / 1000 - top)), min(height, math.ceil(y1 * size / 1000 - top))
    x0, x1 = max(0, math.floor(x0 * size / 1000 - left)), min(width, math.ceil(x1 * size / 1000 - left))
    if y0 >= y1 or x0 >= x1:
        return None
    x, y = (x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2
    voxel = (display_to_native @ [x, y, z, 1])[:3].astype(int).tolist()
    return {'box': [y0, x0, y1, x1], 'point': [x, y], 'native_voxel': voxel}


def localize_exam(exam, localize, stride, overlays):
    suv, ct = exam.volumes()
    depth, height, width = suv.shape
    transform = exam.display_to_native
    indices = sorted(set(range(0, depth, stride)) | {depth - 1})
    records = []
    saved = 0
    for n, z in enumerate(indices, 1):
        image, top, left = pad_frame(to_rgb(ct[z], suv[z]))
        try:
            boxes = parse_boxes(localize(image))
        except (TypeError, ValueError) as error:
            raise ValueError(f'Axial slice {z}: malformed MedGemma answer: {error}') from error
        prompts = []
        for box in boxes:
            prompt = box_to_prompt(box, height, width, top, left, image.width, z, transform)
            if prompt is not None:
                prompts.append({**prompt, 'box_normalized': box})
        records.append({'slice': z, 'prompts': prompts, 'padding_only_boxes': len(boxes) - len(prompts)})
        if prompts and saved < 8:
            draw = ImageDraw.Draw(image)
            for prompt in prompts:
                y0, x0, y1, x1 = prompt['box']
                x, y = prompt['point']
                draw.rectangle((left + x0, top + y0, left + x1 - 1, top + y1 - 1), outline='red', width=2)
                draw.ellipse((left + x - 2, top + y - 2, left + x + 2, top + y + 2), fill='yellow')
            overlays.mkdir(parents=True, exist_ok=True)
            image.save(overlays / f'axial-{z:04}.png')
            saved += 1
        if n % 25 == 0 or n == len(indices):
            print(f'  axial slices {n}/{len(indices)}', flush=True)
    return {'display_shape': [depth, height, width], 'slices': records}


def validated_seeds(exam, localized, stride):
    depth, height, width = localized['display_shape']
    if (depth, height, width) != exam.display(np.broadcast_to(0, exam.pet.shape)).shape:
        raise ValueError('Localization display shape does not match PET')
    seen = set()
    for record in localized['slices']:
        z = record['slice']
        if type(z) is not int or not 0 <= z < depth or z in seen:
            raise ValueError('Invalid or duplicate axial slice')
        seen.add(z)
        top, left = (max(height, width) - height) // 2, (max(height, width) - width) // 2
        for prompt in record['prompts']:
            box = validate_box(prompt['box_normalized'])
            expected = box_to_prompt(box, height, width, top, left, max(height, width), z, exam.display_to_native)
            if expected is None or any(prompt.get(key) != value for key, value in expected.items()):
                raise ValueError('Prompt does not round-trip through the recorded geometry')
            yield z, *expected['point']
    if seen != set(range(0, depth, stride)) | {depth - 1}:
        raise ValueError('Missing or unexpected slices for the recorded localization stride')


def segment_seeds(suv, ct, seeds, backend, propagation, *, point_predict=predict_point):
    """Propagate in both directions from explicit positive (slice, x, y) seeds."""
    depth, height, width = suv.shape
    pred = np.zeros(suv.shape, bool)
    cache = EmbeddingCache(backend, ct, suv, size=4)
    for z0, x, y in sorted(set(seeds)):
        mask, score = point_predict(backend, cache(z0), [float(x), float(y)], height, width)
        if not np.isfinite(score) or score < 0 or not mask[y, x]:
            continue
        pred[z0] |= mask
        floor = propagation['min_suv_fraction'] * float(suv[z0][mask].max())
        for step in (1, -1):
            previous = mask
            for offset in range(1, propagation['max_slices'] + 1):
                z = z0 + offset * step
                if not 0 <= z < depth:
                    break
                hot = np.where(previous, suv[z], -np.inf)
                row, col = np.unravel_index(int(hot.argmax()), hot.shape)
                if not np.isfinite(hot[row, col]) or float(hot[row, col]) < floor:
                    break
                current, score = point_predict(backend, cache(z), [float(col), float(row)], height, width)
                current &= ndimage.binary_dilation(previous, iterations=propagation['dilate_pixels'])
                if not np.isfinite(score) or score < 0 or not current[row, col]:
                    break
                pred[z] |= current
                previous = current
    return pred
