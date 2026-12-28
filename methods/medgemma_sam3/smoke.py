"""Exercise the real model API on synthetic pixels before accessing any exam."""
import time

import numpy as np
from PIL import Image, ImageDraw

from methods.promptable_click.core import predict_point
from .models import load_medgemma, load_sam3, parse_boxes


def smoke(cache_dir, model):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; check the GPU driver and PyTorch wheel')
    devices = range(torch.cuda.device_count())
    for device in devices:
        print(f'GPU {device}: {torch.cuda.get_device_name(device)}', flush=True)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    image = Image.new('RGB', (320, 256))
    ImageDraw.Draw(image).ellipse((128, 96, 192, 160), fill=(250, 190, 120))
    if model == 'medgemma':
        # Localization always supplies a square frame.
        square = Image.new('RGB', (320, 320))
        square.paste(image, (0, 32))
        answer = load_medgemma(cache_dir)(square)
        print(f'MedGemma JSON: {parse_boxes(answer)}')
    else:
        backend = load_sam3(cache_dir)
        mask, score = predict_point(backend, backend.embed(np.asarray(image)), [160., 128.], 256, 320)
        if mask.shape != (256, 320) or not np.isfinite(score):
            raise RuntimeError(f'Unexpected mask or object score: {mask.shape}, {score}')
        print(f'SAM 3 mask: {mask.shape}; foreground pixels={mask.sum()}; object score={score:.3f}')
    print(f'Elapsed: {time.perf_counter() - started:.1f}s; peak PyTorch allocation GiB per GPU: '
          f'{[round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in devices]}', flush=True)
