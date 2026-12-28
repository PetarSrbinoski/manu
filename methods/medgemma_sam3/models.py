"""Pinned, local-only inference adapters for both foundation models."""
import json
from pathlib import Path
import re


MEDGEMMA = 'google/medgemma-2-26B-A4B-it'
SAM3 = 'facebook/sam3'
SNAPSHOTS = {
    MEDGEMMA: ('7b3cfd24a9016d61812993108993b225c840f38e', (
        'chat_template.jinja', 'config.json', 'generation_config.json', 'model.safetensors.index.json',
        'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors',
        'processor_config.json', 'tokenizer.json', 'tokenizer_config.json',
    )),
    SAM3: ('3c879f39826c281e95690f02c7821c4de09afae7', (
        'config.json', 'model.safetensors', 'processor_config.json', 'tokenizer.json',
        'tokenizer_config.json', 'special_tokens_map.json', 'merges.txt', 'vocab.json',
    )),
}
WEIGHT_BYTES = {'model-00001-of-00002.safetensors': 49_832_356_572,
                'model-00002-of-00002.safetensors': 1_779_652_776,
                'model.safetensors': 3_439_938_512}

PROMPT = """This is one axial FDG PET/CT image. The red and blue channels show FDG uptake
at two display windows; the green channel shows CT anatomy. Locate each focus suspicious
for FDG-avid lymphoma on this slice. Do not box normal physiologic uptake.

Return only a JSON list of objects with "box_2d" and "label" fields. Coordinates are
[y_min, x_min, y_max, x_max], normalized from 0 to 1000 over the whole image
(including any black padding), with top-left origin. Example:
[{"box_2d": [100, 300, 220, 450], "label": "suspected lymphoma"}]
If there is no suspicious focus, return []."""


def snapshot(cache_dir, model_id, *, download=False):
    from huggingface_hub import snapshot_download

    revision, files = SNAPSHOTS[model_id]
    path = Path(snapshot_download(model_id, revision=revision, cache_dir=cache_dir,
                                  allow_patterns=list(files), local_files_only=not download))
    missing = []
    for name in files:
        actual = (path / name).stat().st_size if (path / name).is_file() else 0
        if actual == 0 or (name in WEIGHT_BYTES and actual != WEIGHT_BYTES[name]):
            missing.append(name)
    if missing:
        raise ValueError(f'Incomplete {model_id} snapshot; run download. Missing: {", ".join(missing)}')
    return path


def parse_boxes(text):
    answer = text.rsplit('Final Answer:', 1)[-1].strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', answer, re.IGNORECASE | re.DOTALL)
    if fence:
        answer = fence.group(1)
    boxes = json.loads(answer)
    if not isinstance(boxes, list):
        raise ValueError('Expected a JSON list of boxes')
    return [validate_box(item.get('box_2d') if isinstance(item, dict) else None) for item in boxes]


def validate_box(box):
    if (not isinstance(box, list) or len(box) != 4
            or any(type(n) not in (int, float) or not 0 <= n <= 1000 for n in box)
            or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError('Invalid normalized box: expected four ordered numbers in [0, 1000]')
    return box


def localize_text(model, processor, image):
    import torch

    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image}, {'type': 'text', 'text': PROMPT},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False,
        tokenize=True, return_dict=True, return_tensors='pt').to(model.device)
    tokens = inputs['input_ids']
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=1024)[0, tokens.shape[-1]:]
    raw = processor.decode(output, skip_special_tokens=False)
    return processor.parse_response(raw, prefix=tokens)['content']


def load_medgemma(cache_dir):
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('MedGemma 26B requires a CUDA GPU with native BF16 support')
    path = snapshot(cache_dir, MEDGEMMA)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, device_map='auto').eval()
    devices = getattr(model, 'hf_device_map', {})
    if any(device in ('cpu', 'disk') for device in devices.values()):
        raise RuntimeError('Insufficient visible GPU memory to load MedGemma 26B in BF16')
    print(f'MedGemma devices: {sorted({str(device) for device in devices.values()})}', flush=True)
    return lambda image: localize_text(model, processor, image)


def load_sam3(cache_dir):
    import torch
    from methods.promptable_click.backends import Sam3Backend

    if not torch.cuda.is_available():
        raise RuntimeError('SAM 3 requires a CUDA GPU')
    return Sam3Backend(checkpoint=str(snapshot(cache_dir, SAM3)))
