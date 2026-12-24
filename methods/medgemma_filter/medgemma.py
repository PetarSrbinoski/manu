"""MedGemma as a judge: P(lesion) for each candidate, read from the probabilities of the answer letters A and B.

Each candidate is asked twice with the two answers swapped, and the scores are averaged, so a preference for one
letter cancels out. No text is parsed. `letter_mass` records how much probability the model gave to A or B at all;
a low value means it did not follow the instruction and the score should not be trusted.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from methods.medgemma_filter.render import ExamViews, prompt

MODEL_ID = 'google/medgemma-1.5-4b-it'
FIELDS = ['candidate_id', 'score', 'score_lesion_first', 'score_lesion_second', 'letter_mass']


class MedGemma:
    def __init__(self, model_id: str = MODEL_ID, revision: str | None = None, device: str = 'cuda'):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16).to(device).eval()
        self.revision = getattr(self.model.config, '_commit_hash', None) or revision
        ids = [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in 'AB']
        if any(len(i) != 1 for i in ids):
            raise RuntimeError(f'answer letters are not single tokens: {ids}')
        self.letters = [i[0] for i in ids]

    def letter_probabilities(self, images, text) -> tuple[float, float]:
        torch = self.torch
        content = [{'type': 'image', 'image': im} for im in images] + [{'type': 'text', 'text': text}]
        inputs = self.processor.apply_chat_template([{'role': 'user', 'content': content}], add_generation_prompt=True,
                                                    tokenize=True, return_dict=True, return_tensors='pt')
        inputs = inputs.to(self.model.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            p = self.model(**inputs).logits[0, -1].float().softmax(-1)
        return float(p[self.letters[0]]), float(p[self.letters[1]])


def judge(model, images, row, mode: str, layout: str) -> dict:
    a1, b1 = model.letter_probabilities(images, prompt(row, mode, layout, True))
    a2, b2 = model.letter_probabilities(images, prompt(row, mode, layout, False))
    first, second = a1 / max(a1 + b1, 1e-12), b2 / max(a2 + b2, 1e-12)
    return {'candidate_id': row['candidate_id'], 'score': (first + second) / 2, 'score_lesion_first': first,
            'score_lesion_second': second, 'letter_mass': (a1 + b1 + a2 + b2) / 2}


def done(path: Path) -> set[str]:
    """Candidates already scored. A half-written last line, left by a killed job, is removed."""
    if not path.exists():
        return set()
    raw = path.read_text()
    if not raw.endswith('\n'):
        raw = raw[:raw.rfind('\n') + 1]
        path.write_text(raw)
    return {r['candidate_id'] for r in csv.DictReader(raw.splitlines())}


def score_exam(model, exam: dict, labels: np.ndarray, rows, liver: float, mode: str, layout: str, path: Path,
               examples: Path | None = None, n_examples: int = 0) -> int:
    finished = done(path)
    todo = [r for r in rows if r['candidate_id'] not in finished]
    if not todo:
        return 0
    boxes = ndimage.find_objects(labels)
    views = ExamViews(exam, liver, mode)
    new = not path.exists() or not path.stat().st_size
    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator='\n')
        if new:
            writer.writeheader()
        for i, row in enumerate(todo):
            images = views.images(boxes[int(row['label']) - 1], tuple(int(v) for v in row['hot'].split('/')), layout)
            if examples is not None and i < n_examples:
                examples.mkdir(parents=True, exist_ok=True)
                stem = row['candidate_id'].replace(':', '_')
                for k, image in enumerate(images):
                    image.save(examples / f'{stem}_{k}.png')
                (examples / f'{stem}.txt').write_text(prompt(row, mode, layout))
            writer.writerow(judge(model, images, row, mode, layout))
            f.flush()
    return len(todo)
