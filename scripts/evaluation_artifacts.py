"""Read, match, and verify completed segmentation evaluation artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.training_runtime import file_hash


def load_evaluation(folder: Path):
    """Load a completed evaluation without silently collapsing case identities.

    Stored source hashes describe the inputs at evaluation time. Consumers that
    read those source images must additionally verify their current contents.
    """
    try:
        manifest = json.loads((folder / 'manifest.json').read_text())
        rows = json.loads((folder / 'metrics.json').read_text())
    except (OSError, ValueError) as error:
        error.add_note(f'While reading evaluation report {folder}')
        raise
    inputs = manifest['cases']
    if (manifest['status'] != 'complete' or not rows
            or len(rows) != len({r['case_id'] for r in rows})
            or len(inputs) != len({r['case_id'] for r in inputs})):
        raise ValueError('Evaluation must be complete with unique case identities')
    metrics = {r['case_id']: r for r in rows}
    sources = {r['case_id']: r for r in inputs}
    if metrics.keys() != sources.keys():
        raise ValueError('Evaluation metrics and manifest case IDs differ')
    for case, row in metrics.items():
        if (row['patient'] != sources[case]['patient']
                or not case.startswith(row['patient'] + '/')):
            raise ValueError('Evaluation patient/case identities differ')
    return metrics, sources


def match_evaluations(reference, candidate):
    """Require the same examinations, reference metrics and reference/PET inputs."""
    a, inputs_a = reference
    b, inputs_b = candidate
    if a.keys() != b.keys():
        raise ValueError('Evaluation case IDs differ')
    for case in a:
        if any(a[case][field] != b[case][field]
               for field in ('patient', 'GT_SUVmax', 'GT_TMTV_ml', 'gt_lesions')):
            raise ValueError('Reference case metrics differ')
        if any(inputs_a[case][field]['sha256'] != inputs_b[case][field]['sha256']
               for field in ('pet', 'reference')):
            raise ValueError('Reference/PET input hashes differ')


def verified_input_path(record: dict[str, str]) -> Path:
    """Resolve one recorded image path after checking its current bytes."""
    path = Path(record['path'])
    if file_hash(path) != record['sha256']:
        raise ValueError('Input changed since evaluation')
    return path
