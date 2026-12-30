# Run log

One folder per cluster run. Each run is remembered three ways:

1. **Code** — a git tag `run/<run-id>` points at the exact commit the run was submitted from. View it with `git show run/<run-id>:<path>` or `git checkout run/<run-id>`. (The tag is the source of truth; `~/manu` on the cluster is a copied tree, verified by checksum, not a git checkout.)
2. **`spec.md`** — what the run is about: question, model, data, settings, where its outputs live, status. Written when the run is submitted.
3. **`results.md`** — the results, written only when the run has finished and been scored. Absent means "no results yet".

## Convention when we submit a run
1. Commit the code, then `git tag -a run/<run-id> <commit> -m "<one line>"`.
2. Add `run_log/<run-id>/spec.md` from the template below.
3. When results arrive: add `run_log/<run-id>/results.md`. Keep exploratory (fold-0) and final (5-fold) results clearly labelled; approved cross-run summaries still go to `docs/research-results/`.

Naming: `<run-id>` matches the run directory under `~/runs/...` (e.g. `lt-e500es-raw-v1`), shortened where a job id is clearer (`lt-raw-4704`).

## Index
| Run | Code tag | What | Status | Results |
|---|---|---|---|---|
| [lt-raw-4704](lt-raw-4704/spec.md) | `run/lt-raw-4704` | LesionTracer, folds 0–4, **raw SUV** (no preprocessing) | running (fold 1 in progress) | [fold 0, exploratory](lt-raw-4704/results.md) |
| [lt-norm-4705](lt-norm-4705/spec.md) | `run/lt-norm-4705` | LesionTracer, folds 0–4, **liver-normalized SUV** (preprocessing) | running (fold 3 in progress) | [folds 0–2, exploratory](lt-norm-4705/results.md) |
| [medsam2-f0](medsam2-f0/spec.md) | not yet (code: `c347fac`) | MedSAM2 zero-shot PET-preprocessing screen (`suv`/`p99`/`liver`), fold 0 inner validation, job 4806 | done, no winner locked | [exploratory](medsam2-f0/results.md) |
| [sam3-f0](sam3-f0/spec.md) | not yet (code: `c347fac`) | SAM 3 zero-shot PET-preprocessing screen (`suv`/`p99`/`liver`), fold 0 inner validation, job 4807 | done, no winner locked | [exploratory](sam3-f0/results.md) |

## spec.md template
```markdown
# <run-id> — <one-line title>

- **Job:** <name> (id <n>), submitted <date>
- **Code:** git tag `run/<run-id>` (commit <short>)
- **Status:** <queued | running fold k | done>

## Question
<what this run is meant to answer, and what it is compared against>

## Method
<model/architecture in one paragraph; trainer/command>

## Data & splits
<dataset, splits.json identity, folds, role counts>

## Settings
<the settings that define this run: epochs, early stopping, preprocessing arm, checkpoints>

## Outputs (cluster)
<run dir, logs, completion markers>

## Pre-declared evaluation
<the metrics and decision rule fixed before results — so results.md can't move the goalposts>
```
