# Promptable foundation models for lymphoma delineation

**Status: planned. No run has started.** This study backs the paper draft (`PET_CT.tex`, not in Git). The supervisors (I. Mishkovski, Ilinka) asked for experiments with the autoPET models, MedSAM and MedGemma.

## Research question

How well do click-prompted foundation models (SAM 3, MedSAM2) delineate lymphoma lesions in FDG PET/CT when only lightly fine-tuned? How many clicks does it take? How do they compare on delineation with the automatic MANU U-Net? Does a generative model (MedGemma) help remove the need for reference-guided clicks?

## Inputs and splits

- autoPET v2 lymphoma subset: 145 examinations from 144 patients, files `CTres`, `SUV` and `SEG`.
- The same patient-level outer folds as [MANU U-Net](../manu-unet/README.md), seed 20261006. Fold 0 has 92 training, 23 inner-validation and 30 held-out examinations. The runner verifies `splits.json` against the seed rebuild.
- Fine-tuning uses training patients only. Checkpoint selection uses inner-validation patients only. Held-out patients are evaluated once per run.

## Arms

| Arm | Method | Clicks | Comparable on |
|---|---|---|---|
| A. SAM 3 zero-shot / fine-tuned (8000 and 4000 steps) | [promptable_click](../../methods/promptable_click/README.md) | reference-guided | delineation only |
| B. MedSAM2 zero-shot / fine-tuned (4000 steps), including 3D memory tracking | [promptable_click](../../methods/promptable_click/README.md) | reference-guided | delineation only |
| C. MANU U-Net 128³ (completed, five folds) | [manu_unet](../../methods/manu_unet/README.md) | none (automatic) | everything |
| D. autoPET III checkpoint | [autopet3](../../methods/autopet3/README.md) | none (automatic) | indicative only: it was trained on these cases |
| E. MedGemma → SAM (exploratory, scope to be confirmed with supervisors) | not implemented | model-proposed | detection + delineation |

Arm E idea: MedGemma looks at a PET maximum-intensity projection or at axial slices and proposes lesion locations. Those locations become the clicks for the fine-tuned SAM. This would give a fully automatic generative pipeline whose detection can be compared fairly with the U-Net. Its own implementation would go in `methods/medgemma_sam/`.

## Metrics

Scoring uses [segmentation_metrics.py](../../scripts/segmentation_metrics.py), with 18-connectivity and the shared native-grid conventions in the [analysis guide](../../docs/analysis.md):
- 3D Dice per examination.
- Per-lesion Dice by volume bin (<1, 1–10, ≥10 mL).
- TMTV and SUVmax errors.
- Human clicks per examination.

Recall and FP volume for arms A and B are reported only with the click caveat. For the paper: examination-level bootstrap 95% CIs and paired Wilcoxon tests between arms on the same held-out examinations.

## Preprocessing: a per-model menu selected on validation

The "with preprocessing" definition is **liver-referenced SUV** (as for [LesionTracer](../../methods/lesiontracer/README.md)): per exam, SUV ÷ median SUV in the eroded liver; CT and the reference unchanged; **scoring always on the original SUV**. Because each model consumes the PET differently, we do not force one preprocessing across models — we pick the best per model from a small, pre-declared menu, **on inner-validation only**, then lock it.

Candidate PET preprocessings (`--pet-window`, `methods/promptable_click/core.py:window_for`):

| mode | input | window (R / B) | rationale |
|---|---|---|---|
| `suv` | original SUV | fixed 5 / 20 | the notebook baseline ("without preprocessing") |
| `liver` | liver-normalized dataset | fixed 2.5 / 10 | per-exam physiological reference (Deauville); raw windows ÷ ~2 (median liver), so a median-liver exam ≈ the raw image |
| `p99` | original SUV | per-exam 0.25·p99 / p99 (p99 of SUV inside the body, air excluded) | adaptive contrast to each exam's dynamic range |

Planned, not yet implemented (code + tests before use): `clahe` (contrast enhancement), `gradient` (PET-gradient channel). For MedGemma the menu also covers the **text** channel (raw SUV vs "× liver" ratio) and the views; its image channel reuses these windows.

**Selection protocol (no leakage, no fishing):**
1. For each model, screen every candidate **zero-shot on fold-0 inner validation** (23 exams) — `methods/promptable_click/slurm/fm_select.sbatch` (`--eval-role validation --skip-finetune --zero-shot`). Held-out patients are never touched.
2. Rank by the **pre-declared dev metric**: mean per-lesion Dice (≥ 0.1 mL) at `one_click_propagate`, tie-broken by mean exam Dice.
3. **Lock the winner per model here** (fill the table below) before any held-out or fine-tuning run.
4. The held-out comparison then reports the selected preprocessing vs the `suv` baseline, labelled "preprocessing selected on validation".

Keep the menu to ≤ 3–4 candidates per model; with 23 validation exams, more would make the selection unreliable. On single-centre autoPET the expected effect is modest (little scanner variation to harmonize); a larger effect is expected on a second site (local validation cohort).

**Selected preprocessing (locked after screening — fill in):**

| Model | Winner | Dev metric | Screened on |
|---|---|---|---|
| MedSAM2 | _pending_ | — | — |
| SAM 3 | _pending_ | — | — |
| MedGemma | _pending_ | — | — |

## Run plan

1. Quick tests (`--quick`) of A and B on fold 0. These only check the pipeline end to end.
2. **Preprocessing selection** (`fm_select.sbatch`): screen `suv`/`p99`/`liver` zero-shot on fold-0 **inner validation** per model; lock the winner in the table above.
3. Fold 0 held-out: A with `--zero-shot` at 8000 steps, and A at 4000 steps; B with `--zero-shot` at 4000 steps, each at the selected preprocessing and at `suv`. Add the U-Net fold-0 predictions with `--unet-pred`. The paired raw-vs-selected arms run in one slot via `fm_lane.sbatch`.
4. If the cluster time allows: the best A/B configurations on folds 1–4, so that all 145 examinations are held out once.

Outputs go to `runs/promptable_click/promptable-fm-lymphoma/<run-id>/`. Approved summaries go to `docs/research-results/`.
