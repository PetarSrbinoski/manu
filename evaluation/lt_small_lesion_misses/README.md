# Which small lesions does LesionTracer miss? (folds 0+1, exploratory)

Approved 2026-12-23 (answers/71). CPU only, read-only on data, predictions and reports; writes only into this folder.

## Question
LesionTracer (liver-normalized, run `lt-e500es-livernorm-v1`) finds about 1 in 3 reference lesions < 1 mL. Are the misses real, isolated small lesions, or mostly 1–8-voxel components, fragments next to a larger lesion, and low-contrast spots? The answer decides whether a small-lesion method (lower threshold, two-stage "zoom-in") is worth building.

## Inputs
- `runs/lesiontracer/lt-e500es-livernorm-v1/evaluation_f{0,1}_{best,final}/reference_lesions.csv`: per reference lesion `found_C1` (any overlap), lesion ids from `scripts/segmentation_metrics.py` (cc3d, 18-connectivity).
- `evaluation/lesion_reanalysis/reference_components.csv`: per reference component size bin, category, SUVmax, contrast and gap to a larger lesion (scipy, 18-connectivity, earlier analysis, answers/45).
- `data/autopet-v2-lymphoma/*/SEG.nii.gz`: used only to map cc3d ids to scipy ids by shared voxels. Both label the same binary mask with the same connectivity, so the components are identical sets and only the numbering differs. The script checks every component's voxel count.

## Pre-declared outputs (fixed before the results were seen)
1. Recall (C1) by the earlier size bins and by the earlier categories, best checkpoint primary, final secondary, folds 0+1 pooled.
2. **Recall for reference components ≥ 0.1 mL** (size bins 0.1–1 mL and larger) as the secondary detection figure, alongside all-component recall. This cutoff is fixed here and not tuned afterwards. Components < 0.1 mL (1–8 voxels at about 0.0124 mL/voxel) are still reported, not dropped.
3. For missed versus found components 0.1–1 mL: median SUVmax, local contrast, single-slice share, and gap to a larger lesion.
4. Count of missed components by category, so the "truly missed real small lesions" are a number, not an impression.

No result here changes a checkpoint rule, a threshold or a model. Label everything exploratory, 59 exams, LesionTracer norm folds 0+1.
