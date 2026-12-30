# sam3-f0 — results

## Exploratory, zero-shot, fold-0 inner validation (written 2026-12-30)

**Job 4807:** COMPLETED 2026-12-28 05:36, 3 h 15 min. **Cohort:** 23 inner-validation examinations, 544 reference lesions, 388 of them ≥ 0.1 mL. No held-out patient was used. **Model:** SAM 3, no fine-tuning. Clicks come from the reference masks, so these numbers describe delineation, not detection.

### Pre-declared ranking: one click per lesion
Mean per-lesion Dice, lesions ≥ 0.1 mL; tie-break is mean exam Dice.

| Candidate | Per-lesion Dice ≥ 0.1 mL | Mean exam Dice | 0.1–1 / 1–10 / ≥ 10 mL |
|---|---|---|---|
| `p99` | **0.3088** | 0.242 | 0.155 / 0.448 / 0.487 |
| `suv` | 0.3047 | **0.275** | 0.140 / 0.446 / 0.515 |
| `liver` | 0.3043 | 0.269 | 0.139 / 0.447 / 0.514 |

Paired differences, 95 % examination bootstrap: p99 − suv +0.004 [−0.030, +0.017]; liver − suv −0.000 [−0.015, +0.007]; p99 − liver +0.005 [−0.022, +0.014].

**Decision: no winner locked.** `p99` is nominally first by 0.004, but has the lowest exam Dice. The rule written before the results says to screen fold 1 inner validation when the top two are close. That run has not been submitted and needs approval.

### Both click modes

| Mode | Clicks per exam | Metric | suv | p99 | liver |
|---|---|---|---|---|---|
| One click, propagated | 23.7 | Exam Dice | 0.275 | 0.242 | 0.269 |
| | | TMTV absolute error, mean (mL) | 1652 | 2064 | 1650 |
| Click on every slice | 142.9 | Exam Dice | 0.564 | 0.569 | 0.570 |
| | | Per-lesion Dice ≥ 0.1 mL | 0.488 | 0.502 | 0.485 |
| | | TMTV absolute error, mean (mL) | 499 | 509 | 434 |

- One click leads to very large volume errors: the mask spills out of the lesion as it is carried across slices.
- Recall near 100 % follows from clicking every lesion. It is not a detection result.
- Same 23 examinations as [medsam2-f0](../medsam2-f0/results.md). SAM 3 has higher per-lesion Dice for both click modes, but larger volume errors. This screen was not designed to choose between the models.

Reports: cluster run dir in [spec.md](spec.md); tables copied to `runs/promptable_click/promptable-fm-lymphoma/sam3-f0/` on the laptop. The ≥ 0.1 mL values were computed from each `lesions.csv`; the rest comes from `comparison.csv`.
