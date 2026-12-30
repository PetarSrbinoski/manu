# medsam2-f0 — results

## Exploratory, zero-shot, fold-0 inner validation (written 2026-12-30)

**Job 4806:** COMPLETED 2026-12-28 04:00, 1 h 51 min. **Cohort:** 23 inner-validation examinations, 544 reference lesions, 388 of them ≥ 0.1 mL. No held-out patient was used. **Model:** MedSAM2, no fine-tuning. Clicks come from the reference masks, so these numbers describe delineation, not detection.

### Pre-declared ranking: one click per lesion
Mean per-lesion Dice, lesions ≥ 0.1 mL; tie-break is mean exam Dice.

| Candidate | Per-lesion Dice ≥ 0.1 mL | Mean exam Dice | 0.1–1 / 1–10 / ≥ 10 mL |
|---|---|---|---|
| `liver` | **0.2706** | 0.295 | 0.109 / 0.403 / 0.493 |
| `p99` | 0.2693 | **0.308** | 0.112 / 0.402 / 0.477 |
| `suv` | 0.2670 | 0.290 | 0.109 / 0.395 / 0.487 |

Paired differences, 95 % examination bootstrap: liver − suv +0.004 [−0.000, +0.008]; p99 − suv +0.002 [−0.018, +0.011]; p99 − liver −0.001 [−0.022, +0.007].

**Decision: no winner locked.** `liver` is nominally first, but the top two differ by 0.001. The rule written before the results says to screen fold 1 inner validation when the top two are close. That run has not been submitted and needs approval.

### Other click modes

| Mode | Clicks per exam | Metric | suv | p99 | liver |
|---|---|---|---|---|---|
| One click, propagated | 23.7 | Exam Dice | 0.290 | 0.308 | 0.295 |
| | | TMTV absolute error, mean (mL) | 894 | 909 | 821 |
| Click on every slice | 142.9 | Exam Dice | 0.551 | 0.573 | 0.550 |
| | | Per-lesion Dice ≥ 0.1 mL | 0.446 | 0.434 | 0.452 |
| | | TMTV absolute error, mean (mL) | 278 | 276 | 281 |
| Memory propagation | 23.7 | Exam Dice | 0.253 | 0.253 | 0.271 |
| | | Per-lesion Dice ≥ 0.1 mL | 0.223 | 0.223 | 0.244 |
| | | TMTV absolute error, mean (mL) | 9167 | 9167 | 7894 |

- Volume errors are very large, most of all with memory propagation. The mean unmatched false-positive volume there is under 0.3 mL, so the excess volume is connected to clicked lesions: the masks spill out of the lesion.
- `suv` and `p99` are identical for memory propagation because that mode ignores the PET window.
- Recall near 100 % follows from clicking every lesion. It is not a detection result.

Reports: cluster run dir in [spec.md](spec.md); tables copied to `runs/promptable_click/promptable-fm-lymphoma/medsam2-f0/` on the laptop. The ≥ 0.1 mL values were computed from each `lesions.csv`; the rest comes from `comparison.csv`.
