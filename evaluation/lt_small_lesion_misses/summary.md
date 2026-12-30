# Results: LesionTracer norm, folds 0+1 (59 exams), exploratory

1336 reference components joined one-to-one (cc3d ids ↔ scipy ids, voxel counts checked).

## 1. Recall (C1) by size bin

| size bin | n | best | final |
|---|---|---|---|
| a 1 voxel | 145 | 4.8 % (7/145) | 6.9 % (10/145) |
| b 2-8 voxels (<0.1 mL) | 213 | 8.5 % (18/213) | 11.7 % (25/213) |
| c 0.1-1 mL | 413 | 53.3 % (220/413) | 54.7 % (226/413) |
| d 1-10 mL | 407 | 87.2 % (355/407) | 85.7 % (349/407) |
| e >= 10 mL | 158 | 98.7 % (156/158) | 96.8 % (153/158) |

## 1b. Recall (C1) by category

| category | n | best | final |
|---|---|---|---|
| >= 1 mL | 523 | 90.2 % (472/523) | 88.5 % (463/523) |
| plausible: isolated focal small | 541 | 36.2 % (196/541) | 37.3 % (202/541) |
| suspected: fragment next to larger lesion | 156 | 26.9 % (42/156) | 32.1 % (50/156) |
| suspected: low local contrast | 25 | 0.0 % (0/25) | 4.0 % (1/25) |
| verified: 26-connected to another | 91 | 50.5 % (46/91) | 51.6 % (47/91) |

## 2. Pre-declared secondary figure: components ≥ 0.1 mL

- All components: best 56.6 % (756/1336), final 57.1 % (763/1336)
- ≥ 0.1 mL: best 74.7 % (731/978), final 74.4 % (728/978)

## 3. Components 0.1–1 mL: missed vs found (best checkpoint)

| | n | median SUVmax | median contrast | single-slice | median gap to larger (mm) |
|---|---|---|---|---|---|
| found | 220 | 7.0 | 8.2 | 13 % | 12.0 |
| missed | 193 | 4.7 | 5.3 | 21 % | 11.8 |

## 4. Missed components (best checkpoint) by category and size

| category | < 0.1 mL | 0.1–1 mL | ≥ 1 mL | total |
|---|---|---|---|---|
| >= 1 mL | 0 | 0 | 51 | 51 |
| plausible: isolated focal small | 193 | 152 | 0 | 345 |
| suspected: fragment next to larger lesion | 81 | 33 | 0 | 114 |
| suspected: low local contrast | 25 | 0 | 0 | 25 |
| verified: 26-connected to another | 34 | 8 | 3 | 45 |
| **all missed** | 333 | 193 | 54 | 580 |
