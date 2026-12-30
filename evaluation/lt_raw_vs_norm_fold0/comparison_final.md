30 exams, 29 patients, 702 reference lesions; same reference and PET files

| Metric | raw | norm | norm - raw |
|---|---|---|---|
| Dice mean | 0.710 | 0.682 | -0.028 |
| Dice median | 0.819 | 0.769 | -0.050 |
| Recall C1 %, all | 54.8 | 50.1 | -4.7 |
| Recall C1 %, >= 0.1 mL (rule) | 75.8 | 69.2 | -6.7 |
| Recall C1 %, < 1 mL | 30.8 | 26.6 | -4.2 |
| Recall C1 %, 1-10 mL | 88.9 | 83.4 | -5.5 |
| Recall C1 %, >= 10 mL | 98.7 | 93.6 | -5.1 |
| Precision C1 % | 73.2 | 81.4 | +8.2 |
| False-positive lesions | 148 | 83 | -65 |
| FP volume mean mL | 4.4 | 2.2 | -2.2 |
| FN volume mean mL | 4.2 | 8.9 | +4.7 |
| TMTV abs error mean mL | 42.9 | 43.9 | +1.1 |
| TMTV signed error mean mL | -14.6 | -25.0 | -10.5 |

Paired Dice difference: mean -0.028, median -0.003, 95 % patient bootstrap [-0.074, +0.006]
Norm better by > 0.01 on 7 exams, raw better on 14, within 0.01 on 9
Lesions: both found 330, only raw 55, only norm 22, neither 295

Largest per-exam changes (norm - raw):
  PETCT_ae96f738c0: raw 0.520, norm 0.000, -0.520
  PETCT_f1501b1f45: raw 0.951, norm 0.716, -0.235
  PETCT_6c469107a0: raw 0.622, norm 0.761, +0.139
  PETCT_dd8f9f217c: raw 0.746, norm 0.646, -0.100
  PETCT_d31c9ebd93: raw 0.783, norm 0.867, +0.084
  PETCT_0f4ee9e078: raw 0.478, norm 0.403, -0.075

Pre-declared rule on fold 0 only (exploratory): not met
