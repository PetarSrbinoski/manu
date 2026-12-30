30 exams, 29 patients, 702 reference lesions; same reference and PET files

| Metric | raw | norm | norm - raw |
|---|---|---|---|
| Dice mean | 0.689 | 0.660 | -0.029 |
| Dice median | 0.780 | 0.724 | -0.056 |
| Recall C1 %, all | 50.0 | 50.9 | +0.9 |
| Recall C1 %, >= 0.1 mL (rule) | 69.4 | 71.2 | +1.8 |
| Recall C1 %, < 1 mL | 24.9 | 24.5 | -0.5 |
| Recall C1 %, 1-10 mL | 84.4 | 88.9 | +4.5 |
| Recall C1 %, >= 10 mL | 98.7 | 97.4 | -1.3 |
| Precision C1 % | 77.9 | 80.8 | +2.9 |
| False-positive lesions | 104 | 91 | -13 |
| FP volume mean mL | 2.6 | 3.0 | +0.5 |
| FN volume mean mL | 4.7 | 5.9 | +1.2 |
| TMTV abs error mean mL | 38.3 | 56.6 | +18.3 |
| TMTV signed error mean mL | -17.6 | -39.7 | -22.1 |

Paired Dice difference: mean -0.029, median -0.011, 95 % patient bootstrap [-0.081, +0.018]
Norm better by > 0.01 on 11 exams, raw better on 16, within 0.01 on 3
Lesions: both found 317, only raw 34, only norm 40, neither 311

Largest per-exam changes (norm - raw):
  PETCT_bb45bfcffd: raw 0.767, norm 0.281, -0.486
  PETCT_d31c9ebd93: raw 0.917, norm 0.657, -0.261
  PETCT_15f4b7254f: raw 0.146, norm 0.402, +0.255
  PETCT_d40a16781a: raw 0.777, norm 0.547, -0.230
  PETCT_870181d7fd: raw 0.311, norm 0.510, +0.199
  PETCT_6c469107a0: raw 0.757, norm 0.570, -0.187

Pre-declared rule on fold 0 only (exploratory): not met
