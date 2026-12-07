# RQ-U2: reference-lesion cohort analysis

Completed 2026-12-07 under [RQ-U2-v1](../../experiments/reference-lesion-analysis/README.md). This is an exploratory, reference-only study of 145 lymphoma PET/CT examinations from 144 patients. One patient has two examinations. There is no model, checkpoint selection, fold-specific evaluation or prediction in this analysis. The whole reference cohort was examined descriptively; it must not be represented as untouched held-out evidence for subsequent method development.

Existing autoPET and U-Net experiments remain preliminary research and starter implementations. RQ-U2 does not select the final segmentation methodology or establish a causal explanation for trained-model failures. The [incremental record](../research-record.md) preserves the sequence of approvals, validation issues, findings and remaining questions.

## Main findings

- The observed 3,304 components and 1,957 sub-mL components exactly match both historical counts, without filtering or forced agreement.
- Sub-mL components account for 59.231% of count (95% CI 53.912–63.451%) but 1.208% of pooled TMTV (0.865–1.619%). Examination-specific shares differ from pooled weighting.
- All 3,304 components survive with one-to-one correspondence through the verified current production transform; no disappearance, splitting, merging or complex correspondence is observed.
- Physical volumes change despite preserved topology: 326 components cross a primary size category. Three target components require explicit floating-point boundary caveats.
- Removing every sub-mL component from otherwise perfect reference-shaped predictions gives pooled mathematical Dice 0.993926 and component recall 40.769%. This is metric-weighting arithmetic, not measured model performance or an achievable bound.

## Methods

Retain every nonempty reference component using strict binary validation and the shared evaluator's 18-connectivity. Canonical IDs follow the first C-order native voxel within each examination. Calculate physical volume from the absolute spatial-affine determinant divided by 1,000, and SUVmax from quantitative native PET without normalization or clipping. Components are computational annotation objects, not necessarily clinically verified individual lesions.

Reuse the actual production deterministic preprocessing: float32/channel-first loading; CT clipping to −154…325 HU and scaling to [0,1]; RAS orientation; MONAI 1.5.1 `Spacingd` at 2×2×2 mm with bilinear CT/PET and nearest-neighbour reference interpolation. Carry native IDs through the actual spatial transforms and independently label target foreground with 18-connectivity. Require exact tagged/binary foreground agreement, complete target attribution and component/examination TMTV consistency. Random augmentation, patch extraction and network downsampling are outside scope. The verified current transform does not establish the historical 128³ environment.

## Numerical results


Definitions: a “lesion” here is a computational 18-connected component, not necessarily a clinically verified individual lesion. Every nonempty component is retained. Native physical volume uses `abs(det(affine[:3,:3])) / 1000` mL per voxel. SUVmax is the maximum quantitative native PET value inside each component, without normalization or clipping. All below/at-threshold comparisons use the recorded physical-volume values.

### Cohort burden and geometry

| Measure | Value |
| --- | --- |
| Examinations / patients | 145 / 144 |
| Native components / components <1 mL | 3,304 / 1,957 |
| Native pooled TMTV / sub-mL TMTV (mL) | 43,123.177 / 520.719 |
| Target pooled TMTV (mL) | 43,057.936 |
| Examinations with no sub-mL components | 28 |
| Examinations containing only sub-mL components | 3 |

| Examination measure | Median [Q1, Q3] | Range | Mean |
| --- | --- | --- | --- |
| TMTV_ml | 162.579 [46.505, 339.739] | 0.100–2,481.200 | 297.401 |
| hypothetical_Dice | 0.998 [0.991, 1.000] | 0.000–1.000 | 0.970 |
| hypothetical_component_recall | 0.545 [0.396, 0.750] | 0.000–1.000 | 0.588 |
| lesions | 9.000 [3.000, 21.000] | 1.000–325.000 | 22.786 |
| small_TMTV_share | 0.005 [0.000, 0.018] | 0.000–1.000 | 0.038 |

Native geometry distributions (145 examinations; original axes):

| Measure | Median [Q1, Q3] | Range |
| --- | --- | --- |
| native_spacing_axis_0_mm | 2.036420 [2.036420, 2.036420] | 2.036420–2.036420 |
| native_spacing_axis_1_mm | 2.036420 [2.036420, 2.036420] | 2.036420–2.036420 |
| native_spacing_axis_2_mm | 3.000000 [3.000000, 3.000000] | 3.000000–3.000000 |
| native_voxel_ml | 0.012441 [0.012441, 0.012441] | 0.012441–0.012441 |

The target spacing is 2×2×2 mm, with RAS orientation and no foreground crop. This must be interpreted against native spacing, not assumed to be downsampling. CT clipping/scaling, float32 loading and interpolation match the actual production transform. The current MONAI 1.5.1 implementation is verified; it does not establish the historical 128³ environment.

### Continuous native component distributions

These pooled summaries retain all 3,304 components, including single-voxel components. Their percentiles describe the fixed references; confidence intervals for major proportions and paired means are reported separately.

| Measure | Median [Q1, Q3] | Mean | P5–P95 | Range |
| --- | --- | --- | --- | --- |
| Native volume (mL) | 0.622051 [0.087087, 2.450881] | 13.051809 | 0.012441–36.760105 | 0.012441–2,144.471154 |
| Native voxel count | 50.000000 [7.000000, 197.000000] | 1,049.094734 | 1.000000–2,954.750000 | 1.000000–172,371.000000 |

### Native volume categories

Shares and brackets below are estimates and 95% patient-cluster intervals; every empty category is retained.

| Category | Components | Count share [95% CI] | Native TMTV (mL) | TMTV share [95% CI] |
| --- | --- | --- | --- | --- |
| <0.05 | 687 | 20.793% [18.151, 23.897]% | 15.514 | 0.036% [0.026, 0.047]% |
| 0.05–<0.1 | 182 | 5.508% [4.056, 6.617]% | 14.432 | 0.033% [0.021, 0.049]% |
| 0.1–<0.25 | 323 | 9.776% [7.153, 11.947]% | 55.661 | 0.129% [0.077, 0.194]% |
| 0.25–<0.5 | 363 | 10.987% [9.071, 12.696]% | 137.759 | 0.319% [0.218, 0.444]% |
| 0.5–<1 | 402 | 12.167% [10.685, 13.443]% | 297.353 | 0.690% [0.509, 0.897]% |
| 1–<10 | 980 | 29.661% [26.580, 33.585]% | 3,060.454 | 7.097% [5.661, 8.834]% |
| ≥10 | 367 | 11.108% [9.569, 13.237]% | 39,542.005 | 91.695% [89.664, 93.415]% |

### Native voxel-count categories

| Category | Components | Count share [95% CI] | Native TMTV (mL) | TMTV share [95% CI] |
| --- | --- | --- | --- | --- |
| 1 | 359 | 10.866% [9.144, 12.987]% | 4.466 | 0.010% [0.008, 0.013]% |
| 2 | 170 | 5.145% [4.078, 6.275]% | 4.230 | 0.010% [0.007, 0.013]% |
| 3–4 | 158 | 4.782% [3.683, 5.763]% | 6.818 | 0.016% [0.010, 0.022]% |
| 5–9 | 213 | 6.447% [4.881, 7.622]% | 17.903 | 0.042% [0.026, 0.059]% |
| 10–19 | 269 | 8.142% [5.832, 10.086]% | 46.467 | 0.108% [0.064, 0.162]% |
| 20–49 | 480 | 14.528% [12.052, 16.721]% | 195.896 | 0.454% [0.317, 0.619]% |
| ≥50 | 1655 | 50.091% [46.026, 55.287]% | 42,847.397 | 99.360% [99.121, 99.559]% |

### Quantitative SUVmax distributions

| Native volume category / level | Components or examinations | Median [Q1, Q3] | P5–P95 | Range |
| --- | --- | --- | --- | --- |
| All native components | 3304 | 6.402 [3.572, 11.035] | 2.106–22.803 | 1.009–100.976 |
| lt0.05 | 687 | 3.055 [2.122, 3.232] | 2.014–4.192 | 1.009–6.812 |
| 0.05_to_lt0.1 | 182 | 3.569 [2.787, 4.078] | 2.276–6.457 | 1.115–8.903 |
| 0.1_to_lt0.25 | 323 | 4.419 [3.687, 5.229] | 2.397–7.689 | 2.129–16.851 |
| 0.25_to_lt0.5 | 363 | 5.774 [4.681, 7.248] | 3.324–11.110 | 1.909–16.510 |
| 0.5_to_lt1 | 402 | 7.523 [5.792, 9.994] | 3.938–18.392 | 3.271–31.100 |
| 1_to_lt10 | 980 | 10.088 [7.609, 14.254] | 5.187–24.136 | 3.148–100.976 |
| ge10 | 367 | 16.549 [12.531, 22.813] | 8.406–37.676 | 5.228–56.326 |
| maximum_reference_SUV | 145 | 20.219 [13.809, 27.511] | 8.511–42.393 | 2.667–100.976 |

SUVmax by voxel-count category is also retained in `SUVmax_distributions.csv`. The size/SUVmax and voxel-count/SUVmax scatter plots show reference-only associations without significance tests or claims about lesion conspicuity, clinical importance or model misses. Physical volume equals voxel count times the examination-specific native voxel volume; their association is partly definitional.

### Survival, splitting, merging and correspondence events

| Status | Native components | Share [95% CI] | Bipartite groups/events |
| --- | --- | --- | --- |
| survival | 3304 | 100.000% [100.000, 100.000]% | 3304 |
| disappearance | 0 | 0.000% [0.000, 0.000]% | 0 |
| splitting | 0 | 0.000% [0.000, 0.000]% | 0 |
| merging | 0 | 0.000% [0.000, 0.000]% | 0 |
| complex | 0 | 0.000% [0.000, 0.000]% | 0 |

Status is assigned to the whole connected native-ID / target-component graph group. A group containing both splitting and merging is complex. A surviving component may change physical volume or size category. Each target foreground voxel is assigned to one native ID; target labels are independently recomputed using the shared 18-connectivity. Merging/splitting counts should not be interpreted as observed model false positives/negatives.

### Physical volume changes and 1 mL crossings

| Component measure | Mean [95% CI] | Median [Q1, Q3] | P5–P95 | Range |
| --- | --- | --- | --- | --- |
| signed_change_ml | -0.020 [-0.057, 0.017] | -0.005231 [-0.054094, 0.017795] | -0.484305–0.395924 | -21.850158–17.258703 |
| absolute_change_ml | 0.258 [0.214, 0.321] | 0.036611 [0.009199, 0.133412] | 0.003559–0.944111 | 0.000031–21.850158 |
| relative_change | -0.001 [-0.008, 0.006] | -0.019994 [-0.069738, 0.070129] | -0.356966–0.286068 | -0.356966–1.893653 |

Relative changes in the table are dimensionless; multiply by 100 for percent. Absolute change is `abs(target − native)` per native ID; it does not cancel positive and negative changes. Mean signed change and relative pooled TMTV change can therefore look small while individual changes are appreciable. Disappearance contributes relative change −1. The target volume here is **attributed to a native component**, not the full volume of a merged target connected component.

Pooled TMTV relative change: **-0.151% [-0.419, 0.125]%**. Mean examination-relative TMTV change: **-0.492% [-0.956, 0.000]%**. All-category crossing share: **9.867% [8.561, 10.910]%**.

| 1 mL transition | Count / native-stratum denominator | Conditional share [95% CI] |
| --- | --- | --- |
| native_lt1_to_target_ge1 | 23 / 1957 | 1.175% [0.760, 1.633]% |
| native_ge1_to_surviving_target_lt1 | 20 / 1347 | 1.485% [0.929, 2.036]% |
| native_lt1_to_absent | 0 / 1957 | 0.000% [0.000, 0.000]% |
| native_ge1_to_absent | 0 / 1347 | 0.000% [0.000, 0.000]% |

The full seven-by-eight transition table includes disappearance as a separate target state. Stratum-specific paired distributions and means/intervals are in `physical_volume_changes.csv`; the original paired estimates are also in `category_estimates.csv`.

**Numerical boundary QC; primary categories unchanged.** There are 0 native and 3 attributed target components within 1e-12 mL of a prespecified boundary. The inherited determinant calculation can represent 125 nominal 2 mm voxels as 0.9999999999999998 mL, and 1,250 voxels just below 10 mL. The original strict floating-point comparisons are preserved, with no retrospective rounding. 3 target category labels differ from a nominal exact-2-mm-grid tally. The primary <1-to-≥1 count is 23; the nominal-target-grid QC tally is 25. The primary ≥1-to-surviving-<1 count is 20; the nominal-target-grid QC tally is 19. These QC tallies are not replacements for primary estimates or an alternative bootstrap analysis. Flagged records and exact stored values are in `boundary_precision_flags.csv` and `boundary_precision_QC.json`. Boundary-only label changes should not be interpreted as meaningful physical-volume effects.

### Examination-level versus pooled small-lesion shares and metric illustrations

| Quantity | Estimate [95% CI] |
| --- | --- |
| Pooled small-lesion TMTV share | 1.208% [0.865, 1.619]% |
| Mean examination small-lesion TMTV share | 3.779% [1.724, 6.378]% |
| Pooled mathematical Dice | 0.994 [0.992, 0.996] |
| Mean examination mathematical Dice | 0.970 [0.944, 0.991] |
| Pooled mathematical component recall | 40.769% [36.549, 46.088]% |
| Mean examination mathematical component recall | 58.791% [54.574, 63.125]% |

For total reference volume V and removed sub-mL volume S, `Dice = 2(V − S)/(2V − S)`. Pooled calculations aggregate physical volume (or component counts for recall), whereas examination means weight each examination equally. Neither estimates model performance. Examination-specific calculations, including zero small-lesion shares, are preserved.

## Statistical uncertainty


All interval estimates use **10,000 patient-cluster bootstrap resamples**, seed **20261207**, percentile 2.5 and 97.5 endpoints. Each sampled patient brings every examination and every component; the repeated patient's two visits are never sampled independently. Ratios are recomputed within every resample. Pooled lesion estimates weight components; examination means weight examinations. Sampling a repeated patient repeats both visits, so the effective unit remains patient even for examination summaries.

Counts and denominators accompany proportions. Empty categories are retained; zero denominators produce null estimates, with the number of valid bootstrap samples recorded. Medians, IQRs, P1/P5/P95/P99 and ranges are descriptive; the reported paired confidence intervals are for means and pooled changes, rather than unlabelled intervals attached to medians. No significance tests or p-value thresholds were used. A degenerate interval for an unobserved event is not proof that the event cannot occur in other data or preprocessing settings.

These intervals quantify between-patient sampling uncertainty under this fixed cohort/annotation/processing setup. They do not capture annotation uncertainty, clinical diagnostic uncertainty, model-training variation, missing historical provenance, or the uncertainty of transferring results to other cohorts. The lesion-positive selection and the development/held-out reference exposure further limit interpretation.

## Reproducibility and validation

The existing analysis environment used NumPy 2.4.6, nibabel 5.4.2, connected-components-3d 4.1.0, Matplotlib 3.11.2 and SciPy 1.17.1. The separate production environment used MONAI 1.5.1, PyTorch 2.12.1+cu130, NumPy 2.4.6 and nibabel 5.3.2. No package directories were mixed and no dependencies were installed. Execution was CPU-only under Linux/WSL. Native/target NPZ intermediates are lossless and hashed.

All 435 input files passed correspondence, geometry, finite-value, binary-reference and PET checks. PET headers declare millimetres; CT/reference units are unknown in all 145 examinations, accepted only with affines aligned to PET under the existing 1e-4 tolerance. A separate 435-header check found exact PET-affine agreement across the two nibabel versions; the largest within-examination modality-affine difference was 0.00006103515625. All 145 examinations passed production alignment, exact foreground attribution and TMTV checks. All 33 smoke-test artifact files remain unchanged, and all 153 matched smoke components reproduce exactly in the full results.

All 17 original focused tests passed before full processing. The final focused suite passed 23 tests: 15 native/scope/statistical, four actual production MONAI mapping, and four reporting/boundary-QC checks. The optional pytest dependency was unavailable, so the repository-wide pytest suite was not run. A migration fixture failure reproduced in the original checkout: CRLF trainer source bytes differ from an approved LF-byte identity pin. A diagnostic LF hash matches the pin, but no normalization, pin edit or bypass was applied. This concerns trainer-resume authorization; all three full reference stages used fail-on-call migration guards and recorded zero calls. It does not affect the independently tested reference calculations or production spatial mapping.

Private local run identifiers are `2026-12-07-smoke-v1` and `2026-12-07-full-v1`, under the ignored `runs/analysis/reference-lesion-analysis/` convention. The full output has 347 files / 96,079,547 bytes, including 12 vector PDFs, detailed tables, stage manifests and `run-complete.json`. These artifacts contain private records or paths and are deliberately excluded from Git; this document contains the aggregate findings needed for repository review. The full private report inventories every table/figure filename and location. No raw patient records, individual input hashes, scan-derived outputs or private manifests are included here.

Measured scientific-stage time was 9,430.224 s (157.17 min); report generation added 12.096 s. Peak process RSS was 12,929.742 MiB (12.627 GiB), higher than the smoke-test peak. The guarded runners totalled 9,467.667 s including imports; native-start to report generation took approximately 170.81 min including intervening checks and pauses. Timings do not measure GPU memory or model performance.

The exact private execution source archive contains 83 files; archive SHA-256 is `fcbf58801d9148b4e491875cc2469b14480056b02ae649a4e1bf32cdbc14191e`. Original execution protocol SHA-256 is `5516e5565387167c4de2f6d1fbd9ec3d5c65bd61a12a9834b1fcab3cc9367b3b`. The public README was subsequently revised for completion links, portable commands and path redaction; its hash intentionally differs. The revised public README SHA-256 is `8288b6c0967c3654106701bf3dfc4a7cbd0da364969412db4a990092ac66921a`. Historical manifests and archived sources are unchanged. Live-source verification of those historical stages must use that archived document and exact source snapshot, rather than overriding a mismatch.

The six new source/test files retain their original execution bytes. Repository-local `-text` attributes prevent Git LF/CRLF conversion for those paths without changing global configuration or existing trainer sources. Their SHA-256 values are:

| File | Execution/source SHA-256 |
| --- | --- |
| `scripts/analyze_reference_lesions.py` | `46109ae5841597d96e85bb8092dac4e899881e7eaf89accc9493ce569dd1820f` |
| `methods/manu_unet/analyze_reference_resampling.py` | `5f20cb930478663a9e70fdefe12ddf17bb79ee3c5c4b88c0d72d62afb1775dcc` |
| `scripts/report_reference_lesions.py` | `59496d7573e96deae9729b37892b52c83f11ab99b650943ba7acf46888bb175b` |
| `tests/test_reference_lesions.py` | `cf6d15f4f68b8faf59be81580763e1a84c25f8116166e30409e9789c3486a3e8` |
| `tests/test_reference_resampling.py` | `bf3e821593413a4cf1cc48dde4722cdddaf6b347963db7f55831de962b5d161c` |
| `tests/test_reference_report.py` | `6d17c62e9b4921300622a233c31616b3a0fe8a76c1e5813a2c8adf5124213aa0` |

Existing shared-source hashes in historical manifests are raw checkout-byte hashes and remain line-ending dependent. They are not claims about normalized Git blobs. The original raw-byte archive is authoritative for exact historical verification; a fresh checkout alone, especially with different LF/CRLF settings, is insufficient. No global renormalization or trainer migration-pin repair is part of this change. The historical report finalizer also requires private smoke/preflight/geometry/guard evidence, as documented in the experiment README. Public code supports review and future separately authorized executions; it does not make unavailable patient data or historical artifacts reproducible from Git alone.

## Scientific limitations


- Components are computational objects and may merge multiple clinical lesions or split one clinically considered lesion. Tiny components were not filtered or declared annotation errors.
- This is a fixed lesion-positive cohort. It cannot estimate patient-level specificity, negative-examination behaviour, diagnostic performance or external validity.
- The entire reference cohort is now exposed for descriptive EDA. The unavailable exact 128³ split cannot be reconstructed or invented. Future development must acknowledge this exposure; an untouched external or prospective test cohort would be preferable for final evaluation where feasible. Reusing these references in a new split cannot undo this exposure and must remain explicitly exploratory.
- Current specified MONAI 1.5.1 preprocessing is verified; the environment used by the historical 128³ run remains unverified. The results are not a retrospective reproduction claim for that historical preprocessing.
- Random augmentation, patch extraction, sampler coverage, network downsampling, optimization, checkpoint selection and actual model predictions were outside this primary study. No reference-only result can apportion causal responsibility among them.
- Threshold crossings use attributed target volume per native ID; they do not redefine the clinical identity or total volume of a merged target object. Size and voxel-count thresholds are research categories, not clinical importance thresholds.
- Primary categories preserve the inherited strict comparison of affine-determinant floating-point volumes. Nominal 1/10 mL target-grid boundaries can fall just below their mathematical threshold numerically. The explicit QC tallies quantify this sensitivity; a different numerical-boundary convention would require a separately versioned analysis rather than silently changing this run.
- Bootstrap intervals omit annotation uncertainty and model-training variation. Unobserved topology events cannot be ruled out under other native spacings, transforms or cohorts.
- The broad pytest suite remains unrun, with the isolated pre-existing migration fixture issue documented above. Focused scientific/QC checks do not establish model quality.

## Hypotheses and interpretation


| Hypothesis | Assessment |
| --- | --- |
| Sub-mL components can make a much larger contribution to component count than TMTV | Supported descriptively by the quantified count/volume shares; the direction follows size weighting, while this cohort establishes the magnitude. |
| Loss of sub-mL components can reduce recall much more than mathematical Dice | Supported as a mathematical illustration on these references; not a model-performance result or bound. |
| The specified deterministic preprocessing changes physical lesion representation | Observed: the attributed-volume changes above quantify this effect. |
| Current preprocessing causes disappearing/split/merged reference components | No disappearance, splitting, merging or complex correspondence was observed in this cohort under the specified transform. This says nothing causal about model misses. |
| Size, voxel count or SUVmax explains the historical U-Net misses | Inconclusive: missing model artifacts and reference-only study design prevent this conclusion. |
| RQ-U2 identifies the final segmentation architecture or methodology | Unsupported: no candidate methods were trained or compared in this study. |


The absent topology-loss events reduce support for direct component erasure by this specified transform in this cohort. They do not identify why trained models miss lesions. Aggregate signed volume changes can hide larger individual absolute and relative changes. Native size strata remain the analysis strata even when target categories change. SUVmax/size relationships remain reference-only associations.

## Recommended future investigations


1. **Resolve evaluation provenance and future development roles.** Recover existing 128³ predictions, evaluation artifacts and split/checkpoint metadata if available; do not rerun inference as a substitute without separate approval. Define development-only analyses and how previous whole-cohort reference exposure will be acknowledged before any tuning or method promotion.
2. **Prespecify detection-aware evaluation and selection.** Plan a controlled development study using native small-component recall and false-positive volume alongside Dice, with explicit denominators, component matching and checkpoint rules. This is a proposed protocol, not authorization to train.
3. **Investigate sampler/patch coverage and objective tradeoffs separately.** The reference size/voxel distributions can motivate hypotheses about small-object coverage, context and weighting. Test one change at a time against the reproducible comparator under matched splits/resources; do not assume the previous pilot already settled the question.
4. **Evaluate preprocessing hypotheses conditionally on the observed geometry.** Use the recorded spacing, physical-volume changes and topology results to prioritize a controlled spacing/interpolation or representation study if justified. Retain quantitative SUV, alignment, full field of view and native-grid outputs. Absence of observed disappearance should reduce priority for explanations relying specifically on erased reference components, without ruling out other preprocessing effects.
5. **Consider architectural or other segmentation approaches only through additional matched studies.** Multi-scale context, representations or other methods remain candidate hypotheses. RQ-U2 provides input/evaluation context and does not select an architecture or final methodology. Do not start SAM 3, MedSAM2, MedGemma or any additional experiment under this authorization.


No next experiment is selected or authorized here. Before tuning, define development roles and acknowledge whole-cohort reference exposure; a newly assigned split cannot undo that exposure. Prefer genuinely untouched data for final evaluation where feasible. Discuss a numerical-boundary convention before any separately versioned revision of this analysis. Preserve native-grid evaluation, quantitative SUV, patient grouping and detection/false-positive measures while investigating additional preprocessing, sampling, architectural or segmentation approaches.
