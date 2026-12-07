# RQ-U2: exploratory reference-lesion analysis

Authoritative continuation protocol **RQ-U2-v1**, approved 2026-12-07. Status: synthetic tests, five-patient smoke test and subsequently authorized full-cohort analysis completed. No further experiment is authorized by this document. See the [aggregate results](../../docs/research-results/2026-12-07-reference-lesion-analysis.md) and [incremental research record](../../docs/research-record.md).

## 1. Overall project context

Research automatic lymphoma lesion detection and segmentation from FDG PET/CT. Existing autoPET and U-Net experiments are preliminary research and starter implementations, not the final methodology or a completed experimental study. Investigate substantially more approaches before selecting the final methodology. Preserve manuscripts and prioritize research over manuscript writing.

Recorded preliminary findings, not reverified here: 145 examinations / 144 patients; 3,304 reference components, 1,957 below 1 mL; Microsoft baseline mean Dice approximately 0.301; adapted MANU U-Net 96³ mean Dice 0.4865, 128³ mean Dice 0.5577; 128³ small-lesion recall approximately 19.2%, mean unmatched false-positive volume approximately 47.6 mL. A later sampling/loss pilot improved Dice while reducing small-lesion detection. Some original artifacts remain unavailable.

## 2. Objective

Explore reference lesion size and voxel-count distributions; small-lesion contribution to total metabolic tumour volume (TMTV); relationships between size, voxel count and SUVmax; deterministic training preprocessing effects on lesion representation; and why voxel Dice and lesion recall differ. Reference-only analysis cannot establish causal reasons for trained-model misses. Model-linked analysis remains conditional on recovery of existing predictions and evaluation artifacts. Never rerun training or inference to replace missing artifacts.

## 3. Inputs

Use an explicit external dataset path supplied as `--data-root "$DATA_ROOT"`. Keep that local path outside committed documentation and do not duplicate the dataset into the worktree. Prior inventory: 145 each of SEG.nii.gz, SUV.nii.gz and CTres.nii.gz; 144 patients. Validate geometry, spatial units, strict binary masks, PET values and file correspondence before analysis. Reuse evaluator and preprocessing code.

## 4. Native reference analysis

Use `scripts/segmentation_metrics.py`: strict binary masks and 18-connected components. Retain every nonempty component without a minimum-size filter or assuming tiny components are annotation errors.

Per component: stable examination-specific ID; native voxel count; volume in mL using `abs(det(affine[:3,:3])) / 1000` per voxel; native quantitative PET SUVmax without clipping/normalization; examination and patient association. Per examination: lesion count, TMTV, counts and TMTV by category, small-lesion TMTV share, native geometry and spacing.

Prespecified volume categories (mL): below 0.05; [0.05,0.1); [0.1,0.25); [0.25,0.5); [0.5,1); [1,10); at least 10. Native voxel-count categories: 1; 2; 3–4; 5–9; 10–19; 20–49; at least 50. Retain empty categories and continuous distributions. Report pooled small-lesion TMTV share and examination-specific share distributions, including zero for examinations without small lesions.

## 5. Deterministic preprocessing analysis

Verify and reuse the actual production functions in `methods/manu_unet/training_data.py`: float32 loading, channel first; CT clipping −154…325 HU and scaling [0,1]; RAS orientation; MONAI Spacingd at 2×2×2 mm, bilinear CT/PET, nearest-neighbour reference. Do not invent a replacement resampler. Record resolved parameters, dependency versions, source hashes, output shapes and affines. Exclude random augmentation, patch extraction and network downsampling. Two-millimetre resampling need not be downsampling.

Assign stable native component IDs; carry them through the same orientation and nearest-neighbour mapping onto the production target grid. Independently label the target binary mask using shared 18-connectivity. Construct a native-ID / target-component graph. Distinguish survival, disappearance, splitting, merging and complex changes involving both splitting and merging. Per native component: target voxel count, attributed physical volume, signed/absolute/relative volume change, size-category crossing and correspondence status. Require exact tagged/production foreground agreement, complete target foreground attribution and component-volume / examination-TMTV consistency.

## 6. Dice interpretation

Clearly label a mathematical illustration removing all sub-mL lesions from an otherwise perfect reference-shaped prediction. For total reference volume V and removed volume S: `Dice = 2(V − S) / (2V − S)`. Compare with remaining-component recall. Calculate examination-level illustrations separately from pooled calculations. These are mathematical metric-weighting illustrations, not measured model performance or achievable-performance bounds.

## 7. Statistical methodology

Report counts and denominators, medians/IQRs, relevant percentiles/ranges, pooled lesion-level and examination-level summaries, and 95% confidence intervals for major proportions, volume shares and paired resampling changes. Use 10,000 patient-cluster bootstrap resamples, fixed recorded seed. Keep both visits and all lesions of a sampled patient together. Recompute ratios within every bootstrap sample. Prioritize estimates and uncertainty over significance tests.

Distinguish descriptive whole-cohort analysis from development-guiding analysis. Do not invent historical folds: the exact 128³ manifest remains unavailable. Whole-cohort EDA exposes held-out references; subsequent development must acknowledge exposure and use appropriate development-only analyses.

## 8. Conditional model-linked extension

Do not implement or execute until historical artifacts are recovered. Potential recall analyses: native volume, voxel count, SUVmax, correspondence status and relationships to misses. Reuse existing C1/C2/C3 matching exactly.

## 9. Expected outputs

Tables: cohort characteristics and examination burden; volume/voxel categories, component counts and TMTV shares; resampling survival, topology and volume changes by native size.

Figures: native volume/voxel distributions; cumulative lesion-count/tumour-volume shares; examination-specific small-lesion TMTV contribution; native versus target volume; survival/topology frequencies; SUVmax versus size; hypothetical Dice versus recall. Use vector PDF where appropriate.

Record reproducibility manifests, input/source hashes, dependency versions, protocol version and completion status. Keep raw patient records and scan-derived outputs private in ignored `runs/analysis/reference-lesion-analysis/<run-id>/`. Only reviewed aggregate summaries belong in `docs/research-results/`.

## 10. Repository placement

Continue in the existing manu-rq-u2 worktree on research/rq-u2. Verify intended origin/main base; create no new branch/worktree. Follow AGENTS.md and repository conventions. Owners: this README; experiment index; `scripts/analyze_reference_lesions.py`; `methods/manu_unet/analyze_reference_resampling.py`; focused tests; ignored run outputs; reviewed research summaries. Explain any necessary deviations. Maintain `docs/research-record.md`.

## 11. Environment

Previously identified existing WSL production environment: MONAI 1.5.1, PyTorch 2.12.1+cu130, NumPy 2.4.6, nibabel 5.3.2; reportedly no cc3d, Matplotlib or pytest. Verify actual imports/compatibility. Other existing environments may supply analysis dependencies. Never mix package directories. Explicitly versioned stages are acceptable only with scientific equivalence and integrity. No installs/upgrades without approval. Windows MONAI 1.2.0 differs from specified 1.5.1. Distinguish current specified preprocessing from verified historical preprocessing: 64³ metadata does not establish the 128³ environment.

## 12. Validation and five-patient smoke test

Focused synthetic checks: physical volume; 18-connectivity; disappearance; merging; splitting; complex correspondence; foreground attribution; component-volume/TMTV consistency; SUVmax; patient-cluster statistics.

After passing, sort patient IDs by SHA-256 of `RQ-U2-smoke-v1|<patient_id>`, take first five and include every examination of each. This validates execution only; draw no scientific conclusions or tuning decisions. Record runtime, peak process memory, output sizes, QC and unexpected behaviour. Stop for review before the full cohort.

## 13. Scientific limitations

Components are computational objects, not necessarily clinically verified individual lesions. Tiny components are not automatically annotation errors. Resampling effects do not establish causal model failure. SUVmax alone establishes neither clinical importance nor conspicuity. The lesion-positive cohort cannot establish patient-level specificity. Missing historical artifacts limit reproducibility/model-linked conclusions. Bootstrap intervals omit annotation uncertainty and model-training variation.

## 14. Restrictions and continuation

The initial approval covered protocol preservation, implementation, synthetic tests and the five-patient smoke test. A subsequent explicit approval covered the completed full-cohort analysis and report. Do not repeat audits, create another worktree/branch, run training or inference, start SAM 3 / MedSAM2 / MedGemma, install dependencies without approval, modify original LaTeX/PDF/preserved drafts, stage/commit/push, or start another cohort execution without authorization. Use findings after RQ-U2 to decide additional preprocessing, sampling, architectural or segmentation research.

## Implementation and execution record

The branch was aligned with the existing local `origin/main` snapshot `74b54791d5c303547de6ddcc03b718644a09f7d8`, preserving the initial uncommitted clarification and record. No fetch was needed. This replaces its initial merge base `9b4cbdb`; the original checkout is unchanged.

Verified existing WSL environments: `manu500` imports MONAI 1.5.1, torch 2.12.1+cu130, NumPy 2.4.6 and nibabel 5.3.2, but lacks cc3d, Matplotlib, pytest and SciPy. `autopet3` imports NumPy 2.4.6, nibabel 5.4.2, cc3d 4.1.0, Matplotlib 3.11.2 and SciPy 1.17.1; it has no MONAI or pytest. No packages were installed. Native analysis/graph analysis/plots use autopet3; production transforms use manu500. No package directories are mixed. Array intermediates are lossless compressed NPZ files with SHA-256 checks, recorded affines and exact foreground agreement. Native labels are canonicalized by first C-order voxel. Scientific production source files and identity pins are unchanged.

The CLI supports `--scope smoke` (default) and `--scope full`. The full scope requires exactly 145 examinations / 144 patients; it was added only after explicit approval. Presence-only discovery selects cases before decoding. The smoke selection and all scientific definitions remain unchanged. No folds or checkpoints are selected: this is reference-only EDA. Bootstrap seed is **20261207**, with 10,000 patient-cluster samples and percentile 95% intervals. Empty category denominators yield null estimates, not invented zeros; zero counts with nonempty denominators remain zero. Resampling status is assigned to the entire connected bipartite graph group: any splitting and merging in a group makes it complex. Disappearance is distinct from a size-category crossing into a surviving category.

From the repository root under Linux/WSL, use two existing, compatible environments. Set `ANALYSIS_PYTHON` to the analysis interpreter, `PREPROCESS_PYTHON` to the MONAI 1.5.1 interpreter, `DATA_ROOT` to the external dataset and `RUN` to a fresh study output directory. These examples document the workflow; they are not authorization to rerun it.

```bash
"$ANALYSIS_PYTHON" -m unittest tests.test_reference_lesions tests.test_reference_report
"$PREPROCESS_PYTHON" -m unittest tests.test_reference_resampling

# SCOPE=smoke by default; full requires explicit cohort authorization.
"$ANALYSIS_PYTHON" -m scripts.analyze_reference_lesions --stage native --scope "${SCOPE:-smoke}" --data-root "$DATA_ROOT" --output "$RUN"
"$PREPROCESS_PYTHON" -m methods.manu_unet.analyze_reference_resampling --output "$RUN" --threads 4
"$ANALYSIS_PYTHON" -m scripts.analyze_reference_lesions --stage summarize --output "$RUN"
```

The completed full-run report also used `scripts.report_reference_lesions`. That finalizer is deliberately specific to the historical 145-examination run: it requires the preserved smoke outputs, preflight evidence, cross-environment geometry record and zero-call migration audits. A fresh clone without these private artifacts cannot reproduce that finalization step. Do not remove its checks or manufacture missing evidence. The original local `.scratch/full-cohort-preflight/preflight-original.json` is required by that historical finalizer; its bytes are also preserved with the full-run artifacts. The aggregate summary is sufficient to review the findings without distributing those artifacts.

Each stage refuses overwriting its outputs and records completion only after QC. `native.json`, `resampling.json` and `summary-stage.json` capture versions, source/input/artifact hashes, resolved transform parameters, shapes/affines, timings and Linux process peak RSS. Native and target arrays, per-component/examination records, CSV tables, bootstrap summary and seven vector PDFs stay in ignored run outputs. Resource byte counts in stage manifests are measured before writing their final manifest; the handoff records final directory size separately. Keep reviewed aggregate summaries separate from this frozen protocol. Unreviewed smoke details stay in the incremental record and private run artifacts.

Pytest is unavailable in all verified environments. The focused tests use standard-library unittest. The broader CPU unittest suite uses the existing `lymphoma_seg` environment (MONAI 1.2.0, NumPy 1.24.3, cc3d 3.12.3); its results do not substitute for the focused MONAI 1.5.1 mapping tests.

## Documentation provenance and source representation

The original execution document had SHA-256 `5516e5565387167c4de2f6d1fbd9ec3d5c65bd61a12a9834b1fcab3cc9367b3b`. Its exact bytes remain in the private full-run source archive. This commit-preparation revision removes personal paths, updates completion status and commands, and links the aggregate results; it changes the document hash without changing RQ-U2-v1 scientific settings. Historical manifests remain unchanged. Their live-source verifier should reject this revised README; use the exact archived execution sources and protocol to verify historical stages. Never rewrite their recorded identities to make a current checkout pass.

The [aggregate summary](../../docs/research-results/2026-12-07-reference-lesion-analysis.md#reproducibility-and-validation) explains the narrow Git line-ending attributes, preserved source hashes and remaining shared-source CRLF limitation. No global Git setting or trainer identity pin was changed.
