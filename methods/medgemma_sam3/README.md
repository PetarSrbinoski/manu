# MedGemma → SAM 3 on FDG PET/CT

MedGemma 2 26B proposes lesion boxes on paired axial PET/CT slices. The script converts each box center to a positive SAM 3 click, saves the geometry and prompt in JSON, and runs SAM 3 in a separate process. SAM 3 propagates masks to neighboring slices and exports a binary uint8 NIfTI on the original PET grid. Automatic inference only opens PET and CT. This is a zero-shot research pilot; neither lesion localization nor segmentation accuracy has been established.

## Start here: one command

Accept access to [MedGemma 2 26B](https://huggingface.co/google/medgemma-2-26B-A4B-it) and [SAM 3](https://huggingface.co/facebook/sam3) on Hugging Face. On a Linux x86-64 machine with Python 3.12 (`venv`) and an NVIDIA driver compatible with CUDA 12.8, extract the archive and run:

```bash
bash run-petct.sh /path/to/exams patient/exam /path/to/pilot-output
```

Replace `patient/exam` with the relative directory containing `SUV.nii.gz` and `CTres.nii.gz`. The script installs the pinned environment, prompts for a Hugging Face read token if needed, downloads missing weights, runs both CUDA smoke tests, then localizes and segments the exam. The script prints the path to `SEG_pred.nii.gz` when it finishes. Run the same command to retry; it reuses the environment, cached weights and completed stages. `MANU_ENV_DIR` and `MANU_MODEL_CACHE` can override the defaults under `$HOME`. Allow at least 70 GB of free space plus room for exams and outputs.

## Run stages individually

From the extracted MANU checkout, use **Linux x86-64, CPython 3.12 with `venv`, and an NVIDIA driver compatible with CUDA 12.8**. Start with a native-BF16 80 GB-class GPU for the 26B model. Select the intended GPU(s) before running, for example `export CUDA_VISIBLE_DEVICES=0`. The lock installs CUDA-enabled PyTorch and its runtime wheels; a standalone CUDA toolkit is unnecessary. Allow at least 70 GB free for the model cache and environment, plus space for exams and outputs. The two pinned model snapshots alone are about 55 GB combined.

```bash
bash methods/medgemma_sam3/setup.sh "$HOME/venvs/manu-petct"
source "$HOME/venvs/manu-petct/bin/activate"
nvidia-smi
```

Accept access for [Google MedGemma 2 26B](https://huggingface.co/google/medgemma-2-26B-A4B-it) and [Meta SAM 3](https://huggingface.co/facebook/sam3) using your own Hugging Face account. Use a read token authorized for both repositories. No patient data is sent to Hugging Face; after setup, both models run from local files.

```bash
hf auth login
CACHE="$HOME/model-cache/manu-petct"
python -m methods.medgemma_sam3.run download --model medgemma --cache-dir "$CACHE"
python -m methods.medgemma_sam3.run download --model sam3 --cache-dir "$CACHE"
export HF_HUB_OFFLINE=1    # unset before downloading again
python -m methods.medgemma_sam3.run smoke --model medgemma --cache-dir "$CACHE"
python -m methods.medgemma_sam3.run smoke --model sam3 --cache-dir "$CACHE"
```

Run both smoke commands even if the MedGemma answer is `[]`; the SAM 3 smoke independently exercises a real point prompt and mask decode. The smoke commands report GPU names, wall time and peak PyTorch GPU allocation. The setup and smoke must pass on the target machine before scaling up.

### Run one authorized exam

Use aligned, whole-body axial volumes stored as `DATA_ROOT/patient/exam/SUV.nii.gz` (quantitative SUV) and `DATA_ROOT/patient/exam/CTres.nii.gz` (HU, already resampled to the PET shape and affine). `SEG.nii.gz` is optional for inference. Supply a work directory separate from the data tree. Replace `patient/exam` with an actual relative identifier:

```bash
DATA_ROOT=/absolute/path/to/exams
WORK=/absolute/path/to/pilot-one-exam
CASE=patient/exam
python -m methods.medgemma_sam3.run localize --data-root "$DATA_ROOT" --work-dir "$WORK" --cache-dir "$CACHE" --case "$CASE" &&
python -m methods.medgemma_sam3.run segment  --data-root "$DATA_ROOT" --work-dir "$WORK" --cache-dir "$CACHE" --case "$CASE"
```

Open `WORK/localize/patient/exam/overlays/` for up to eight slices with predicted boxes and clicks, and `WORK/segment/patient/exam/SEG_pred.nii.gz` to view the mask on the PET grid. `prompts.json` stores the normalized box, native-resolution display box, `[x,y]` click, native `[i,j,k]` voxel and the orientation transform. Inspect `WORK/{localize,segment}/status.json` for exam status and timings. If MedGemma returns `[]` for every slice, the successful prediction is all zero. Malformed JSON fails the exam and is recorded as an error. Re-run the same command after fixing an operational failure; completed cases with matching inputs and artifacts are reused. Changes to inputs, stride, code or case list need a new work directory.

By default MedGemma reads every axial slice, one frame at a time. Display RGB uses PET windows 0–5 and 0–20 SUV and a CT window of −154 to 325 HU; the actual SUV volume is unchanged. Box-center seeds are deduplicated by slice and point. Propagation re-clicks on the hottest SUV under the previous mask, with a 20-slice bound per direction, a 25% starting SUVmax floor and a 7-pixel expansion bound. These are pilot settings. At 274–619 slices per exam in MANU, start with a single exam to measure latency.

## Score masks and isolate the localizer

For a larger study, use the same `--splits /path/to/splits.json --fold N --role validation` on both stages, in place of `--case`. This checks the PET/CT hashes against the audited MANU patient-grouped split. Use validation to choose stride and any recipe changes; once frozen, use `--role held_out` and a fresh work directory. Omitting both `--case` and `--splits` discovers all paired exams and is intended for exploratory use only.

With aligned binary `SEG.nii.gz` references:

```bash
python -m methods.medgemma_sam3.run score --work-dir "$WORK" --output "${WORK}-scores"
python -m methods.medgemma_sam3.run oracle --data-root "$DATA_ROOT" --work-dir "$WORK" --cache-dir "$CACHE" --case "$CASE"
python -m methods.medgemma_sam3.run score --work-dir "$WORK" --stage oracle --output "${WORK}-oracle-scores"
```

The shared evaluator reports Dice, lesion detection, false-positive volume, TMTV and SUVmax errors. Automated scoring also reports, per exam and lesion size, how many reference lesions were on sampled slices and how many contained a MedGemma click; clicks outside all lesions count as false positives. The oracle uses one reference-derived interior click per lesion and the same SAM 3 propagation. Compare automated and oracle results to see how much is lost at localization versus delineation. Compare with the 128³ MANU U-Net only once matching held-out predictions and split artifacts are available. The current MANU cohort contains only lesion-positive exams and cannot measure performance in negative patients.

If exhaustive slice localization is too slow, test PET-only proposal selection or a fixed stride on inner validation. Measure the fraction of lesions that reach MedGemma and click recall by lesion size before choosing a faster recipe.

## CPU check

The test uses fake model outputs and synthetic NIfTIs, without downloading weights or using CUDA:

```bash
python -m pip install pytest==9.1.1
python -m pytest -q tests/test_medgemma_sam3.py
```
