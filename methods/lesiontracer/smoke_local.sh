#!/usr/bin/env bash
# Local end-to-end pipeline check (RTX 5060, WSL): 2 train / 1 inner-val / 1 held-out examination,
# 64^3 smoke configuration, a few iterations. Not evidence of model quality.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PY:-$HOME/venvs/autopet3/bin/python}"
BIN="$(dirname "$PY")"
WORK="${WORK:?set WORK to a new smoke directory}"
SPLITS="${SPLITS:?set SPLITS to the MANU split manifest}"
DATA="${DATA:-$REPO/data/autopet-v2-lymphoma}"
EVAL_DATA="${EVAL_DATA:-$REPO/data/autopet-v2-lymphoma}"   # scoring always reads the original data
TRAINER="${TRAINER:-autoPET3_Trainer_MANU_smoke}"         # or autoPET3_Trainer_MANU_e500es_smoke
CKPTS="${CKPTS:-checkpoint_final.pth}"
FOLD="${FOLD:-0}"
[ -e "$WORK" ] && { echo "refusing to reuse $WORK"; exit 1; }
export nnUNet_raw="$WORK/raw" nnUNet_preprocessed="$WORK/preprocessed" nnUNet_results="$WORK/results"
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-2}" PYTHONPATH="$REPO"
# torch.compile needs a C compiler (absent in this WSL); it changes speed only. On by default on HPC.
export nnUNet_compile="${nnUNet_compile:-f}"
L=$((500 + FOLD)); O=$((510 + FOLD)); HO="$WORK/heldout_f$FOLD"
RUN=("$PY" -m methods.lesiontracer.run)
cd "$REPO"
set -x
"${RUN[@]}" prepare --fold "$FOLD" --splits "$SPLITS" --data-root "$DATA" --heldout-dir "$HO" \
    --limit '{"train":2,"validation":1,"held_out":1}'
"$BIN/nnUNetv2_extract_fingerprint" -d "$L" -np 3
"${RUN[@]}" plans --fold "$FOLD" --smoke-patch 64
"$BIN/nnUNetv2_preprocess" -d "$L" -plans_name nnUNetResEncUNetLPlansMultiTalent -c 3d_fullres -np 3
"$BIN/nnUNetv2_preprocess" -d "$O" -plans_name nnUNetResEncUNetLPlansMultiTalent -c 3d_fullres -np 3
"$BIN/nnUNetv2_merge_lesion_and_organ_dataset" -l "$L" -o "$O"
"${RUN[@]}" splits --fold "$FOLD"
"${RUN[@]}" train --fold "$FOLD" --trainer "$TRAINER" --configuration 3d_fullres_smoke
"${RUN[@]}" train --fold "$FOLD" --trainer "$TRAINER" --configuration 3d_fullres_smoke --resume
for CK in $CKPTS; do
  STEM=${CK%.pth}
  "${RUN[@]}" predict --fold "$FOLD" --heldout-dir "$HO" --trainer "$TRAINER" \
      --configuration 3d_fullres_smoke --checkpoint "$CK"
  "${RUN[@]}" manifest --fold "$FOLD" --heldout-dir "$HO" --data-root "$EVAL_DATA" \
      --prediction-dir "$HO/predictions_$STEM" --output "$HO/evaluation_inputs_$STEM.json"
done
echo SMOKE_PIPELINE_DONE
