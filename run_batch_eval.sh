#!/usr/bin/env bash
# Evaluate every checkpoint in CKPT_DIR.
# Example:
#   CKPT_DIR=./outputs/ttt_mot_dancetrack DATASET=DanceTrack bash run_batch_eval.sh
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
CONFIG="${CONFIG:-./configs/r50_deformable_detr_motip_dancetrack.yaml}"
CKPT_DIR="${CKPT_DIR:-./outputs/ttt_mot_dancetrack}"
OUT_ROOT="${OUT_ROOT:-./outputs/eval}"
DATASET="${DATASET:-DanceTrack}"
SPLIT="${SPLIT:-val}"
MODE="${MODE:-evaluate}"
GROUP="${GROUP:-default}"
USE_TTT="${USE_TTT:-1}"

EXTRA_ARGS=()
if [[ "${USE_TTT}" == "1" ]]; then
  EXTRA_ARGS+=("--use_ttt")
fi

"${PYTHON_BIN}" batch_submit_and_evaluate.py \
  --config "${CONFIG}" \
  --ckpt_dir "${CKPT_DIR}" \
  --out_root "${OUT_ROOT}" \
  --dataset "${DATASET}" --split "${SPLIT}" --mode "${MODE}" --group "${GROUP}" \
  "${EXTRA_ARGS[@]}"
