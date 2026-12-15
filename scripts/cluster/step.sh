#!/usr/bin/env bash
# One Curiosity step under smstool (see smstool.toml). Usage: step.sh preprocess_data|ladder_run
set -euo pipefail
step="${1:?usage: step.sh preprocess_data|ladder_run}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$here/env.sh"
cur=(python -m curiosity_meds)

case "$step" in
  preprocess_data)
    meds_dir="${SMS_PARAM_MEDS_DIR:-/groups/mm6677_gp/ffp2106/data/NWICU_MEDS}"
    echo "[curiosity] preprocess_data meds_dir=$meds_dir"
    "${cur[@]}" preprocess_data --profile zero_shot_materialized \
      "external_meds_dir=$meds_dir" "output_data_dir=$SMS_OUTPUT/data" \
      ${SMS_PARAM_CONFIG:+"config_file=$SMS_PARAM_CONFIG"}
    ;;
  ladder_run)
    # The run's configuration: base config + shape, learning rate, budget and schedule (as scale-ladder's
    # write_config builds it), kept in the run's export.
    python "$here/ladder_config.py" "${SMS_PARAM_BASE:-configs/scaling/base.yaml}" "$SMS_OUTPUT/config.yaml" \
      --hidden "${SMS_PARAM_HIDDEN:?-p hidden=}" --layers "${SMS_PARAM_LAYERS:?-p layers=}" \
      --lr "${SMS_PARAM_LR:?-p lr=}" --budget "${SMS_PARAM_BUDGET:?-p budget=}" \
      ${SMS_PARAM_SCHEDULE:+--schedule "$SMS_PARAM_SCHEDULE"}
    "${cur[@]}" pretrain --profile zero_shot_materialized \
      "input_data_dir=$SMS_INPUT_CURIOSITY_DATA/data" \
      "output_pretrained_algorithm_dir=$SMS_OUTPUT/pretrained" \
      "config_file=$SMS_OUTPUT/config.yaml" "seed=${SMS_PARAM_SEED:-0}"
    # Exported at <export>/scaling/run.json, so the local planner reads results/<run_id>/export/scaling/run.json
    # and names the run after its run id.
    mkdir -p "$SMS_OUTPUT/scaling"
    cp "$SMS_OUTPUT/pretrained/scaling/run.json" "$SMS_OUTPUT/scaling/run.json"
    ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
