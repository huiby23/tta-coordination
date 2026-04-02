#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/../.. && pwd)"
cd "$ROOT_DIR"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate myconda

export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_PROJECT="${WANDB_PROJECT:-cec-formal-repro}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$ROOT_DIR/.jax_cache}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-1}"

STAGE="${1:-cec}"

IFS=' ' read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4 5}"
IFS=' ' read -r -a LAYOUTS <<< "${LAYOUTS:-cramped_room_9 counter_circuit_9 forced_coord_9 asymm_advantages_9 coord_ring_9}"

COMMON_ARGS=(
  hydra.run.dir=.
  hydra.output_subdir=null
  hydra.job.chdir=False
  ENV_NAME=overcooked
  GRAPH_NET=True
  LSTM=True
  NUM_ENVS="${NUM_ENVS:-512}"
  NUM_STEPS="${NUM_STEPS:-256}"
  TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-100000000}"
  WANDB_MODE="${WANDB_MODE}"
  PROJECT="${WANDB_PROJECT}"
  ENTITY=
  TRAIN_KWARGS.overwrite_ckpt=False
)

run_chain() {
  local script="$1"
  local seed="$2"
  local ckpt_start="$3"
  local ckpt_end="$4"
  shift 4

  for ckpt_id in $(seq "${ckpt_start}" "${ckpt_end}"); do
    echo "[$(date '+%F %T')] ${script} seed=${seed} ckpt=${ckpt_id} $*"
    python "${script}" \
      "${COMMON_ARGS[@]}" \
      SEED="${seed}" \
      TRAIN_KWARGS.ckpt_id="${ckpt_id}" \
      "$@"
  done
}

run_cec() {
  for seed in "${SEEDS[@]}"; do
    run_chain \
      baselines/CEC/ippo_general.py \
      "${seed}" \
      0 \
      29 \
      MAX_TRAIN_STEPS=3000000000 \
      FCP=False \
      TRAIN_KWARGS.finetune=False \
      ENV_KWARGS.random_reset=True \
      ENV_KWARGS.random_reset_fn=reset_all \
      ENV_KWARGS.layout=cramped_room_9 \
      ENV_KWARGS.max_steps=100
  done
}

run_single_ippo() {
  for layout in "${LAYOUTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_chain \
        baselines/CEC/ippo_general.py \
        "${seed}" \
        0 \
        15 \
        MAX_TRAIN_STEPS=1600000000 \
        FCP=False \
        TRAIN_KWARGS.finetune=False \
        ENV_KWARGS.random_reset=False \
        ENV_KWARGS.random_reset_fn=reset_all \
        ENV_KWARGS.layout="${layout}" \
        ENV_KWARGS.max_steps=100
    done
  done
}

run_fcp() {
  for layout in "${LAYOUTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_chain \
        baselines/CEC/fcp_general.py \
        "${seed}" \
        0 \
        19 \
        MAX_TRAIN_STEPS=2000000000 \
        FCP=True \
        TRAIN_KWARGS.finetune=False \
        FCP_KWARGS.train_oracle=False \
        ENV_KWARGS.random_reset=False \
        ENV_KWARGS.random_reset_fn=reset_all \
        ENV_KWARGS.layout="${layout}" \
        ENV_KWARGS.max_steps=100
    done
  done
}

run_e3t() {
  for layout in "${LAYOUTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_chain \
        baselines/CEC/e3t.py \
        "${seed}" \
        0 \
        15 \
        MAX_TRAIN_STEPS=1600000000 \
        FCP=False \
        TRAIN_KWARGS.finetune=False \
        ENV_KWARGS.random_reset=False \
        ENV_KWARGS.random_reset_fn=reset_all \
        ENV_KWARGS.layout="${layout}" \
        ENV_KWARGS.max_steps=100
    done
  done
}

run_cec_ft() {
  for layout in "${LAYOUTS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      run_chain \
        baselines/CEC/ippo_general.py \
        "${seed}" \
        0 \
        1 \
        MAX_TRAIN_STEPS=200000000 \
        FCP=False \
        TRAIN_KWARGS.finetune=True \
        ENV_KWARGS.random_reset=False \
        ENV_KWARGS.random_reset_fn=reset_all \
        ENV_KWARGS.layout="${layout}" \
        ENV_KWARGS.max_steps=100
    done
  done
}

case "${STAGE}" in
  cec)
    run_cec
    ;;
  single_ippo)
    run_single_ippo
    ;;
  fcp)
    run_fcp
    ;;
  e3t)
    run_e3t
    ;;
  cec_ft)
    run_cec_ft
    ;;
  all)
    run_cec
    run_single_ippo
    run_fcp
    run_e3t
    run_cec_ft
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    exit 1
    ;;
esac
