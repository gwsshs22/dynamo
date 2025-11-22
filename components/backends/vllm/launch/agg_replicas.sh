#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -e
trap 'echo Cleaning up...; kill 0' EXIT

MODEL_NAME=${1:-"Qwen/Qwen3-0.6B"}

# run ingress
python -m dynamo.frontend --http-port=8000 &

if [[ "${FAULT_INJECTION_ENABLED:-${FAULT_INJECTION_ENABLE:-0}}" == "1" ]]; then
  if [[ -z "${FAULT_INJECTION_SO}" ]]; then
    echo "ERROR: FAULT_INJECTION_SO is empty; set it to your fault_injection.so path." >&2
    exit 1
  fi

  if [[ ! -f "${FAULT_INJECTION_SO}" ]]; then
    echo "ERROR: fault injection library not found at ${FAULT_INJECTION_SO}" >&2
    exit 1
  fi

  export CUDA_INJECTION64_PATH=$FAULT_INJECTION_SO
  echo "Fault injection enabled: CUDA_INJECTION64_PATH=${CUDA_INJECTION64_PATH}"
fi

# run worker
# --enforce-eager is added for quick deployment. for production use, need to remove this flag
for i in 0 1; do
  FT_NUM_REPLICAS=2 FT_REPLICA_ID=$i CUDA_VISIBLE_DEVICES=$i python -m dynamo.vllm \
    --model "$MODEL_NAME" \
    --migration-limit 100000 \
    --compilation-config '{"level":3,"debug_dump_path":"","cache_dir":"","backend":"","custom_ops":[],"splitting_ops":["vllm.unified_attention","vllm.unified_attention_with_output","vllm.mamba_mixer2","vllm.mamba_mixer","vllm.short_conv","vllm.linear_attention","vllm.plamo2_mamba_mixer","vllm.gdn_attention"],"use_inductor":true,"compile_sizes":[],"inductor_compile_config":{"enable_auto_functionalized_v2":false}}' &
done
wait
