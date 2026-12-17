#!/bin/bash
# Qwen3-8B hidden-state server for DSpark on Ascend.
# Start this script first. Once the server is ready, run
# bash examples/train/dspark_qwen3_8b_trainer.sh in a second terminal.

set -euo pipefail
export OMP_PROC_BIND=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VE_OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1 ACLNN_CACHE_LIMIT=100000 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export NO_PROXY=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54 no_proxy=localhost,127.0.0.1,80.5.5.45,80.5.5.44,80.5.5.54
# ============ Configuration ============
MODEL="/mnt/pipeline-data/beta_lab/weights/Qwen3-8B"
OUTPUT_DIR="${OUTPUT_DIR:-./output/dspark_qwen3_8b_sharegpt_ascend}"
VLLM_PORT=8000
TARGET_LAYER_IDS="1 9 17 25 33"  # Keep in sync with the paired trainer.
VLLM_NPUS="0,1,2,3"
VLLM_EXTRA_ARGS=(--data-parallel-size 4)
# =======================================

echo "Starting the DSpark target server on Ascend NPUs $VLLM_NPUS"
env ASCEND_RT_VISIBLE_DEVICES="$VLLM_NPUS" python scripts/launch_vllm.py "$MODEL" \
    --provenance-dir "$OUTPUT_DIR/checkpoints" \
    --target-layer-ids $TARGET_LAYER_IDS \
    -- --port "$VLLM_PORT" "${VLLM_EXTRA_ARGS[@]}" &
VLLM_PID=$!

# Ensure vLLM is cleaned up on exit
cleanup() {
    echo "Stopping vLLM server..."
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
}

trap cleanup INT TERM

echo "Waiting for vLLM server to be ready..."
until curl --noproxy '*' -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" > /dev/null 2>&1; do
    echo "vLLM not ready yet..."
    sleep 5
done
echo "vLLM server ready."
echo "vLLM is running. Press Ctrl+C to stop it."

wait "$VLLM_PID"
