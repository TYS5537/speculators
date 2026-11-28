#!/usr/bin/env bash

stop_vllm_server() {
    echo "Stopping vLLM server..."
    kill "$1" 2>/dev/null || true
    wait "$1" 2>/dev/null || true
}

wait_for_vllm_server() {
    echo "Waiting for vLLM server to be ready..."
    until curl -sf "http://localhost:${1}/health" > /dev/null 2>&1; do
        sleep 2
    done
    echo "vLLM server ready."
}
