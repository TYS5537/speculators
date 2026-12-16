# launch_vllm.py

Launches a vLLM server configured for hidden states extraction, used for online training or offline hidden states generation.

Use `train MODEL` to run the extractor. Pass `--provenance-dir` with the run directory to record the command, patch and checkpoint hash. When using `eval MODEL --spec-model DRAFTER`, keep the additional drafter hash with the evaluation results.

For [local DSpark checkpoints](../user_guide/tutorials/serve_vllm.md), `eval` reads the method and proposal length from the saved draft configuration. Explicit `--spec-method` and `--spec-tokens` options take precedence. The inference server needs no SpecZip options, even after training with compressed features.

## Basic Usage

```bash
python scripts/launch_vllm.py train Qwen/Qwen3-4B \
  --target-layer-ids 1 9 17 25 33 --provenance-dir ./output/server
```

## Arguments

### Positional Arguments

- **`model`** (str, required) Model name or path to extract hidden states from.

### Speculators Arguments

- **`--hidden-states-backend`** defaults to `file`. The available backends depend on the installed `hs_connectors` package and target integration. Select `speczip` and supply `--speczip-codec` to [compress on the producer](#speczip-producer). With `speczip` alone the server writes ordinary BF16 responses for the [trainer](train.md) to compress.

- **`--hidden-states-path`** (str, default: `/tmp/hidden_states`) The directory to initially cache hidden states to. Note: hidden states may then be moved or deleted by training/offline data generation.

- **`--target-layer-ids`** (int list, default: auto-select) Space-separated list of integer layer IDs from which to capture hidden states. Note: if `--include-last-layer` is enabled (default), the model's last layer will be appended to this list. Default: `[2, num_layers//2, num_layers-3]`

  **Important:** If set, you must also pass the same layer ids to the training script using `--target-layer-ids`, **excluding** the final layer — training takes the auxiliary layers only. For the [full example](#full-example) below, that is `--target-layer-ids 5 20 40`.

- **`--include-last-layer` / `--no-include-last-layer`** (flag, default: `True`) Append the last layer (`num_hidden_layers`) to `target_layer_ids` for verifier hidden states extraction.

- **`--dry-run`** (flag) Print the command that would be executed without running it.

### SpecZip producer

First [fit a SpecZip codebook](../user_guide/hs_compression.md) on BF16 training samples. Use the same target checkpoint and auxiliary layers in the same order. The launcher checks the number of slots and hidden width. These dimensions alone cannot identify a change in layer order.

```bash
python scripts/launch_vllm.py train Qwen/Qwen3-4B \
  --provenance-dir ./output/qwen3-4b-speczip \
  --target-layer-ids 1 9 17 25 33 --include-last-layer \
  --hidden-states-backend speczip \
  --hidden-states-path /shared/speczip-responses \
  --speczip-codec /shared/fit16/speczip.safetensors \
  -- --dtype bfloat16
```

Pass these options before the `--` separator. The device and writer options require `--speczip-codec`.

- **`--speczip-codec PATH`** selects the fitted codebook. The producer reads BF16 auxiliary states followed by the final teacher layer and writes packed responses directly. The codebook controls the auxiliary bit allocation and the teacher format (BF16, FP8, or [adaptive Top-K probabilities](../user_guide/hs_compression.md#topk-teacher)). Top-K requires a local target model directory with supported safetensors weights. The producer loads the final RMSNorm and output head from that directory.
- **`--speczip-device`** selects the projection device. The default `auto` uses the source CUDA or NPU device when available and falls back to CPU for other source devices. Explicit choices are `cpu`, `cuda`, `cuda:N`, `npu` and `npu:N`.
- **`--speczip-queue-depth`** bounds the number of pending writes. The default is `4`. A full queue stalls new submissions until a writer frees a slot.
- **`--speczip-workers`** sets the number of writer threads. The default is `1`. Both writer settings must be positive integers. Increasing concurrency can increase memory use.

Use a shared filesystem that supports file locks and hard links. Keep the temporary response directory separate from the indexed training cache. Supply the same codebook to [generate-offline-data](data_generation_offline.md#speczip-responses) or place it as `speczip.safetensors` in the [SpecZip trainer's cache](train.md). The DSV4 adapter supports `file`, `http` and `mooncake` only.

### vLLM Arguments

All arguments after `--` are passed directly to vLLM. Common vLLM arguments include:

- `--port`: Server port (default: `8000`)
- `--data-parallel-size`: Number of data parallel instances
- `--tensor-parallel-size`: Number of GPUs for tensor parallelism
- `--gpu-memory-utilization`: GPU memory utilization (0.0 to 1.0)
- `--max-model-len`: Maximum model context length
- `--trust-remote-code`: Allow custom model code execution

See [vLLM CLI documentation](https://docs.vllm.ai/en/latest/cli/) for full list of options.

### Render throughput defaults

[prepare_data.py](prepare_data.md) `--render-endpoint` points at this server and drives its `/v1/chat/completions/render` endpoint. To keep that stage from serializing in vLLM's stock single-process, single-renderer front end, `launch_vllm.py` derives `--api-server-count` from the CPUs available to the process and defaults `--renderer-num-workers` to `2`.

On the standard 384-CPU H100 node, this resolves to `--api-server-count 18 --renderer-num-workers 2`, paired with 72 preprocessing workers. The default intentionally leaves 25% of the CPU budget for native runtime threads and other application work; smaller hosts scale down automatically. Arguments passed after `--` follow the defaults, so an explicit value still wins. No frontend defaults are added with `--headless`.

For non-headless launches, the script also defaults `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1`, and `RAYON_NUM_THREADS` to `2`. These defaults prevent each API-server process from creating a host-sized native thread pool; values already present in the environment are preserved.

See the [training tutorial](../user_guide/tutorials/train.md) for a matching extractor and trainer. These flags scale only the HTTP front end (chat-template application and tokenization); the engine and hidden-states connector are unaffected.

## Full Example

```bash
python scripts/launch_vllm.py train meta-llama/Llama-3.1-70B-Instruct \
  --provenance-dir ./output/server \
  --hidden-states-path /data/hidden_states \
  --target-layer-ids 5 20 40 \
  -- --data-parallel-size 2 --tensor-parallel-size 4 \
  --port 8000
```
