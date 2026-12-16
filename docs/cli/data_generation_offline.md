# generate-offline-data

Generates training data for speculator models by extracting hidden states from a running vLLM server. Connects to a vLLM endpoint via the OpenAI-compatible API and saves output as individual `.safetensors` files for offline training.

## Features

- **Automatic resumption** — Detects existing `.safetensors` files in the output directory and skips already-completed samples, so interrupted runs can be resumed without reprocessing.
- **Error handling with auto-retries** — Failed requests are automatically retried up to `--max-retries` times. Samples that still fail are skipped by default, allowing the rest of the dataset to complete.
- **Consecutive failure detection** — Aborts early after `--max-consecutive-errors` consecutive failures to avoid silently churning through the dataset when the server is unreachable.
- **Async concurrency** — Sends multiple requests to the vLLM server in parallel, controlled by `--concurrency`, for high throughput.
- **Output validation** — Optional `--validate-outputs` flag verifies that saved hidden states match expected token IDs and sequence lengths.

## Basic Usage

```bash
speculators generate-offline-data \
  --preprocessed-data ./preprocessed_dataset \
  --output ./training_data \
  --max-samples 5000
```

## Arguments

### Model Arguments

- **`--endpoint`** (str, default: `http://localhost:8000/v1`) The address of the vLLM instance to use for hidden states generation. The vLLM instance must be configured for hidden states extraction (see [launch_vllm.py](launch_vllm.md)).

- **`--model`** (str, default: `None`) HuggingFace model ID or local path for the target model. Used for verification only - the model is auto-detected from the vLLM endpoint.

### Data Arguments

- **`--preprocessed-data`** (str, required) Path to preprocessed dataset (produced by [prepare-data](prepare_data.md)).

- **`--max-samples`** (int, default: `None`) Maximum number of samples to process. If `None`, processes all samples.

### Output Arguments

- **`--output`** (str, default: `None`) Directory to save generated `.safetensors` files. With `--speczip-codec` and a dataset directory named `open_perfectblend_qwen3_4b_700k` or `qwen3_4b_700k`, the default is `./zipped_hs/qwen3_4b_700k/` relative to the working directory. Other runs default to `<preprocessed-data>/hidden_states`.

- **`--speczip-codec PATH`** accepts [SpecZip responses](#speczip-responses) from a producer using the matching codebook. Omit this option for raw BF16 or ordinary FP8 responses.

### Hidden States Generation Arguments

- **`--concurrency`** (int, default: `32`) Number of active vLLM requests at a time. The number of async workers is set to `2 * concurrency`.

- **`--validate-outputs`** (flag) Verify token IDs and sequence lengths in generated files and in this rank's requested cache rows. New SpecZip responses are always checked, including when this flag is omitted.

- **`--request-timeout`** (float) Timeout in seconds for each individual vLLM request. With SpecZip this also limits the separate wait for the producer to release each response file's lock.

- **`--max-retries`** (int) Maximum number of retry attempts per request on failure.

- **`--fail-on-error`** (flag) Abort when a request fails after all retries. By default, failed samples are skipped.

- **`--max-consecutive-errors`** (int, default: value of `--concurrency`) Abort after this many consecutive sample failures (each sample already retried `--max-retries` times). Prevents silently churning through the entire dataset when the server is down. Ignored when `--fail-on-error` is set.

### Multi-Node Arguments

- **`--world-size`** (int, default: `1`) Number of nodes participating in data generation. Each node is assigned a contiguous, non-overlapping chunk of the dataset. This is the number of nodes, not the number of GPUs.

- **`--rank`** (int, default: `0`) Zero-based index of the current node. Must be in the range `[0, world-size)`.

## SpecZip responses

Start the [SpecZip producer](launch_vllm.md#speczip-producer) and wait for it to become ready. The offline command must be able to read the paths returned by vLLM. Use a separate output directory on a filesystem that supports hard links. The legacy `python scripts/data_generation_offline.py` entrypoint accepts the same option.

```bash
speculators generate-offline-data \
  --endpoint http://localhost:8000/v1 \
  --preprocessed-data ./preprocessed_dataset \
  --output /shared/speczip-cache \
  --speczip-codec /shared/fit16/speczip.safetensors \
  --validate-outputs
```

The command installs `speczip.safetensors` once in the output directory and saves packed rows as `hs_<index>.safetensors`. It checks the codebook fingerprint, token IDs, packed shapes and teacher values without reconstructing the auxiliary states. For multimodal requests it validates the entire response before trimming to the requested token prefix. Matching full responses retain their original bytes.

Resume with the same codebook and dataset order on every rank. The command rejects mixed raw and packed rows, a missing cache codebook or a conflicting fingerprint. Existing packed rows remain intact on validation failure. To compress an existing BF16 directory, follow the [offline conversion guide](../user_guide/hs_compression.md).

For [training](train.md), keep the codebook with the indexed files and pass `--hidden-states-backend speczip --hidden-states-path /shared/speczip-cache`. Add `--on-missing raise` to require a complete cache.

## Full Example

```bash
speculators generate-offline-data \
  --endpoint http://localhost:8000/v1 \
  --preprocessed-data ./preprocessed_dataset \
  --output ./hidden_states \
  --concurrency 64 \
  --validate-outputs
```
