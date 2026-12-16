# Train a speculator

Use the same target checkpoint for response generation and feature extraction. Run these commands from the repository root after [installing the two environments](../getting_started.md). This walkthrough uses Qwen3-4B and a small sample of on-policy responses.

## Choose how to store hidden states

| Mode    | Trainer arguments                            | Target service              | File behavior                                                    |
| ------- | -------------------------------------------- | --------------------------- | ---------------------------------------------------------------- |
| Online  | `--on-missing generate --on-generate delete` | During training             | Reads existing hits, deletes newly generated files after loading |
| Hybrid  | `--on-missing generate --on-generate cache`  | Until the cache is complete | Saves newly generated rows for subsequent epochs                 |
| Offline | `--on-missing raise`                         | During initial extraction   | Stops on missing rows during training                            |

The Qwen3-4B example scripts use online mode by default. Set `SPECZIP_CACHE` to a [complete SpecZip cache](../hs_compression.md) for offline LEAGLE or DSpark training. The direct CLI below also supports offline training. Keep separate cache directories for different targets, datasets, layer selections and compression formats.

## Step 1. Launch the target service

Start the extractor in the vLLM environment on a dedicated accelerator. The five auxiliary layers must be in the same order for extraction and training. The launcher appends the final layer as the teacher slot.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/launch_vllm.py train Qwen/Qwen3-4B \
  --target-layer-ids 1 9 17 25 33 --include-last-layer \
  --hidden-states-backend file --hidden-states-path ./output/extraction \
  --provenance-dir ./output/server \
  -- --port 8000
```

The target process and trainer need access to the same files. For separate hosts, see [multi-node training](multi_node_training.md).

## Step 2. Prepare data

Speculator training data must contain responses produced by the target model. You can create it with [Response Regeneration](response_regeneration.md) or supply on-policy data from your own generation pipeline.

Response Regeneration writes speculator-format rows containing `input_ids` and `loss_mask`, which `speculators prepare-data` can use directly:

```bash
# in speculators venv
speculators prepare-data \
  --model Qwen/Qwen3-4B \
  --data ./target_responses.jsonl \
  --output ./output/data \
  --max-samples 5000 \
  --seq-length 3072
```

If your generation pipeline saves natural-language conversations instead, use the running server's render endpoint to convert those responses into speculator format:

```bash
speculators prepare-data \
  --model Qwen/Qwen3-4B \
  --data ./on_policy_conversations.jsonl \
  --render-endpoint http://localhost:8000 \
  --output ./output/data \
  --max-samples 5000 \
  --seq-length 3072
```

The render endpoint applies the serving chat template, tokenizes each turn, and derives its loss mask. It does not generate responses or make a dataset on-policy, so the assistant responses must already come from the same target model and generation configuration used for training.

**Parameters explained:**

- `--model` - The target model you want to accelerate
- `--data` - On-policy target-model data, either natural-language `conversations` or speculator-format `input_ids` and `loss_mask`. Can be supplied multiple times to combine datasets.
- `--render-endpoint` - Target model's vLLM base URL; required only for natural-language conversations.
- `--output` - Where to save preprocessed data
- `--max-samples` - Limit samples (optional, good for testing/getting started)
- `--seq-length` - Maximum sequence length

**Expected output:**

```
output/data/
├── data-00000-of-00002.arrow    #  ⎤
├── data-00001-of-00002.arrow    #  | Processed dataset on disk
├── dataset_info.json            #  |
├── state.json                   #  ⎦
└── token_freq.pt                # Token frequencies for vocab mapping
```

See [prepare-data](../../cli/prepare_data.md) for filtering and tokenization options.

## Step 3. Precompute offline features

Skip this step for online or hybrid training. To produce compressed files directly, follow the [SpecZip workflow](../hs_compression.md). Set `SPECZIP_CODEC` on the example server and pass that codebook to `generate-offline-data --speczip-codec`. The commands below use ordinary files.

Use `speculators generate-offline-data` to pre-generate all hidden states before training starts:

```bash
# in speculators venv
speculators generate-offline-data \
  --preprocessed-data ./output/data \
  --endpoint http://localhost:8000/v1 \
  --output ./output/hidden_states \
  --max-samples 5000 \
  --concurrency 32 \
  --validate-outputs
```

**Key parameters:**

- `--preprocessed-data` - Path to prepared data from Step 2
- `--endpoint` - vLLM server URL
- `--output` - Where to save hidden states
- `--max-samples` - Number of samples to generate
- `--concurrency` - Parallel requests to vLLM during data generation
- `--validate-outputs` - Verify file integrity (recommended)

The output directory contains `hs_<index>.safetensors` files keyed by dataset row. Wait for extraction to finish before stopping the server for offline training. If preprocessing produces more than 5,000 rows, remove the extraction limit to cover the full dataset.

## Step 4. Train

In the training environment, choose one of the following draft configurations. The examples use Bash arrays so the data, feature layers and training budget stay aligned.

```bash
# LEAGLE
draft=(--speculator-type leagle --num-layers 1 --num-loops 1 --ttt-steps 7
       --full-attention-indices 0 --draft-vocab-size 151936)
run=leagle

# To train DSpark instead, use these two lines in place of the assignments above.
# draft=(--speculator-type dspark --num-layers 5 --block-size 7 --full-attention-indices 0 1 2 3 4)
# run=dspark
```

Select one mode from the table. Use a new checkpoint directory when changing training settings.

```bash
mode=(--on-missing raise)
# mode=(--on-missing generate --on-generate delete)
# mode=(--on-missing generate --on-generate cache)

CUDA_VISIBLE_DEVICES=1 python -m speculators.train \
  "${draft[@]}" "${mode[@]}" \
  --verifier-name-or-path Qwen/Qwen3-4B \
  --data-path ./output/data --save-path "./output/$run/checkpoints" \
  --hidden-states-backend file --hidden-states-path ./output/hidden_states \
  --vllm-endpoint http://localhost:8000/v1 \
  --target-layer-ids 1 9 17 25 33 --max-anchors 512 \
  --total-seq-len 3072 --epochs 5 --draft-attn-impl sdpa \
  --optimizer adamw --lr 6e-4 --loss-implementation legacy \
  --loss-fn '{"ce": 0.1, "tv": 0.9}'
```

If the target service has stopped, select an available training device, for example `CUDA_VISIBLE_DEVICES=0`. For distributed training, replace `python -m` with `torchrun --standalone --nproc_per_node 2 -m` and make two training devices visible. See the [training CLI](../../cli/train.md) for additional arguments.

## Step 5. Evaluate

Each run saves checkpoints under the configured `--save-path`. Evaluate `checkpoint_best` and compare numbered checkpoints on the same held-out prompts. Validation loss and measured acceptance length can rank checkpoints differently.

Keep `train_command.txt`, `speculators.patch`, `eval_command.txt` and the server provenance alongside the run. Include `vllm_command.txt`, `vllm.patch`, `checkpoint_sha256.txt` and, for evaluation servers, `drafter_checkpoint_sha256.txt` when sharing results.

- [LEAGLE training and offline verification](../algorithms/leagle.md)
- [DSpark training](../algorithms/dspark.md) and [DSpark serving](serve_vllm.md)
- [Evaluation examples](evaluating_performance.md)

## Estimating disk space requirements

Multiply the number of stored tokens by the number of layer slots, hidden width and bytes per element. For Qwen3-4B, five feature layers plus the teacher use `6 × 2560 × 2 = 30,720` bytes per token in BF16. A 3,072-token row therefore needs 90 MiB for raw hidden states. Add token IDs, metadata and filesystem overhead. Estimate using actual row lengths before provisioning storage.

## Troubleshooting

- For training OOMs, reduce `--total-seq-len` or `--max-anchors`, or enable `--activation-checkpointing`.
- For low utilization, [profile the data path](runtime_optimization.md) and check extraction latency, disk throughput and worker availability.
- For invalid cache rows, check the dataset indices and target layer order. The [offline generation command](../../cli/data_generation_offline.md) can validate existing outputs.
