# Serve DSpark with vLLM

Use a vLLM build that supports the `dspark` speculative method, the target model, and the draft checkpoint format. Match the target to the checkpoint used at training time. The [LEAGLE offline evaluator](../algorithms/leagle.md#offline-acceptance-length-evaluation) runs separately from vLLM.

## Launch a DSpark server

For the Qwen3-4B DSpark training example, run this command from the repository root. Set `RUN` to the `OUTPUT_DIR` used for training. For a local DSpark checkpoint, the launcher reads `speculators_model_type` and the first proposal method's `speculative_tokens` from `config.json`. It passes them to vLLM and saves the serving command and checkpoint hashes in the run directory. Use `--spec-tokens` to request fewer tokens.

```bash
RUN=./output/dspark_sz16
python scripts/launch_vllm.py eval ../../Qwen3-4B \
  --spec-model "$RUN/checkpoints/checkpoint_best" \
  --provenance-dir "$RUN/serve"
```

The [SpecZip training backend](../hs_compression.md) decodes the auxiliary states before the draft's input projection. Serving uses the original target layers in the order stored in the checkpoint. The inference process needs the matched target and draft weights. It can run without the training cache, codebook, or SpecZip connector. Keep the training provenance for reproducibility.

### Using the vLLM CLI directly

For a Qwen3-4B draft trained with a seven-position block and sampling from the anchor, supply the target and draft checkpoint explicitly.

```bash
vllm serve Qwen/Qwen3-4B \
  --speculative-config '{
    "model": "./output/dspark/checkpoints/checkpoint_best",
    "num_speculative_tokens": 7,
    "method": "dspark"
  }'
```

Choose a proposal count within the checkpoint's available slots. After startup, check the server logs for the selected method and [measure acceptance and throughput](evaluating_performance.md). Record both checkpoints, the vLLM build, launch command and sampling settings with every benchmark.
