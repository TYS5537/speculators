# Serve DSpark with vLLM

Use a vLLM build that supports the `dspark` speculative method, the target model, and the draft checkpoint format. Match the target to the checkpoint used at training time. The [LEAGLE offline evaluator](../algorithms/leagle.md#offline-acceptance-length-evaluation) runs separately from vLLM.

## Launch a DSpark server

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
