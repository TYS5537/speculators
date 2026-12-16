# DSpark training on Qwen3-4B

Run these scripts from the repository root with the prepared Open-PerfectBlend 700K Arrow dataset. Edit the configuration at the top of each script. Match the verifier checkpoint, layer IDs, port and dataset tokenization on both sides.

## Shared filesystem

Start the extractor in its own terminal and wait for the readiness message.

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
```

The server uses NPUs 0 and 1, port 8001, and layers 1, 9, 17, 25 and 33. The launcher appends the final teacher layer and records server provenance. Run the trainer from another terminal.

```bash
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

The trainer uses NPUs 2 through 7. Keep the worker count equal to the number of training devices. It prints the PID and log path for the background job. Inspect the log to verify startup. Choose a new output directory for each run.

This recipe uses five full-attention draft layers, a seven-token block, up to 512 anchors, a rank-256 Markov head and a confidence head. It trains for ten epochs with AdamW, a cosine schedule, 4% warmup and CE/TV weights of 0.1/0.9. Newly generated HS files are deleted after use. The [HS compression plan](../../../docs/user_guide/hs_compression.md) describes how to compare persistent caches across LEAGLE and DSpark.

## Optional HTTP transport

For hosts without shared storage, use the same checkpoint on both hosts. Set SPECULATORS_HS_HTTP_TOKEN to the same private value of at least 32 characters in both environments. On a trusted network, configure the bind address in server_http.sh and run it instead of server.sh.

```bash
bash examples/train/qwen3_4b_bestarch/server_http.sh
```

Set VLLM_ENDPOINT in train_dspark.sh to the target host's /v1 URL on port 8001 and add the following options to the training command. Replace TARGET with the target host name. The HS service listens on a separate port.

```bash
--hidden-states-backend http \
--hs-http-endpoints http://TARGET:8002 \
--hidden-states-path "$OUTPUT_DIR/hs_downloads"
```

Keep the online lifecycle with --on-generate delete for HTTP. The file backend supports persistent cache experiments.
