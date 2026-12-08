# Qwen3-4B DSpark block size 15

`server.sh` starts hidden-state extraction on NPUs 0–1 (DP=2, port 8001); `train_dspark.sh` starts six training workers on NPUs 2–7 after the server is ready. Both resolve this checkout and set its `src` and `hs_connectors/src` paths.

Edit the literal model, data, output and device settings in the scripts. Run:

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
# In another terminal after the target is ready:
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

The trainer uses block size 15, 512 anchors, five full-attention layers, SDPA, a rank-256 Markov head and a confidence head. Training uses sequence length 3072, ten epochs, seed 42, AdamW LR 6e-4, weight decay 0, cosine scheduling with 4% warmup, and CE/TV weights 0.1/0.9. Target feature layers are 1, 9, 17, 25, 33.

Outputs are isolated under `output/qwen3_4b_bestarch/dspark_bs15`. Existing checkpoint/PID directories are refused; change the output directory for a new run. The script starts training with `nohup` and prints the PID and log. Check that log for successful startup. Stopping training does not stop the separately running target server.

The server records provenance in the path it prints. Publish those files with training and evaluation provenance. The default trainer does not explicitly enable FSDP sharding or activation checkpointing; validate memory on the actual training hardware.
