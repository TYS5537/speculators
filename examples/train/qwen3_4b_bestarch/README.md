# Qwen3-4B DSpark block size 15

`server.sh` starts hidden-state extraction on NPUs 0–1 (DP=2, port 8001); `train_dspark.sh` starts six training workers on NPUs 2–7 after the server is ready. Both resolve this checkout and set its `src` and `hs_connectors/src` paths.

Edit the literal model, data, output and device settings in the scripts. Run:

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
# In another terminal after the target is ready:
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

The trainer uses block size 15, 512 anchors, five full-attention layers, SDPA, a rank-256 Markov head and a confidence head. Training uses sequence length 3072, five epochs, seed 42, AdamW LR 6e-4, weight decay 0, cosine scheduling with 4% warmup, and CE/TV weights 0.1/0.9. Target feature layers are 1, 9, 17, 25, 33.

Outputs are isolated under `output/qwen3_4b_dspark_bs15`. Existing checkpoint/PID directories are refused; change the output directory for a new run. The script starts training with `nohup` and prints the PID and log. Check that log for successful startup. Stopping training does not stop the separately running target server.

The script enables decoder activation checkpointing and defaults `LOSS_CHUNK_SIZE` to 128 draft positions. Draft/teacher vocabulary projections, the Markov head and the CE/TV objective run in complete-block chunks, with checkpointed intermediates recomputed during backward. The confidence head and its BCE reduction remain outside these chunks. At block size 15, the effective chunk is 120 positions (eight blocks); positive values below 15 still process one complete block. This preserves the TV term, CE/TV weights 0.1/0.9, all 512 anchors, sequence length 3072 and the existing position-decay gamma. Recomputing intermediates trades additional compute for lower peak activation memory; FSDP remains disabled.

Override the chunk budget without editing the script, for example `LOSS_CHUNK_SIZE=64 bash examples/train/qwen3_4b_bestarch/train_dspark.sh`. Set `LOSS_CHUNK_SIZE=0` only to diagnose or compare the dense head/loss path; it can require substantially more memory. Decoder checkpointing remains enabled independently.

The server records provenance under `output/qwen3_4b_dspark_bs15/server/<timestamp>_<pid>`, alongside the training outputs. Publish those files with training and evaluation provenance. Check the resolved `run.yaml` and `train_command.txt` in the checkpoint directory to confirm the runtime settings used for a run.
