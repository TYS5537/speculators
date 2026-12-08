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

The script enables decoder activation checkpointing and defaults `LOSS_CHUNK_SIZE` to 512 draft positions. Draft/teacher vocabulary projections, the Markov head and the CE/TV objective run in complete-block chunks, with checkpointed intermediates recomputed during backward. The confidence head and its BCE reduction remain outside these chunks. At block size 15, the effective chunk is 510 positions (34 blocks); positive values below 15 still process one complete block. With 512 anchors, this uses 16 chunks per forward instead of the 64 chunks required by a budget of 128, reducing small-chunk overhead while increasing each chunk's temporary memory. The general CLI default remains 128. This preserves the TV term, CE/TV weights 0.1/0.9, all 512 anchors, sequence length 3072 and the existing position-decay gamma. Recomputing intermediates trades additional compute for lower peak activation memory; FSDP remains disabled.

Override the chunk budget without editing the script, for example `LOSS_CHUNK_SIZE=128 bash examples/train/qwen3_4b_bestarch/train_dspark.sh` for the previous lower-memory budget. Set `LOSS_CHUNK_SIZE=0` only to diagnose or compare the dense head/loss path; it can require substantially more memory. Decoder checkpointing remains enabled independently.

The server records provenance under `output/qwen3_4b_dspark_bs15/server/<timestamp>_<pid>`, alongside the training outputs. Publish those files with training and evaluation provenance. Check the resolved `run.yaml` and `train_command.txt` in the checkpoint directory to confirm the runtime settings used for a run.

## Finetune block-7 weights at block size 15

Set a new `OUTPUT_DIR` in `train_dspark.sh`, then initialize from a compatible
Speculators-format DSpark checkpoint (a directory containing `config.json` and
trained weights, or a Hugging Face model ID):

```bash
DRAFT_MODEL=/path/to/dspark_bs7 bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

This uses `--from-pretrained`, `--block-size 15` and
`--no-resume-from-checkpoint`. All learned weights are loaded; block size changes
only the training blocks and attention masks. Optimizer, scheduler and training
progress start fresh. The source checkpoint is not modified. The script inherits
the decoder, target feature layers, Markov head and confidence head from the
checkpoint instead of passing conflicting architecture flags. Use a checkpoint
for the same target model and feature layers as `server.sh`, and ensure the
verifier path saved in its config is accessible on the training machine.
A directory with only `config.json` initializes random draft weights instead.

The existing legacy recipe keeps `TV = 0.5 * L1`, CE/TV weights 0.1/0.9 and
position-decay gamma 15. To preserve the source run's positional weighting,
explicitly pass its `--dflash-decay-gamma` when using the CLI; this setting is
independent of the model weights. LR and epoch count remain the script's configured
values and are not restored from the source checkpoint.

Changing block size is permitted only for weights-only finetuning. Other explicit
architecture changes still fail. To resume the resulting bs15 run later, use its
saved `run.yaml` with `--from-pretrained` pointing to one of its bs15 checkpoint
directories, `--resume-from-checkpoint` and the original save path. The launcher
itself continues to refuse existing output directories.
