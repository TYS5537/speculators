# Qwen3-4B DSpark block-7 to block-15 finetuning

`server.sh` starts hidden-state extraction on NPUs 0–1 (DP=2, port 8001);
`train_dspark.sh` starts six training workers on NPUs 2–7 after the server is
ready. Both resolve this checkout and set its `src` and `hs_connectors/src` paths.

The scripts use these locations:

- Target: `../../Qwen3-4B`.
- Prepared data: `../../datasets/open_perfectblend_qwen3_4b_700k`.
- Initial draft: `/mnt/s00969542/Dspark_next/speculators/output/dspark_qwen3_4b_perfectblend_ascend_dspark_wholevocab/checkpoints/4`.
- New run: `./output/qwen3_4b_dspark_bs15_2stage`, with run name `dspark_bs15_2stage`.
- Server provenance: the new run's `server/<timestamp>_<pid>` directory.

Run from this checkout:

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
# In another terminal after the target is ready:
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

Set `DRAFT_MODEL` in the environment to use a different compatible checkpoint,
or edit the literal paths in the scripts. The checkpoint must contain trained
weights and its Speculators-format `config.json`; a config-only directory
initializes random draft weights instead. Its saved verifier path must be
accessible on the training machine and correspond to the same target model.

The launcher uses `--from-pretrained`, `--block-size 15` and
`--no-resume-from-checkpoint`: learned weights initialize a new run, while the
optimizer, scheduler and training progress start fresh. The source checkpoint
is not modified. Decoder layers, attention types, vocabulary, target feature
layers, Markov head and confidence head are inherited from the checkpoint.
The `NUM_LAYERS` / `FULL_ATTENTION_INDICES` variables apply only when editing
`DRAFT_MODEL` to an empty string for a from-scratch run. Ensure the checkpoint's
target feature layers match the server's 1, 9, 17, 25, 33.

Training uses block size 15, 512 anchors, sequence length 3072, five epochs,
seed 42, AdamW LR 6e-4, weight decay 0, cosine scheduling with 4% warmup, and
CE/TV weights 0.1/0.9. The existing `TV = 0.5 * L1` implementation and legacy
position-decay gamma 15 are unchanged. LR and epoch count come from the script,
not the source run's optimizer or scheduler.

The training entrypoint explicitly loads pretrained weights as FP32, including
BF16 checkpoints. Trainable parameters and their gradients remain FP32, and new
AdamW moment buffers are FP32. Forward computation continues to use BF16
autocast (`--hidden-states-dtype bfloat16`), matching from-scratch training.
This prevents checkpoint storage dtype from silently changing training update
precision. Generic inference loading is unchanged. Checkpoints may still be
saved in BF16; the training loader promotes them back to FP32 on the next run.

Decoder activation checkpointing is off and `LOSS_CHUNK_SIZE` defaults to 0,
which selects the dense head/loss path without head/loss recomputation. FSDP
remains disabled. FP32 training uses more memory than BF16 parameters and
optimizer buffers; the dense full-vocabulary run must be checked on the target
NPUs, including after the first optimizer step. To reduce the head/loss peak,
set e.g. `LOSS_CHUNK_SIZE=512 bash examples/train/qwen3_4b_bestarch/train_dspark.sh`.
At block size 15 this processes 510 positions per complete-block chunk, with
recomputation during backward. Decoder checkpointing stays off independently.
The general CLI chunk default is still 128, so explicitly pass 0 to disable it.

Existing checkpoint/PID directories are refused; use another output directory
for a new run. The script starts training with `nohup` and prints its PID and
log. Stopping training does not stop the separately running target server.
For later resume, use the saved `run.yaml`, point `--from-pretrained` at one of
the new bs15 checkpoint directories, enable `--resume-from-checkpoint`, and keep
the original save path. The launcher itself refuses existing output directories.

The server always records provenance alongside the new run. Publish those files
with training and evaluation provenance. Check `run.yaml`, `train_command.txt`
and the FP32 loading message in the training log to confirm the run settings.
