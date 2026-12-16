# Optional Ascend C loss for Qwen3-4B

On Ascend A3, the masked loss can read selected teacher probabilities directly. Forward saves two bits per vocabulary entry to record which probability was smaller and whether they tied. Backward uses these comparisons and a saved sum, so it can skip reading the teacher cache again. CANN still runs the output projection, softmax, log-softmax and hidden-state gradient matrix multiply.

Use an editable checkout on the training host. After sourcing the CANN 9.2 environment, build the library once from the repository root and run the device tests.

```bash
bash src/speculators/models/leagle/ascend/build.sh
LEAGLE_ASCEND_VECTOR_LOSS=1 python -m pytest -q tests/unit/models/test_leagle_ascend_loss.py
```

For a fresh run, start the paired server as usual. Set the switch in the training environment only.

```bash
LEAGLE_ASCEND_VECTOR_LOSS=1 TTT_STEPS=15 MAX_ANCHORS=512 LEAGLE_BLOCK_SIZE=1 \
    LEAGLE_CHECKPOINT_LOSS_CHUNKS=1 LOSS_IMPLEMENTATION=eager \
    bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The switch defaults to off. Set it again when resuming. Look for `Using the LEAGLE Ascend C loss` in the trainer's INFO log on first use. Each eligible chunk needs BF16 NPU autocast, a frozen BF16 head of shape `[151936, 2560]`, both CE and TV, and fully cached teacher rows with an index plan. The kernel handles 1–512 selected positions in one packed sequence. It supports first-order gradients. The order of FP32 additions can cause small differences from the eager gradient.

Other devices, partial cache plans, block prediction, candidate heads and unsupported shapes keep the existing loss. On a matching A3 setup, a missing or incompatible library raises an error. To compare runs, change only `LEAGLE_ASCEND_VECTOR_LOSS` and use separate output directories.
