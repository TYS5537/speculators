# Optional Ascend C loss for LEAGLE

The masked loss can read selected teacher probabilities directly on compatible Ascend A2 and A3 devices. Forward saves two bits per vocabulary entry to record which probability was smaller and whether they tied. Backward uses these comparisons and a saved sum, so it can skip reading the teacher cache again. CANN still runs the output projection, softmax, log-softmax and hidden-state gradient matrix multiply.

Only the A3 `Ascend910_9372` has been tested on hardware. The same `dav-2201` build can run on devices that report architecture 2201. When the runtime omits the architecture, the trainer checks for an A2 name such as `Ascend910B1` or an A3 name such as `Ascend910_9382`. The older `Ascend910B` alone does not qualify.

The runtime must report a positive vector core count. When available, the trainer also checks BF16 support and at least 192 KiB of unified buffer per core, the local memory used by the kernel. Each launch uses at most one core per selected position and never more than the current device reports.

Use an editable checkout on the training host. After sourcing the CANN 9.2 environment, build the library once from the repository root and run the device tests. Rebuild if upgrading from the fixed-vocabulary implementation. The loader checks the new entry points before any launch.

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

The switch defaults to off. Set it again when resuming. Look for `Using the LEAGLE Ascend C loss` in the trainer's INFO log on first use. Each eligible chunk needs BF16 NPU autocast, both CE and TV, and fully cached teacher rows with an index plan. The kernel supports first-order gradients. The order of FP32 additions can cause small differences from the eager gradient.

## Runtime shapes

One build accepts a frozen BF16 projection `[V, H]`, hidden states `[1, N, H]`, FP32 teacher probabilities `[1, C, V]`, int64 teacher labels `[1, C]` and int64 slots `[N]`. These tensors must be contiguous on the current NPU. The vocabulary, hidden width and number of selected positions can change between calls. The 512 anchors in the example are a training setting. The trainer still controls chunking and memory use.

Each of the two masks uses `32 * ceil(V / 256)` bytes per selected position. Partial tiles are padded only in local memory. The kernel reads and writes the exact row length in device memory. Vocabulary IDs travel through FP32 metadata, so the fast path accepts up to 2^24 vocabulary entries. The row counts N and C must be positive and fit in signed 32-bit launch arguments. Device memory and the projection and normalization operators impose their own limits.

Incompatible hardware, partial cache plans, block prediction, candidate heads and unsupported shapes keep the existing loss. On a compatible device, a missing or incompatible library raises an error when an eligible chunk first runs. To compare runs, change only `LEAGLE_ASCEND_VECTOR_LOSS` and use separate output directories.
