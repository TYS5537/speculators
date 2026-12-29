# Optional Ascend C loss for LEAGLE

The masked loss can read selected teacher probabilities directly on compatible Ascend A2 and A3 devices. Forward saves two bits per vocabulary entry to record which probability was smaller and whether they tied. Backward uses these comparisons and a saved sum, so it can skip reading the teacher cache again. CANN runs the projections, softmax, log-softmax and gradient matrix multiplications.

Only the A3 `Ascend910_9372` has been tested on hardware. The same `dav-2201` build can run on devices that report architecture 2201. When the runtime omits the architecture, the trainer checks for an A2 name such as `Ascend910B1` or an A3 name such as `Ascend910_9382`. The older `Ascend910B` alone does not qualify.

The runtime must report a positive vector core count. When available, the trainer also checks BF16 support and at least 192 KiB of unified buffer per core, the local memory used by the kernel. Each launch uses at most one core per selected position and never more than the current device reports.

## Enable the loss

Source the CANN 9.2 environment on the training host. Start the paired server as usual. For the default Qwen3-4B recipe, set the switch in the training environment only.

```bash
LEAGLE_ASCEND_VECTOR_LOSS=1 bash examples/train/leagle_qwen3_4b_700k/train.sh
```

The first eligible training chunk builds the library automatically. Set `ASCEND_HOME_PATH` and make sure Bash, `sha256sum` and `bisheng` are on `PATH` for the first build. To check the kernel before launching training, run the device tests in the same environment. Check the skip summary to confirm that the NPU tests ran.

```bash
LEAGLE_ASCEND_VECTOR_LOSS=1 python -m pytest -q -rs tests/unit/models/test_leagle_ascend_loss.py
```

The switch defaults to off. Set it again when resuming. Look for `Using the LEAGLE Ascend C loss` in the trainer's INFO log on first use. Each eligible chunk needs BF16 NPU autocast, both CE and TV, loss chunk checkpointing and fully cached teacher rows with an index plan. The kernel supports first-order gradients. The order of FP32 additions can cause small differences from the eager gradient.

## Build cache

The trainer caches validated libraries under `$XDG_CACHE_HOME/speculators/leagle/` (default `~/.cache/speculators/leagle/`). Ranks sharing the same cache use a file lock and build once per key. Each host with its own cache builds independently. Subsequent runs reuse the binary without invoking the compiler. Changing `stream.asc`, `layout.h`, `build.sh`, the host architecture or the resolved CANN path or version metadata selects a new cache entry on the next run.

On a cache miss the loader also checks for a manually built `leagle_vector.so` beside `build.sh`. Run `bash src/speculators/models/leagle/ascend/build.sh` to produce one for compatible hosts. Only use trusted binaries. The loader checks a fingerprint of the source files and available CANN version files, the entry points, build constants and mask layout. Libraries built before the fingerprint was added need a one-time rebuild.

## Runtime shapes

Both paths use hidden states `[1, N, H]`, FP32 teacher probabilities `[1, C, V]`, int64 teacher labels `[1, C]` and int64 slots `[N]`. Inputs must be contiguous on the current NPU. The kernel reads the three teacher lookup buffers directly. They must also have dense ND or NCHW device storage. If their physical format cannot be verified, the worker uses the ordinary loss. Vocabulary size, hidden width and the number of selected rows come from each chunk.

- The dense path takes a frozen BF16 weight `[V, H]` and returns the hidden-state gradient.
- The low-rank main head (`candidate_head=true`, `candidate_rerank=false`) takes FP32 or BF16 weights `[R, H]` and `[V, R]` under BF16 autocast. The rank must be between 1 and `min(H, V)`. The first linear stays in PyTorch autograd. The loss saves its BF16 output `[1, N, R]` and replays just the vocabulary projection and normalization during backward. The same logits gradient drives both the reduced activation gradient and the vocabulary weight gradient. Autograd then computes the input and down-projection weight gradients. A trainable FP32 leaf up-projection shares a differentiable BF16 cast across chunks of this forward when autocast caching is enabled.

Use the same opt-in switch for either head. The low-rank path reuses the existing packed library and its ABI. Changing the rank requires no new Ascend C build. The new Qwen3-4B training example defaults to rank 320 and allows up to 3,072 anchors. Actual supervised row counts vary by step.

Each of the two masks uses `32 * ceil(V / 256)` bytes per selected position. Partial tiles are padded only in local memory. The kernel reads and writes the exact row length in device memory. Vocabulary IDs travel through FP32 metadata, so the fast path accepts up to 2^24 vocabulary entries. The row counts N and C must be positive and fit in signed 32-bit launch arguments. Device memory and the projection and normalization operators impose their own limits.

Incompatible hardware, partial cache plans, block prediction, auxiliary candidate distillation, shared FP32 normalization and unsupported shapes keep the existing loss without compiling. If an eligible chunk needs a build and it fails, training stops with an error. Fix the build environment or set `LEAGLE_ASCEND_VECTOR_LOSS=0` to use the original loss. To compare runs, change only this switch and use separate output directories.
