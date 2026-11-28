# DSV4-Flash Target / BF16 Hidden States Integration (Experimental)

This integration connects a DSV4 target to the dense DSpark/MMuse drafter's
training pipeline. **It does not switch to the official MoE/mHC drafter or change
Qwen's default computation path.** It provides training/hidden-state (HS)
interfaces and an experimental offline acceptance-length backend for A3 hardware
testing, not validated end-to-end support.

The current `dspark_dsv4_flash_bf16_trainer.sh` recipe selects `mmuse`, including
its optional convolution, Selector, and Correction modules. Its historical script
name is retained for compatibility; new checkpoints identify `mmuse` and
`MMuseDraftModel`. The HS/data manifest filenames (`dspark_dsv4_hs.json` and
`dspark_dsv4_data.json`) are protocol compatibility names, not model identities.

New runs default to `output/mmuse_dsv4_flash_bestArch_lr4.5e-5`. The offline eval
script defaults to that run's `checkpoints/9/` (the tenth epoch); set `DRAFT_MODEL`
for a different epoch or `checkpoint_best`. Existing directories are not renamed:
set `OUTPUT_DIR` to the old run directory when resuming, and `DRAFT_MODEL` to the
old checkpoint directory when evaluating. Evaluation output defaults to
`dsv4_offline_eval` or `dsv4_single_eval` for the single-request script.

## Implemented Features and Limitations

- A separate vLLM architecture plugin, enabled only by `--dsv4`;
  `--dsv4-bf16` remains a compatibility alias.
- Spaced layer selection, corrected teacher HS, and loading of frozen
  target embeddings, LM head, and final norm.
- Checkpoint structure and training IO checks, HS directory contract validation,
  and single-request, concurrent, or rank-pinned HS probes.
- Optional single-host DP2 or two-target-host DP4 for the training HS service,
  TP x local-DP device-count validation, and concurrent multi-request HS checks.
- Cache compatibility for the default V1 runner in vLLM 0.26.0 / Ascend 0.26.0rc1:
  native C4/C128/SWA grouping and sharing are preserved. HS gets its own cache
  group and physical tensor, included in the shared block pool's memory budget
  and capacity checks. `--dsv4` enables this automatically. Only cache planning
  and HS tensor binding change, not model structure, layer selection, or training
  computation. This fix does not cover forced `VLLM_USE_V2_MODEL_RUNNER=1` runs.
- A shared data entry point supporting DSV4's official server-side encoding,
  pre-tokenized inputs, and data provenance contracts.
- Teacher probability comparison tools; explicit checkpoint loading and automatic
  resume both validate the checkpoint's target identity.
- Short training, validation, save, and resume checks in isolated output
  directories. These do not replace A3 hardware testing.
- The supplied `corrGate=0`, Muon + linear schedule, base LR `4.5e-5`, and feature
  flags are preserved.
- Quantized target backbones are allowed and loaded by the inference backend;
  exported HS remain BF16.
- **No weight dequantizer/converter is provided, and quantized-target execution
  on A3 hardware has not been validated.**
- An opt-in `--target-backend dsv4-vllm` offline acceptance-length backend that
  recomputes the full prefix through the target service instead of using ordinary
  KV cache rollback on V4's compressed attention state. The single-host launcher
  defaults to block verification, with per-position reference verification
  available explicitly. **This has not been validated on A3 hardware and is not
  intended to measure online throughput or speedup.**
- Optional block-only target KV snapshots with accepted-tail replay, DP affinity
  and a bounded host-memory cache. Disabled by default; no compressor-state crop,
  draft checkpoint change or training change. Hardware validation is still needed.
- A single-command, single-host evaluation launcher that starts the local target,
  waits for readiness, runs evaluation, and cleans up its own child processes.
  It supports separate devices, or explicitly authorized device sharing with a
  target memory budget.
- Startup, HS export, teacher logits, and training convergence have not yet been
  validated on real A3 hardware.

After updating this compatibility patch, install the current checkout in the
**target's vLLM environment** (`pip install -e . --no-deps`) and restart the
service. Existing TP/DP and training launch arguments do not need to change for
this fix. The budget includes HS cache data; tensor alignment overhead retains
the backend's native handling. Explicit `--num-gpu-blocks-override` still uses
vLLM's forced-capacity semantics and may exceed physical device memory. Normally,
omit this debugging option and let memory profiling determine cache capacity.

## Training without a shared HS filesystem

Select `HS_BACKEND=file|http|mooncake` on the target and trainer wrappers.
The supplied wrappers now default to `http`; use `HS_BACKEND=file` for the
existing shared-filesystem path. The two remote backends change HS transport only:
the BF16 tensors, auxiliary layers, teacher slot, drafter, loss and optimizer
recipe are unchanged. They support single-host target DP1/DP2 and two-host target
DP4. They are training transports, not replacements for the block-eval connector.
The server defaults to `DSV4_EVAL=0 DSV4_BLOCK_VERIFY=0` for training.

Install both editable packages in **every target and trainer environment**:

```bash
pip install -e . --no-deps
pip install -e hs_connectors --no-deps
```

The trainer still needs its own accessible checkpoint/Arrow data. Only HS no
longer needs a shared mount. Checkpoint copies may use different host-local paths
but must preserve shard timestamps for the existing header/metadata fingerprint;
this is not a full tensor-content hash. Remote producer identities include actual
runtime quantization and are checked against the trainer's checkpoint, on every
DP producer for Mooncake, and per downloaded sample. Saved trainer identity and
resume checks remain strict; moving an existing trainer checkpoint is separate.

### HTTP: target-local files, trainer-local downloads

The saved recipe preserves target/sidecar `HS_PATH=/home/s00969542/DSV4F/tmp_hs`,
`.187:8001` for vLLM, and `.187:8002` for the sidecar. The trainer preserves its
legacy `HS_PATH=/mnt/nfs/dataset/tmp_hs` for file mode, but HTTP uses a separate
`HS_HTTP_LOCAL_PATH=/home/s00969542/DSV4F/tmp_hs_downloads` on the trainer host.
Both default directories must actually be local filesystems to remove shared HS IO.
Model and Arrow paths, external Arrow opt-in, recomputation, LR `4.5e-5`, and
the remaining experiment flags are retained. The output directory is
`./output/mmuse_dsv4_flash_bestArch_lr4.5e-5`.

Install the checkout on both hosts and set `DSV4_HS_HTTP_TOKEN` on the HTTP
sidecar and trainer hosts to the same deployment secret (at least 32 random
characters). Start the target server first, followed by the sidecar and trainer.

```bash
# Target .187, terminal 1; wait for readiness.
bash examples/train/dspark_dsv4_flash_bf16_server.sh
# Target .187, terminal 2; CPU-only sidecar in training mode.
bash examples/train/dspark_dsv4_hs_http_server.sh
# Separate trainer host.
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

Set `HS_HTTP_TRAINING=0` explicitly when running an evaluation sidecar.

Use local SSD directories on both machines. Serving files that remain on NFS
does **not** remove the target's NFS bottleneck. Sidecar snapshots above 8 MiB
spill into `TMPDIR`, so it must also be local. No NPU is needed by the sidecar.

On target `.187`, start the ordinary training HS service:

```bash
export HS_BACKEND=http DSV4_EVAL=0 TARGET_MASTER_IP=80.48.17.187
export HS_PATH=/local-ssd/dsv4-hs/run-001
export PROVENANCE_DIR=./output/dsv4-http-run-001/target
bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

In a second target shell, after the target has created its HS manifest:

```bash
read -rsp 'Private HS token (32+ random characters): ' DSV4_HS_HTTP_TOKEN; echo
export DSV4_HS_HTTP_TOKEN
export HS_HTTP_TRAINING=1 HS_HTTP_HOST=80.48.17.187
export HS_PATH=/local-ssd/dsv4-hs/run-001
export TMPDIR=/local-ssd/tmp  # Create this local directory beforehand.
bash examples/train/dspark_dsv4_hs_http_server.sh
```

On the separate trainer:

```bash
read -rsp 'Same private HS token: ' DSV4_HS_HTTP_TOKEN; echo
export DSV4_HS_HTTP_TOKEN
export HS_BACKEND=http TARGET_MASTER_IP=80.48.17.187
export HS_HTTP_ENDPOINTS='http://80.48.17.187:8002'
export HS_HTTP_LOCAL_PATH=/local-ssd/dsv4-hs-downloads/run-001
export OUTPUT_DIR=./output/dsv4-http-run-001
# Keep MODEL, DATA_PATH and DSV4_EXTERNAL_ARROW appropriate for your existing data.
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

For DP4, retain the existing two-target setup (`TARGET_MASTER_IP=.186`,
`TARGET_WORKER_IP=.187`, `DP_SIZE=4`, start ranks `0` and `2`). Set
`HS_BACKEND=http DSV4_EVAL=0` on **both**, and start a training sidecar on each
host with its own local HS directory. The headless host no longer waits for a
shared manifest in HTTP mode. On the trainer set:

```bash
export TARGET_MASTER_IP=80.48.17.186
export HS_HTTP_ENDPOINTS='http://80.48.17.186:8002 http://80.48.17.187:8002'
```

Authenticated ownership probes locate the returned artifact without downloading
from the wrong host. Every endpoint must be reachable and have the same target
identity. Only `hstrain-` nonces created by the trainer are readable/deletable;
ordinary training caches and evaluation files are not exposed. Proxy forwarding
and redirects are disabled, but plain HTTP still needs a trusted LAN/VPN or TLS
proxy. Do not expose the sidecar to the public Internet or put tokens in argv.

### Mooncake HS connector: memory-store TCP or host RDMA

Install a compatible **non-CUDA or Ascend** Mooncake build on all participating
hosts. Do not install a CUDA wheel on A3. The current connector uses the Store
Python APIs `setup`, `put_tensor`, `get_tensor`, `put`, `get`, `batch_remove`, and
`close`. See the [official installation guide](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/getting_started/quick-start.md)
and [Store API](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/api-reference/python/mooncake-store.md).
Package/CANN compatibility and RDMA connectivity require validation in your image.

First start a reachable `mooncake_master` (default RPC port 50051) on `.187`.
Keep it running. No HTTP HS sidecar is used in this mode. On the target:

```bash
export HS_BACKEND=mooncake DSV4_EVAL=0 TARGET_MASTER_IP=80.48.17.187
export MOONCAKE_MASTER=80.48.17.187:50051
export MOONCAKE_NAMESPACE=dsv4-run-20261009-001  # Fresh for each target launch.
export MOONCAKE_PROTOCOL=tcp
export PROVENANCE_DIR=./output/dsv4-mooncake-run-001/target
bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

On the trainer:

```bash
export HS_BACKEND=mooncake TARGET_MASTER_IP=80.48.17.187 TARGET_DP_SIZE=2
export MOONCAKE_MASTER=80.48.17.187:50051
export MOONCAKE_NAMESPACE=dsv4-run-20261009-001
export MOONCAKE_LOCAL_HOSTNAME='<trainer-private-IP>'
export MOONCAKE_PROTOCOL=tcp
export OUTPUT_DIR=./output/dsv4-mooncake-run-001
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

For two-host DP4, use the existing start-rank `0`/`2` target commands with
`HS_BACKEND=mooncake`, the **same** master and namespace on both hosts, and
`TARGET_DP_SIZE=4` on the trainer. Each TP0 producer publishes its own contract
into the store; there is no shared manifest file or HS file. `HS_PATH` is unused
by this transport. Local model files and provenance artifacts are still used.

Once TCP works, set `MOONCAKE_PROTOCOL=rdma` on every host. Set
`MOONCAKE_DEVICE_NAME` to the host's verbs/RDMA device name(s) if required; an
empty value delegates NIC selection to Mooncake. `enp48s3u1u1` is the socket NIC,
not proof of an RDMA device. Allow traffic between the master and every store
client, including dynamic transfer ports. Use a trusted isolated network: this
adapter does not add store authentication. This is **NPU-to-host copy plus host
TCP/RDMA**, not NPU-direct/HCCS transfer; HCCL settings are independent.

### Capacity, failure handling, and validation

The HTTP wrapper defaults to `NUM_WORKERS=2 PREFETCH_FACTOR=2` per trainer rank;
Mooncake defaults remain 1/2 and file defaults remain 12/4. At 16 DDP ranks,
HTTP has up to 32 synchronous HS tasks and 64 prefetched batch tasks per active
loader. Prefetching increases queue depth, not simultaneous requests per worker.
Persistent training and validation workers can retain 64 HTTP clients (32 for
Mooncake) once both loaders have started; idle workers do not keep issuing
requests. Preflight also uses transient clients. Mooncake
defaults are 4 GiB global + 0.5 GiB staging **per
target TP0 client**, and 0.25 + 0.25 GiB **per trainer worker**. They are host RAM
budgets. Override `MOONCAKE_GLOBAL_SEGMENT_GIB` / `MOONCAKE_LOCAL_BUFFER_GIB`
per host as needed; 3072 tokens x 6 slots x 4096 BF16 values is about 144 MiB
per HS sample before token metadata. Begin with low concurrency, then measure
`fetch_ms` (enable sampled timings with `--profile-freq 100`), RAM/store pressure
and target throughput before increasing workers. For the request/download/load
breakdown, see [runtime profiling](runtime_optimization.md).
Increase both timeouts and capacity only with evidence, not to hide a stopped server.

Remote training requires `--on-missing generate --on-generate delete`; persistent
index caches are deliberately unsupported. Completed aligned samples are removed
after consumption. Failed transfers/validation stop the run and retain the
source for diagnosis instead of silently dropping a row. HTTP integrity retries
download the same artifact with pinned checksum; inference itself is not retried
under the same nonce. Timeouts or crashes can leave orphan files/store objects;
use a fresh run directory/namespace, diagnose first, and clean only that run's
artifacts after all its processes stop. Never wipe a shared store indiscriminately.

These paths have local protocol/wiring tests, not an A3 end-to-end or throughput
certification. Start with an isolated short training smoke test and compare HS
alignment/shape before launching a long job. Keep target/training provenance
artifacts together when moving results between hosts.

## Weights: `torch_dtype=bf16` Does Not Mean All Weights Are BF16

Use matching checkpoints, responses, token data, and HS for Preview or 0731.
Do not mix HS across versions or quantization schemes, or reuse Qwen caches.

The official Preview `deepseek-ai/DeepSeek-V4-Flash` release uses mixed FP4 + FP8
weights. Its configuration includes `torch_dtype=bfloat16`, `expert_dtype=fp4`,
and FP8 quantization settings. Converting the entire checkpoint to BF16 is no
longer required here: a compatible inference backend handles quantized target
computation. `--dtype bfloat16` controls the runtime/HS path; it does not
automatically convert FP4/FP8 weights on disk into an all-BF16 checkpoint.
[Official Preview configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json)

The trainer reads and freezes only the target's embeddings, LM head, and final
norm. These three modules must contain directly loadable, unquantized
floating-point weights. If they are quantized, loading fails explicitly and
their weights and scales must be handled separately. This patch does not include
a converter for those modules. Removing quantization metadata is not a valid
way to pass the checks.

The vllm-ascend `0.26.0rc1` A3 documentation includes a deployment example for a
Preview-derived W8A8 checkpoint. This does not establish that the original
official FP4/FP8 weights load directly on A3; backend support and hardware
validation are still required. The backend rejects unsupported quantization
formats. This patch does not add hardware operator support.
[A3 deployment tutorial](https://docs.vllm.ai/projects/ascend/en/v0.26.0rc1/tutorials/models/DeepSeek-V4-Flash.html)

```bash
python scripts/check_dsv4_checkpoint.py /shared/models/dsv4-flash-target
```

The checker reads safetensors headers without loading the whole model. It checks:

- Flash geometry: 43 layers, hidden size 4096, four HC streams, vocabulary 129280.
- Shard indices, tensor header structure, and the exact keys and shapes of the
  target embeddings, LM head, and final norm.
- Unquantized floating-point IO weights for training; quantized backbone weights
  and scales are allowed.

**Passing does not establish quantization-backend support, correct scale usage,
complete model weights, or working A3 operators.** Full loading and numerical
comparison are still required. To audit an all-BF16 checkpoint explicitly, use
`python scripts/check_dsv4_bf16.py /path/to/bf16-checkpoint`; that stricter check
is not a prerequisite for serving or training. If converting weights separately,
keep the original checkpoint, write to a new directory, and record the source
revision and tool versions. Dequantization cannot recover precision already lost
during quantization.

## Hidden-State Contract

The training option `--target-layer-ids 1 11 21 30 40` uses **HS slot indices**,
corresponding to outputs of zero-based decoder blocks `[0, 10, 20, 29, 39]`, not
the decoder block indices themselves. This is the selection used for the current
spread-layer experiment, not an officially recommended optimal combination.

At each selected intermediate layer, the four residual streams are averaged
over the HC dimension, producing `[tokens, 4096]`. Slot 43 is appended separately
for the teacher:

```text
Intermediate four-stream residuals -> mean(HC) -> 5 drafter input slots
Final four-stream residuals        -> hc_head -> slot 6 (before final norm)
                                                    |
                                      trainer: frozen norm -> frozen lm_head
```

Do not use the final four-stream mean as the teacher. Native Ascend auxiliary
outputs are means, while the actual target output also passes through `hc_head`.
The plugin preserves the target's normalized output and replaces only the last
exported entry. It clones that entry before norm to prevent in-place operations
from corrupting the captured value.
[Corresponding Ascend implementation](https://github.com/vllm-project/vllm-ascend/blob/v0.26.0rc1/vllm_ascend/models/deepseek_v4.py)

The transfer shape is `[seq_len, 6, 4096]`, stored as BF16. The trainer flattens
the first five entries into context and sends the sixth through the existing TV
loss / correction hidden-supervision path. BF16 HS still reflect the numerical
effects of target quantization; they are not necessarily equal to HS from an
all-BF16 target. Keep the same target checkpoint and quantization scheme across
training data, HS generation, and subsequent online deployment.

Start with a new, empty HS directory. The launcher creates `dspark_dsv4_hs.json`,
and the trainer checks the target path, structural signature, HS layer indices,
and format. Do not relabel old HS files to reuse them. The signature covers
configuration/quantization metadata, tensor headers, file sizes, and modification
times; **it is not a hash of all weight contents**. The server also records an
explicit `--quantization` setting, or backend auto-detection when unspecified.
Changing that setting on restart prevents reuse of the HS directory. Directories
from older versions that did not record it must also be replaced; the trainer
does not need to repeat the option. Both sides must use the same shared absolute
paths, and the checkpoint must not change during training. A manifest only
records the launch contract; its existence does not mean the service is ready.

## Drafter Recipe

Configuration: `examples/train/dsv4_flash_dense_config.json`.

The recipe retains a five-layer dense Qwen3-style decoder, 32 Q / 8 KV heads,
head dimension 128, FFN size 9728, SWA 2048, RoPE theta 1e6, and the existing
correction, dynamic convolution, selector, and other options. The current
implementation requires matching draft/target IO hidden widths, so hidden size
changes from Qwen3-4B's 2560 to 4096, and vocabulary size becomes 129280.
**The parameter count is therefore not identical, and Qwen draft weights cannot
be reused directly.** V4's MLA / compressed-attention geometry is not copied
into the dense draft.

The training script pins `epochs=10`, `seq_len=3072`, `block_size=7`,
`max_anchors=512`, `correction_gate_bias=0`, and `correction_markov_gate_bias=-2`.
It retains Muon + linear scheduling. `--lr 4.5e-5` is the base LR for the AdamW
portion; without a separate override, Muon's base LR is `4.5e-4`. This preserves
the current experiment, not the official DeepSpec AdamW + cosine recipe.

## A3 Startup and Hardware Checks

The interfaces target vLLM `0.26.0` / vllm-ascend `0.26.0rc1` and validate
versions during initialization. An image tar filename does not establish its
installed software versions; check them inside the container first.

The default baseline uses eager execution and synchronous scheduling. Training
HS performance opt-ins are described below; they do not change the requirements
for file HS backend, PP=1, PCP=DCP=1, and disabled prefix caching, chunked
prefill, FlashComm1 / SP, and DSA-CP. The training HS service supports single-host
DP=1 or 2, plus exactly two target hosts with global DP=4 and local DP=2 on each.
The underlying launcher still defaults to DP1; the server example defaults to
TP8 x single-host DP2. DP2/DP4 require EP, the mp backend, and internal request
dispatch. Other multi-host layouts, cross-host TP, Ray, and external load
balancing are not enabled. Dedicated block verification supports single-host
DP1/DP2; the automated single-host evaluation launcher still creates a DP1 target.
Real A3 topology, HS export, and numerical agreement still require validation.
The integration does not overwrite an existing vLLM/Ascend installation or
change native V4 / Qwen registration.

Install this checkout in the existing server and trainer environments without
upgrading torch/vLLM as a side effect:

```bash
pip install -e . --no-deps
pip install -e hs_connectors --no-deps
```

If `VLLM_PLUGINS` is set as an allowlist, add `speculators_dsv4` while preserving
other plugins required by Ascend. Otherwise vLLM discovers plugins automatically.

Run all scripts from the repository root. The saved server/evaluator endpoint is
`80.48.17.187:8001`; the server preserves the checkpoint directory
`/mnt/nfs/canada_group_folder/ckpt/DeepSeek-V4-Flash-bf16`, HS directory
`/home/s00969542/DSV4F/tmp_hs`, TP8 x DP2 and devices 0-15. It defaults to
`HS_BACKEND=http`, `DSV4_BLOCK_VERIFY=0`, `DSV4_EVAL=0`, `MAX_NUM_SEQS=64`
per DP engine and an 8192-token context/batch budget for training. For reference
evaluation, set `HS_BACKEND=file DSV4_BLOCK_VERIFY=0 DSV4_EVAL=1`; for block
evaluation, set `HS_BACKEND=file DSV4_BLOCK_VERIFY=1 DSV4_EVAL=1`.
Environment variables override these defaults. The trainer also defaults to
`TARGET_MASTER_IP=80.48.17.187`; override it or `VLLM_ENDPOINT` for DP4. The server
derives `VLLM_HOST` from its `TARGET_MASTER_IP`; explicit overrides take precedence.
The server also defaults `TARGET_WORKER_IP` to `80.48.17.187` and
`TARGET_IFNAME` to the confirmed interface `enp48s3u1u1` on both target hosts.
The target and trainer must run on separate hosts with these defaults. Do not
run both default scripts on one host. Set the following variables explicitly
when server paths or devices differ. Historical filenames retain `bf16`, which
now refers to the BF16 HS interface, not a requirement for all-BF16 weights.

```bash
export MODEL=/shared/models/dsv4-flash-target
export HS_PATH=/shared/hs/dsv4-flash-target-spread-v1
export HS_BACKEND=file  # This example explicitly uses shared HS storage.
export DSV4_BLOCK_VERIFY=0 DSV4_EVAL=0  # Training HS, not the saved block default.
# Set these for the actual devices and memory; no device count per host is assumed.
export VLLM_NPUS='<target device IDs>'
export TP_SIZE='<target tensor parallel size>'
export DP_SIZE=1  # Or 2; device count must equal TP_SIZE * DP_SIZE_LOCAL.
# DP_SIZE_LOCAL defaults to DP_SIZE for a single target host.
export VLLM_HOST='<target host internal IP; use 127.0.0.1 for local-only testing>'
# Leave unset for backend detection; set only when the matching Ascend format requires it:
# export TARGET_QUANTIZATION=ascend
bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

If one A3 host **actually exposes 16 logical devices**, you can use
`TP8 x DP2 / EP16`:

```bash
export VLLM_NPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export TP_SIZE=8
export DP_SIZE=2
export HS_PATH=/shared/hs/dsv4-flash-target-spread-dp2-v1
bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

Here DP2 runs **within the target host**, not as one DP replica on each of two
hosts. The other host still runs the trainer. The launcher sets
`--data-parallel-size-local 2`, retains EP, and checks that visible device IDs
are unique and `device count = TP x DP` before startup. Direct use of
`scripts/launch_vllm.py --dsv4` performs the same checks. DP2 requires an explicit
`ASCEND_RT_VISIBLE_DEVICES`; DP2 does not allow `--headless` or explicit DP ranks.
The separate two-target-host DP4 layout is described below. The plugin rechecks
the actual configuration in every
worker. PP/CP remain 1, and the MoE EP group size here is TP x DP; EP does not
multiply the device requirement again.
[vLLM 0.26 parallel configuration](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/config/parallel.py)

HS still use upstream `ExampleHiddenStatesConnector`. TP rank 0 of each DP
engine writes the requests scheduled by that engine and returns the file path
in the response. No second HS file format is introduced. The teacher remains
pre-final-norm, and trainer arguments, drafter architecture, and loss are
unchanged. Trainer-side multi-device DDP is independent of server DP; there is
no need to change `NUM_TRAIN_NPUS` to 2.

Changing TP/DP topology may affect floating-point computation and memory
budgets. Use a fresh HS directory for initial validation to avoid reading
caches from the old topology. The current manifest **does not bind TP/DP
topology**; passing its checks does not validate numerical behavior or memory
capacity. The 16-device example above does not guarantee that the current
quantized checkpoint fits.

### Two target hosts and one draft-training host

This layout uses **three A3 hosts in total**. With 16 visible devices on each
target host, set TP=8, global DP=4, and local DP=2. Target host 0 owns DP ranks
0/1 and the HTTP API; target host 1 owns DP ranks 2/3 and runs headless. TP groups
remain local, but the **EP group spans all 32 target devices**, so both target
hosts require working cross-host HCCL communication. The third host runs the
unchanged single-host 16-device draft DDP job; it does not join target EP.
[vLLM multi-node internal load balancing](https://docs.vllm.ai/en/v0.26.0/serving/data_parallel_deployment/#internal-load-balancing)

Install the same checkout and supported vLLM/Ascend versions on both target
hosts. All three hosts must see the **same checkpoint at the same absolute
`MODEL` path**, and the **same shared filesystem at the same absolute `HS_PATH`**.
Separate local directories with identical names are not sufficient. Use a fresh
HS directory for initial topology validation; do not reuse another live run's
directory. The shared filesystem must support cross-host `flock` for the native
HS connector and atomic hard-link publication for the manifest. Check file
permissions for the actual users on all three hosts; successful local tests do
not certify NFS lock behavior. Match quantization, layer IDs, and execution
settings on both target hosts. The launcher checks the shared manifest, but a
matching manifest alone does not establish a matching runtime or a healthy cluster.

Run this common setup in a separate shell on **each target host**. The network
values shown below are already the script defaults for the confirmed deployment;
their exports can be omitted. Override paths or network values only when the
actual deployment differs:

```bash
export MODEL=/shared/models/dsv4-flash-target
export HS_PATH=/shared/hs/dsv4-flash-target-spread-dp4-v1
export HS_BACKEND=file  # Shared-directory topology; see HTTP above for local directories.
export VLLM_NPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export TP_SIZE=8 DP_SIZE=4 DP_SIZE_LOCAL=2
export TARGET_MASTER_IP=80.48.17.186
export TARGET_WORKER_IP=80.48.17.187
export TARGET_IFNAME=enp48s3u1u1
# For DP4, DP_ADDRESS defaults to TARGET_MASTER_IP. Override only if necessary.
# export DP_ADDRESS='<target host 0 reachable communication IP>'
export DP_RPC_PORT=13345
export DSV4_EXECUTION_MODE=eager DSV4_ASYNC_SCHEDULING=0
# Normally omit TARGET_LOCAL_IP: the script selects it from DP_START_RANK.
# Override separately on each host only if its communication IP differs.
# export TARGET_LOCAL_IP='<this target host communication IP>'
```

The server script's top-level configuration includes these variables. When
`TARGET_LOCAL_IP` is unset, `DP_START_RANK=0` selects `TARGET_MASTER_IP`
(`80.48.17.186` in the two-host example above), and `DP_START_RANK=2` selects `TARGET_WORKER_IP`
(`80.48.17.187`). Do not export the same `TARGET_LOCAL_IP` on both hosts.
The script uses the resolved local IP as the fallback for `HCCL_IF_IP`, and
`TARGET_IFNAME` as the fallback for `GLOO_SOCKET_IFNAME`, `TP_SOCKET_IFNAME`, and
`HCCL_SOCKET_IFNAME`.
An existing, nonempty native variable is preserved; set the native variables
individually if the backends use different interfaces. For example:

```bash
# Optional backend-specific overrides; normally TARGET_IFNAME is sufficient.
# export HCCL_IF_IP='<this target host HCCL IP>'
# export GLOO_SOCKET_IFNAME='<this target host Gloo interface>'
# export TP_SOCKET_IFNAME='<this target host TP interface>'
# export HCCL_SOCKET_IFNAME='<this target host HCCL interface>'
```

DP4 requires all four native communication variables to resolve to nonempty
values before launch. The script uses the configured IPs and confirmed interface,
not NIC auto-detection, and never substitutes the master's IP for the headless
worker's local IP. For single-host DP1/DP2, explicitly set `TARGET_LOCAL_IP=''`
and `TARGET_IFNAME=''` to disable these defaults and retain backend interface
selection; previously exported native communication variables must also be unset
if backend selection is intended. Empty native variables alone do not disable
nonempty `TARGET_*` fallbacks.
Passing this configuration check does **not** validate the interface, IP, or
cross-host HCCL connectivity on A3; test communication before starting the
service. HTTP/NFS access is not a substitute. Allow the RPC and backend
communication traffic between the target hosts, and expose the HTTP port only
on a trusted network. Both targets use the same `DP_ADDRESS` and `DP_RPC_PORT`;
those are separate from the HTTP bind address and port. Rank selection here is
`DP_START_RANK`, not `node_rank` or `LOCAL_RANK`.

After exporting the distinct master/worker addresses above, only `DP_SIZE=4` and
the host's `DP_START_RANK` need to be selected at launch. On **target host 0
(`80.48.17.186`)**, start the API and its two local engines:

```bash
DSV4_BLOCK_VERIFY=0 DP_SIZE=4 DP_START_RANK=0 \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

On **target host 1 (`80.48.17.187`)**, start the two headless engines:

```bash
DSV4_BLOCK_VERIFY=0 DP_SIZE=4 DP_START_RANK=2 \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

The second command forwards `--headless --data-parallel-start-rank 2`, does not
start/poll a local HTTP API, and waits for its owned worker process. Its
"process launched" message is **not cluster readiness**. Target host 0 creates
the shared HS manifest; the headless host only waits for and validates it,
without creating its own HS directory. Startup in either order is allowed within
`DSV4_MANIFEST_TIMEOUT` (default 600 seconds). This timeout is separate from the
API's `VLLM_STARTUP_TIMEOUT` (default 3600 seconds); increase both when needed.
Both target launchers stay in the foreground and clean up only their own local
process group. There is no automatic SSH launch or remote cleanup: stop both
target scripts when ending the service, and inspect both logs after a failure.

Wait for host 0's API readiness, then run a concurrent probe **from the third
(trainer) host** before training. If that shell uses an HTTP proxy, add host 0's
API IP/hostname to both `NO_PROXY` and `no_proxy` before the direct probe. The
trainer script handles this automatically for its own child processes, not for
commands launched earlier in your shell:

```bash
export MODEL=/shared/models/dsv4-flash-target
export HS_PATH=/shared/hs/dsv4-flash-target-spread-dp4-v1
export TARGET_MASTER_IP=80.48.17.186
export VLLM_ENDPOINT="http://${TARGET_MASTER_IP}:8001/v1"
python scripts/check_dsv4_hs.py \
  --model "$MODEL" --hidden-states-path "$HS_PATH" \
  --vllm-endpoint "$VLLM_ENDPOINT" \
  --input-ids 100 200 300 400 --requests 16 --concurrency 4

# Explicitly verify every engine, including HS written on the remote target host.
for rank in 0 1 2 3; do
  python scripts/check_dsv4_hs.py \
    --model "$MODEL" --hidden-states-path "$HS_PATH" \
    --vllm-endpoint "$VLLM_ENDPOINT" --data-parallel-rank "$rank" \
    --input-ids 100 200 300 400 --requests 2 --concurrency 1 || break
done
```

Only after all probes have passed, start the draft trainer on this third host:

```bash
export DATA_PATH=/shared/data/dsv4-flash-target-arrow
export OUTPUT_DIR=/shared/output/dsv4-flash-target-dp4-corrGate0
export TRAIN_NPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export NUM_TRAIN_NPUS=16
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

The untargeted concurrent probe does not prove every engine received work. The
per-rank probes use vLLM's `X-data-parallel-rank` header to request each engine
explicitly and validate its exported files from the trainer host; they do not
establish numerical parity. Confirm all four per-rank probes passed, inspect
per-engine request logs/metrics, and perform the teacher-logit checks below
before a full run. The trainer endpoint
still points only to host 0; do not set its process count to 32 or 48. A three-host
setup is not a three-host training process group. This change does not alter the
draft architecture, loss, optimizer, learning rate, or `corrGate=0` recipe.

**A3 multi-host startup, HS numerical agreement, and throughput have not been
validated by the local regressions.** Begin with eager/synchronous execution;
compare graph and asynchronous scheduling separately only after that baseline
passes. EP now communicates across hosts, so more devices do not guarantee lower
HS latency or higher end-to-end training throughput. Block verification supports
single-host DP1/DP2, not multi-host DP4. Automatic offline evaluation still
launches a DP1 target; use the manual endpoint workflow for a DP2 target.

### Optional execution and scheduling modes

The training HS server exposes two independent, experimental performance options:

- `DSV4_EXECUTION_MODE=eager` (default) or `full-decode-only`.
- `DSV4_ASYNC_SCHEDULING=0` (default) or `1`.

Both values are validated before checkpoint checks or server startup, and the
script prints the resolved settings. The execution mode goes to the launcher
as `--dsv4-execution-mode`; scheduling is passed explicitly to vLLM as either
`--no-async-scheduling` or `--async-scheduling`. Neither switch changes TP/DP,
batch limits, the training recipe, or the HS file format.

Keep the eager/synchronous baseline for initial checks, then compare one option
at a time before combining them. Use a separate `HS_PATH` for each comparison
so cached files from another mode cannot satisfy the test:

```bash
# Baseline (also the defaults when both variables are unset).
export DSV4_BLOCK_VERIFY=0  # These are ordinary HS-service execution options.
DSV4_EXECUTION_MODE=eager DSV4_ASYNC_SCHEDULING=0 \
  HS_PATH=/shared/hs/dsv4-eager-sync \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh

# Decode graphs only; keep synchronous scheduling.
DSV4_EXECUTION_MODE=full-decode-only DSV4_ASYNC_SCHEDULING=0 \
  HS_PATH=/shared/hs/dsv4-decode-graph-sync \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh

# Asynchronous scheduling only; keep eager execution.
DSV4_EXECUTION_MODE=eager DSV4_ASYNC_SCHEDULING=1 \
  HS_PATH=/shared/hs/dsv4-eager-async \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh

# Combine the options only after validating each separately.
DSV4_EXECUTION_MODE=full-decode-only DSV4_ASYNC_SCHEDULING=1 \
  HS_PATH=/shared/hs/dsv4-decode-graph-async \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

`full-decode-only` selects only `FULL_DECODE_ONLY`: prefill still runs eagerly.
The launcher pins compilation `mode=0` (no `torch.compile`) so an inner compiled
model cannot bypass the bridge's pre-norm teacher hook. The pinned Ascend runner
captures the complete ForCausalLM for decode; the teacher clone is part of that
graph's tensor outputs. HS cache writes retain the upstream eager extractor and
connector event/lock lifecycle. Other graph modes and raw compilation overrides
are rejected instead of silently enabling unvalidated paths. Qwen is unaffected.
The bridge also excludes its cache-only HS backend from the **target graph
capability check only**: that layer runs separately in the eager extractor, not
inside the target graph. Actual target attention capabilities, KV groups, cache
allocation, and metadata remain unchanged. If the native capability check still
disables the requested decode graph, startup fails explicitly rather than silently
running with graphs off.
Training HS requests mostly process the input prefix and request just one output
token, so this mode does **not** promise a prefill speedup or any end-to-end
throughput gain. Asynchronous scheduling is a separate opt-in, not a prerequisite
for decode graphs. No NPU validation has been performed for either option.
Before using them for training, compare exported HS numerically against the
eager/synchronous baseline on the actual checkpoint and hardware, using identical
token IDs, short and long inputs, and concurrent requests. Check token alignment,
shape, dtype, finiteness, and teacher-logit agreement as described below; startup
success or shape-only checks are insufficient. Measure throughput separately.
The dedicated `--dsv4-block-verify` service remains eager and synchronous; these
options do not enable graph execution or asynchronous scheduling for block
verification.

The usual one-token HS probe cannot establish decode-graph coverage. After the
ordinary HS checks, exercise multiple decode steps on the graph-enabled service:

```bash
python scripts/check_dsv4_hs.py \
  --model "$MODEL" --hidden-states-path "$HS_PATH" \
  --vllm-endpoint http://TARGET_INTERNAL_IP:8001/v1 \
  --input-ids 100 200 300 400 --requests 8 --concurrency 2 \
  --probe-max-tokens 4
```

This diagnostic uses greedy decoding with EOS ignored and requires all four
output tokens to complete; leave room for input plus output in the context limit.
It does not alter the trainer's one-token requests. Confirm graph replay using
server dispatch logs/profiling, including repeated requests and different batch
sizes. A successful response alone is not graph evidence. The connector exports
only prompt HS, so this test does not certify generated-token teacher values;
compare target decode outputs separately with the eager baseline.

Implementation references: [Ascend 0.26.0rc1 runner](https://github.com/vllm-project/vllm-ascend/blob/v0.26.0rc1/vllm_ascend/worker/model_runner_v1.py),
[ACL graph wrapper](https://github.com/vllm-project/vllm-ascend/blob/v0.26.0rc1/vllm_ascend/compilation/acl_graph.py),
and [vLLM 0.26 HS extractor](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/v1/spec_decode/extract_hidden_states.py).

If nonempty, `TARGET_QUANTIZATION` is forwarded unchanged as a single
`--quantization` argument; when unset, no such argument is added. `ascend` is
not a switch that converts arbitrary official FP4/FP8 files to Ascend W8A8.

With two Atlas A3 hosts, one can run the target and the other the trainer, but
first confirm that the actual quantization format allows the target weights
and runtime overhead to fit on one host. Flash has 284B total parameters;
13B active parameters must not be used to estimate weight memory. The scripts
do not assume cross-host TP is available; cross-host TP/EP requires separate
communication-environment checks.
[Official model size](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

All target and trainer hosts must share the same absolute MODEL and HS_PATH
paths. Restrict the
service port to a trusted internal network, not the public internet. Point the
trainer's `VLLM_ENDPOINT` at the target host's internal address.
The trainer script adds that endpoint's hostname/IP and local loopback hosts to
both `NO_PROXY` and `no_proxy`, preserving entries from both existing lists.
Training workers therefore contact the target directly; proxy settings for other
destinations remain unchanged.

Once the service is ready, run a small request first. The token IDs below are
only a transport probe, not an evaluation prompt:

```bash
python scripts/check_dsv4_hs.py \
  --model "$MODEL" --hidden-states-path "$HS_PATH" \
  --vllm-endpoint http://TARGET_INTERNAL_IP:8001/v1 \
  --input-ids 100 200 300 400
```

The script checks token alignment, shape `[4,6,4096]`, BF16 dtype, and finite
values, and retains the HS file. It **does not check teacher-logit agreement**.
Before full training, also use a fixed set of prompts to:

1. Compare target outputs with a reliable reference implementation using the
   same checkpoint and quantization scheme. If weights were converted, also
   check numerical differences before and after conversion.
2. Compare logits reconstructed from exported teacher HS through frozen norm/head
   with the service's raw logits. Check token alignment and numerical differences,
   not just argmax agreement.
3. Run training/validation on a small DSV4 dataset and check finite loss, valid
   gradients, and checkpoint restoration.
4. Validate acceptance length and stopping boundaries with the experimental
   offline backend below before scaling up to full training.

After the single-request check, DP2/DP4 services should also run concurrent
requests with different lengths (use concurrency 4 for DP4):

```bash
python scripts/check_dsv4_hs.py \
  --model "$MODEL" --hidden-states-path "$HS_PATH" \
  --vllm-endpoint http://TARGET_INTERNAL_IP:8001/v1 \
  --input-ids 100 200 300 400 --requests 8 --concurrency 2
```

The checker cycles through the original input and shorter prefixes. It checks
tokens, HS shape, BF16/finite values, and unique output filenames per request,
retaining all generated files. **Successful concurrent probes do not prove that
all DP engines received requests.** Check per-engine request metrics/logs on
both target hosts for DP4. Initialization logs for DP ranks 0/1 (and 2/3 for DP4)
only show that replicas initialized, not that all processed requests. Hardware
testing should cover work assigned to only one replica, different input lengths,
and sustained concurrency. Check dummy forwards, EP communication, and file
write failures. These checks do not replace teacher probability comparisons or
DP1/DP2/DP4 numerical comparisons, and they are not throughput benchmarks.

The ordinary HS/reference service can still enable full-logprob diagnostics
with `DSV4_EVAL=1`. The automated offline launcher remains DP1-only. The dedicated
`--dsv4-block-verify` service supports single-host DP1/DP2, with eager execution,
synchronous scheduling and batching per DP engine (the supplied server script
defaults to a cap of 16). It does not support DP4.

On the trainer host:

```bash
export DATA_PATH=/shared/data/dsv4-flash-target-arrow
export OUTPUT_DIR=/shared/output/dsv4-flash-target-corrGate0
export HS_BACKEND=file  # Matches this section's shared-directory target.
export TRAIN_NPUS='<training device IDs>'
export NUM_TRAIN_NPUS='<number of visible training devices>'
export VLLM_ENDPOINT=http://TARGET_INTERNAL_IP:8001/v1
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

The trainer launcher defaults to `RECOMPUTE=1`, which passes
`--activation-checkpointing` in both normal and smoke runs. This first version
checkpoints each dense backbone decoder layer with non-reentrant recomputation;
it does not checkpoint Correction or change its hidden-feedback recurrence.
FSDP is not required or enabled by this switch. The existing distributed strategy,
`corrGate=0`, Muon + linear schedule, learning rates, block size, anchor count,
sequence length, and loss settings remain unchanged.

To use the previous execution path, disable recomputation explicitly:

```bash
RECOMPUTE=0 bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

Only `0` and `1` are accepted. When invoking `scripts/train.py` directly, pass
`--activation-checkpointing` to enable it; the generic CLI remains disabled by
default. Recomputation trades extra backward computation for fewer saved backbone
activations. It does not remove the full-vocabulary logits or the instantaneous
FP32 softmax allocations in TV loss, so it is not a guarantee against OOM.
Measure peak memory and step time on the actual NPU configuration before scaling
up; local CPU checks do not establish A3 memory savings.

Normal training runs in the background through nohup, with logs and PID under
`$OUTPUT_DIR/logs`. TensorBoard writes to `$OUTPUT_DIR/logs/tensorboard`; the
script prints commands for viewing output and stopping training. A successful
script return only means the background process was launched: inspect the log
to confirm initialization. `TRAINING_SMOKE=1` still runs in the foreground and
propagates its exit code so fresh/resume stages execute sequentially.
The API-host server script waits for readiness and stays in the foreground. Its default
startup timeout is 3600 seconds, overridable with `VLLM_STARTUP_TIMEOUT`; early
exit is an error. On Ctrl+C/exit, it cleans up only process groups it created.
The server requires Linux `setsid`, and the API host also requires `curl`. A DP4
headless host only supervises its local process, not cluster readiness.
Restrict its port to a trusted
network and keep shared paths consistent.

If `OUTPUT_DIR` is unset, the default is
`./output/mmuse_dsv4_flash_bestArch_lr4.5e-5`.
Use a separate output directory when changing checkpoints or quantization
schemes; do not resume an experiment from another version directly.

DATA_PATH must contain token IDs/loss masks matching DSV4. Default strict mode
also requires a data manifest; Arrow prepared by external scripts can use the
explicit compatibility entry point below. Do not reuse Qwen Arrow, token_freq,
or vocabulary mappings. The preprocessing entry point below encodes existing
responses; it does not generate or resample responses.
[Official encoding documentation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/README.md#chat-template)

When restoring a DSV4 draft, still specify
`--target-hidden-state-format deepseek_v4_mean_hc_head`. The target checkpoint
and selected layers must not change. Qwen training does not need this option;
its default is `standard`.

## Training data preprocessing

### Use Arrow data prepared by an external script

If your data was already encoded with the tokenizer, conversation template, and
supervision masks appropriate for the current DSV4 target, but was not produced
by this repository, explicitly add `--dsv4-external-arrow` to the training command.
With the current launcher:

```bash
DSV4_EXTERNAL_ARROW=1 \
DATA_PATH=/mnt/nfs/dataset/arrow_0730_77w_dedup \
bash examples/train/dspark_dsv4_flash_bf16_trainer.sh
```

This path reads an existing Hugging Face `Dataset.save_to_disk` directory, not a
single `.arrow` file or a `DatasetDict`. The `input_ids`, `loss_mask`, and `seq_len`
columns are required. It does not re-tokenize, generate answers, rewrite Arrow,
reorder or filter samples, or fabricate a `dspark_dsv4_data.json` manifest. It
creates only an in-memory tensor view of the IDs and masks for training, excluding
other columns (including messages). Original text stored alongside the tokens
does not trigger another template application. The existing train/validation
split, sampler, and row-index-based HS lookup remain unchanged. In this explicit
external-data mode, each row's IDs and loss mask are right-truncated in memory to
`--total-seq-len` before requesting HS, instead of generating the entire row's HS
and truncating only during batch collation. The source Arrow files and stored
`seq_len` values are not modified. The default Qwen data path is unchanged.

Before training starts, all rows are validated in batches. In multi-device runs,
each rank checks a contiguous range of rows. IDs must be integers within the
vocabulary; masks must have the same length and contain only booleans or numeric
0/1 values (no nulls or NaN/Inf). `seq_len` must be a positive integer equal to the
actual token count. Masks may cover multiple answer spans; a single assistant
suffix is not required. The validator does not change the first mask value or
filter samples whose masks are all zero.

**This flag is your explicit assertion that the external data matches the current
DSV4 target. It does not prove that the tokenizer or supervision semantics are
correct.** Token-range checks cannot identify every dataset encoded for Qwen or
another model. Logs label this mode `USER-ASSERTED`; the launch command and paths
are recorded in the existing `train_command.txt`. The flag is disabled by default,
so the repository's data contract remains required. Even when enabled, a
conflicting existing data contract is rejected, and checks on the HS directory
and target checkpoint are not relaxed.
Use a separate HS directory for each dataset; do not reuse caches from a different
row order or target. A longer existing HS cache can be read as a prefix only when
its token IDs match the required training prefix and its tensor shape/row count
are valid; the cached file is not rewritten. Too-short or mismatched caches fail
explicitly instead of silently skipping samples. Use a new HS directory when
increasing the training length beyond cached prefixes. Fresh HS responses must
match the requested tokens exactly before being cached or deleted.

The server must still allow the longest requested prefix **plus one output token**
used by HS extraction. With `--total-seq-len 3072`, a source row of 5188 tokens now
requests 3072 input tokens plus one output token, fitting `--max-model-len 4096`.
This preserves the causal training prefix, not bitwise reproducibility: changing
target forward shapes or the number of training-noise draws can change numerical
results. If supervision starts beyond the retained prefix, its retained loss mask
is all zero, just as with the previous collation-time truncation; no new sample
filtering is introduced.

### Prepare the repository's data format from raw messages

Continue to use `scripts/prepare_data.py`; the new path requires an explicit
`--dsv4`. Raw data may use `messages` or ShareGPT `conversations` format. Currently,
only text is supported, with an optional initial system message followed by
alternating user/assistant messages. Tool calls, multimodal content, and ambiguous
fields raise errors rather than producing guessed masks.

Raw messages are encoded through the running target's `/tokenize` endpoint using
the official V4 renderer in vLLM 0.26.0. The process checks the server version,
model root, tokenizer class, and HS/checkpoint contracts, and compares raw-token
probes against the local `tokenizer.json`. It neither executes checkpoint Python
code nor applies a Qwen template. The training server script enables the read-only
`--enable-tokenizer-info-endpoint`. Expose this service only on a trusted internal
network.

```bash
python scripts/prepare_data.py \
  --dsv4 --model "$MODEL" \
  --data /shared/data/answers.jsonl \
  --output /shared/data/dsv4-flash-target-arrow \
  --seq-length 3072 --num-preprocessing-workers 1 \
  --disable-thinking \
  --dsv4-tokenizer-endpoint http://TARGET_INTERNAL_IP:8001 \
  --dsv4-served-model-name "$MODEL" \
  --dsv4-hs-manifest "$HS_PATH"
```

The tokenizer endpoint is the server's root URL, **without `/v1`**. If you set a
served-model alias, provide that exact alias. When authentication is configured,
preprocessing reads `OPENAI_API_KEY` or `VLLM_API_KEY`.

Multi-turn conversations are split into **one sample per assistant answer**.
History is context only; supervision covers the current answer's continuation,
including EOS for a complete answer. The official encoder removes historical
reasoning, so each sample strictly compares the token prefix of the generation
prompt with that of the full sequence containing the answer. Unstable boundaries
are rejected instead of constructing masks with regular expressions over the
entire conversation. Samples exceeding `--seq-length` are truncated, and samples
with no supervised tokens after truncation are filtered out. As a result,
`max-samples`, the original conversation count, and the output sample count may
differ.

For thinking data, use `--enable-thinking` and put assistant reasoning in a
separate `reasoning` field (consistent `reasoning_content` / `thinking` fields are
also recognized). `<think>` tags embedded in content are rejected; first move
them into structured fields. Non-thinking mode rejects nonempty reasoning to
avoid silently discarding it. Without an explicit flag, the new DSV4 raw-message
path defaults to non-thinking mode.

The output is standard training Arrow with `input_ids`, `loss_mask`, and
`seq_len`, plus `token_freq.pt` and `dspark_dsv4_data.json`. The manifest records
checkpoint identity, tokenizer asset hashes, encoding, thinking mode, mask policy,
and truncation settings, which are checked before training. It records data
encoding provenance; **it is neither proof that the target generated the answers
nor a complete hash of every Arrow file's contents**.

Tokenized data produced by this workflow can be repackaged without a server or
loading a conventional chat template:

```bash
python scripts/prepare_data.py --dsv4 --model "$MODEL" \
  --data /shared/data/dsv4-flash-target-arrow \
  --output /shared/data/dsv4-flash-target-arrow-subset \
  --seq-length 3072 --max-samples 64 --num-preprocessing-workers 1
```

By default, the source manifest is read from the input directory. For standalone
token files, use `--dsv4-source-manifest` to point to their existing provenance
contract. **Do not manually attach the current manifest to old Qwen tokens or
tokens of unknown provenance.** If existing DSV4 Arrow data lacks this
repository's contract but its external encoding has been confirmed correct, use
the external Arrow training entry point above. If its provenance is uncertain,
return to the raw messages and re-encode them; regenerating the answers is not
required. The generic non-DSV4 pretokenized entry point has also been fixed: when
IDs and masks already exist, it no longer requires loading a processor or
checking a chat template. Qwen raw-message processing remains unchanged.

## Teacher probability comparison

`check_dsv4_hs.py` checks only HS shapes and finite values. To check the actual
training teacher, use `scripts/check_dsv4_teacher.py`. Set `DSV4_EVAL=1` when
starting the training server to allow it to return raw log-probabilities over the
full vocabulary. Setting client arguments alone does not reconfigure a running
server.

```bash
python scripts/check_dsv4_teacher.py \
  --model "$MODEL" --hidden-states-path "$HS_PATH" \
  --vllm-endpoint http://TARGET_INTERNAL_IP:8001/v1 \
  --served-model-name "$MODEL" --verification-mode reference \
  --input-ids 100 200 300 400 --tail-positions 4 \
  --device npu:0 --norm-dtype float32 --head-dtype bfloat16 \
  --output-json ./output/dsv4-teacher-check.json
```

The IDs above are only for a wiring check. For acceptance testing, replace them
with real encoded prompts covering different content and lengths. The checker
loads only the audited frozen norm/head, not the full target or draft. It compares
the distribution reconstructed from teacher HS with the native target
distribution at each position, reporting TV, KL, log-probability error, and argmax
agreement. The default FP32 norm and BF16 projection match the BF16 autocast path
used by current fresh/config-only training. If you explicitly load the draft's
parameters in BF16, adjust `--norm-dtype` accordingly. The default CPU device is
for diagnostics only; to validate A3 numerics, explicitly use the trainer's NPU
and dtype.

Use `--positions` to select zero-based HS row indices (row p predicts p+1).
Otherwise, the last four rows are checked. By default, each block contains at
most four full-vocabulary distributions, avoiding materialization of an `L × V`
probability tensor for the entire long context. `block` mode can use an already
running dedicated block-evaluation server. The selected protocol must explicitly
match the server; there is no automatic fallback.

The default thresholds `max-tv=0.02`, `max-logprob-error=0.5`, and
`min-argmax-agreement=1.0` are an initial screening, not universal error guarantees
for every dtype or quantization kernel. Exit code 0 means the current thresholds
passed, 1 means numerical checks failed, and 2 means a configuration, server, or
protocol error. Passing at a few positions does not validate the entire model or
quantization backend. Do not loosen thresholds merely to obtain a passing result.

## Saving, resuming, and A3 smoke testing

New draft configurations save a `target_training_contract` binding the target
path/signature, HS format, auxiliary/teacher slots, and target runtime
quantization. Both explicit `--from-pretrained` loading and automatic resume from
the save path validate this contract before loading weights or optimizer state.
Distributed ranks aggregate validation errors before stopping. Changing the
target, selected layers, or quantization scheme requires a separate experiment.
Older DSV4 checkpoints without a contract are explicitly rejected; the current
identity is not automatically attached to old weights. Migration requires a
separate audit of their original provenance.
DSV4 `--dry-run` also requires valid data and an HS manifest. A data manifest is
required by default; explicit `--dsv4-external-arrow` allows it to be absent but
still performs the external data structure checks.

The generic resume path also fixes an LR issue: constructing the scheduler
overwrote the restored optimizer LR. After loading the scheduler state, its
recorded LR is now restored to the optimizer before the first resumed update.
The linear/cosine formulas are unchanged, and normal training from scratch is
unaffected.

First start the **regular training HS server**, prepare enough DSV4 data to form
train/validation batches, and set the variables introduced above: `MODEL`,
`DATA_PATH`, `HS_PATH`, `TRAIN_NPUS`, `NUM_TRAIN_NPUS`, and `VLLM_ENDPOINT`:

```bash
export SMOKE_ROOT=/shared/output/dsv4-training-smoke
bash examples/train/dspark_dsv4_training_smoke.sh
```

This entry point reuses the existing trainer recipe and automatically runs two
stages in separate processes. By default, it trains for two batches, validates on
one batch, and saves epoch 0. It then resumes automatically, trains for another
two batches, validates on one batch, and saves epoch 1.
`SMOKE_TRAIN_BATCHES` / `SMOKE_VAL_BATCHES` are configurable, but the actual loader
length limits each stage when fewer batches are available. Empty train or
validation loaders raise an error. Both stages check finite loss, nonzero finite
gradients, frozen input/output components, and a valid LR. They also compare
sampled model/optimizer values, scheduler state, and global step across resume.

Training computation, base LR, `corrGate=0`, Muon + linear, and loss switches
retain the original recipe. Smoke-test overrides cover the short epoch count,
shared scheduler total steps across both stages, zero warmup, saving after each
stage, and `num_workers=0` (to avoid prefetching many unused HS requests for just a
few test steps). The actual overrides are recorded in the reports. Short-run loss
is not evidence of quality for the full 10-epoch experiment.

Each run creates a new `run.*` directory without using or overwriting the original
`OUTPUT_DIR` experiment. Logs, both checkpoints, and
`reports/{fresh,resume}.rank-N.json` are retained. Tensor restoration checks sample
the first eight values of each tensor after BF16 normalization; they do not
guarantee bitwise equality of entire tensors or an RNG trajectory across processes
identical to uninterrupted training. This entry point requires an NPU. The current
smoke-test wrapper supports a single device and DDP, but does not cover FSDP;
regular training's FSDP support is unchanged. It does not start the target
automatically, replace the teacher numerical comparison above, or certify
throughput or convergence.
**Passing local CPU regression tests does not mean these A3 stages have actually
been run.**

## DSV4 offline acceptance-length validation (experimental)

This path retains the existing JSONL offline evaluator's draft proposals,
rejection sampling, and acceptance-length/per-position statistics, while running
the target through a vLLM Ascend HS service that matches the checkpoint. The
evaluation device loads only the current dense drafter and its required target IO
weights, rather than the entire 284B target. Qwen still defaults to
`--target-backend hf`, with its existing local target and cache paths unchanged.

By default both modes recompute the full prefix and never apply `DynamicCache.crop`
to V4's compressed attention state. Block mode has a separate experimental
`DSV4_KV_REUSE=1` option described below:

- `block`: A proposal containing `k` draft tokens sends one target request and
  runs one full-prefix forward pass. A dedicated connector obtains the final
  `k+1` rows of full-vocabulary FP32 raw log-probabilities from the target's actual
  LM head and writes the required BF16 HS suffix to the same safetensors file.
  Probabilities are not transferred as full-vocabulary HTTP JSON, and
  full-vocabulary probabilities for the entire prefix are neither computed nor
  exported. The initial implementation exports at most 128 target distribution
  rows per round by default, including the bonus row. Exceeding this limit raises
  an error to prevent an accidental export of a huge vocabulary tensor for a long
  prefix.
- With `DSV4_BLOCK_OUTPUT=auto` (the default), temperature-zero block evaluation
  transfers only the argmax token ID per verification row instead of the full
  vocabulary, unless Correction consumes target logits. The required BF16 HS are
  unchanged. Nonzero temperatures and `DSV4_BLOCK_OUTPUT=full` retain complete
  probabilities. This is a transport optimization, not cached target decoding.
- `reference`: Retains the original `k+1` full-prefix requests. Each request
  obtains the full-vocabulary raw log-probabilities at its final position, and
  the last request also reads the auxiliary HS. This serves as a correctness
  reference for block mode.

Both modes use probabilities from the running quantized target for acceptance,
not probabilities reconstructed by a frozen norm/head on the evaluation device.
Draft proposals, rejection sampling, and per-position statistics follow the same
rules. Default block mode still prefills the prefix on every round; neither mode
is an online performance implementation. Changing forward
pass shapes can change floating-point or quantized results. Compare probabilities,
HS, and sampling boundaries; bitwise equality with reference mode or online
token-by-token execution is not guaranteed. A mode or service-protocol mismatch
raises an error without silently falling back to another mode.

The service still uses the cache-based `extract_hidden_states` drafter internally.
This optimization reduces forward passes and exports only the required suffix;
it does not claim to eliminate all HS cache overhead.
The block HS directory must support **atomic publication using hard links within
the same directory**; a local POSIX filesystem is recommended. The service writes
a temporary file, then publishes the complete data through a hard link without
overwriting an existing file. Unsupported directories or shared filesystems fail
explicitly, with no fallback to non-atomic writes. Only TP rank 0 publishes files,
and write failures are synchronized with the other TP ranks. Publication completes
before the HTTP response, so the client does not read a partially written file.

### Concurrent block verification

The dedicated block service can batch requests from independent draft workers
in one native target forward. The server script defaults to `MAX_NUM_SEQS=16`
**per DP engine** in block mode; its training/reference default remains 64.
Set the limit explicitly on the target host if desired:

```bash
DSV4_BLOCK_VERIFY=1 MAX_NUM_SEQS=16 \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

Keep the existing multi-device `EVAL_NPU` list on the evaluation host and use
`VERIFICATION_MODE=block`. Those workers already send independent HTTP requests;
no new client protocol or draft checkpoint is needed. Update/restart only the
dedicated evaluation server when it is idle, not a service used for training.

`MAX_NUM_SEQS=16` with `DP_SIZE=2` permits up to 32 scheduled requests across
the two engines, **not** 16 requests per TP rank. The current evaluator has one
synchronous draft worker per listed NPU: 16 evaluation NPUs supply at most 16
outstanding target requests in total, not 16 per DP engine. A higher target cap
does not create additional clients or guarantee that every batch fills it.

Actual batches also depend on KV capacity and `MAX_NUM_BATCHED_TOKENS`, the sum
of tokens computed in one step per DP engine. Without snapshot hits this counts
full prefixes; a snapshot hit counts only the uncached suffix. The server script
defaults to an 8192-token budget, independently of the concurrency cap and with
an 8192-token per-request context limit. Two uncached 3000-token prefixes fit
within that token budget; two 6000-token prefixes do not. Cached suffixes can
allow more requests in the same step without increasing the context limit.
Raising either limit can increase memory use and cause OOM. Use `MAX_NUM_SEQS=1`
to restore the earlier low-concurrency configuration; no 16-way A3 memory or
throughput result is implied by these defaults.

The managed `dspark_dsv4_single_eval.sh` also defaults to a cap of 16 and accepts
the same two environment variables (Python: `--target-max-num-seqs`,
`--target-max-num-batched-tokens`), recorded in `launcher.json`. It still creates
a DP1 target. Direct Python launcher calls retain their conservative default of
one sequence unless `--target-max-num-seqs` is passed.

The worker maps the native packed-row order back to request IDs after input
preparation; scheduler-list order is not assumed. Each engine projects all
verification suffixes in one native TP-head call, then publishes a separate
probability/HS packet per request. Requests may have different lengths, HS
offsets and compact/full output modes. Invalid layouts fail before the head;
TP/DP peers synchronize export failures, including idle engines. No partial
request is substituted into evaluation results.

Batching changes execution shape, not acceptance rules or sample limits. Compare
acceptance and outputs against `MAX_NUM_SEQS=1` on the same data: floating-point
or quantized rounding can still differ, so bitwise equality and a particular
speedup are not guaranteed. Batching alone does not enable KV reuse; the separate
snapshot option below is needed to avoid repeated full-prefix forwards.

### Optional target KV reuse (experimental)

Update **both** checkouts. Enable the option on a dedicated, idle evaluation
server, then on the evaluation client. Do not restart a server used for training.
Existing model/checkpoint paths, TP8 x DP2 topology, datasets and limits are kept.

```bash
# Target host. 1024 MiB of cache payload per TP/DP worker in HOST RAM.
DSV4_BLOCK_VERIFY=1 DSV4_KV_REUSE=1 DSV4_KV_CACHE_MB=1024 \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh

# Evaluation host. Start with a small A/B validation before a full run.
VERIFICATION_MODE=block DSV4_KV_REUSE=1 DSV4_PROFILE=1 \
  MAX_SAMPLES=3 MAX_NEW_TOKENS=128 OUTPUT_DIR=dspark_dsv4_kv_smoke \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

The managed `dspark_dsv4_single_eval.sh` forwards `DSV4_KV_REUSE` to both processes
and `DSV4_KV_CACHE_MB` to the target. Python equivalents are `--dsv4-kv-reuse` and
server-only `--dsv4-kv-cache-mb`. Defaults remain **off**, and `reference` rejects
the reuse flag. The snapshot server also accepts ordinary v1/v2 block clients;
the ordinary block server rejects v3 cached clients instead of silently ignoring
the option. For the A/B control, use `DSV4_KV_REUSE=0` with the same other settings
and a different `OUTPUT_DIR`; the cached server can serve both runs.

How this differs from ordinary Qwen cache cropping:

- The first prompt computes the complete prefix. An immutable snapshot holds
  native C4/C128 attention, SWA, compressor state and indexer scales. Snapshot
  copies follow validated physical page strides, not guessed tensor layouts.
  The write-only HS extraction cache is not a target attention dependency and
  is not copied.
- Subsequent requests load those pages into newly allocated native vLLM blocks,
  mark the prefix as externally computed, and forward only new tokens. All
  attention/compression kernels and target LM-head computation remain native.
- Full acceptance promotes the trial snapshot. After a rejection, the client
  restores the previous confirmed snapshot and makes one extra request to replay
  **only the accepted tail** before the next verification. It never crops or
  retains a compressor state contaminated by rejected tokens.
- After the first response, the client pins the sample to its original DP engine
  with `X-data-parallel-rank`. TP workers retain their own cache pages. Availability
  is intersected across workers, and restore failures synchronize across TP/DP
  before model collectives, including idle engines.
- Each worker retains at most 64 snapshots and the configured byte budget using
  LRU eviction. Consumed ancestors are released on following requests. Final or
  abandoned samples can remain in this bounded LRU until eviction/server shutdown;
  they do not hold vLLM block allocations. If a snapshot has been evicted, the
  request recomputes the complete prefix. An oversized snapshot is not saved.
  Budget misses are distinct from protocol, copy or validation errors: those
  errors stop evaluation, rather than substituting a result or skipping a sample.

`1024` is per target process: TP8 x DP2 can retain approximately **16 GiB host
RAM** of snapshot payload in total, plus metadata/transient copies. No second
model-sized persistent NPU cache is allocated; a layer-sized transfer buffer is
still needed. Copying pages and accepted-tail replay have real costs, so this is
not an in-place online serving KV implementation and no speedup is guaranteed.
The draft/Correction head and training path are unchanged.

With `DSV4_PROFILE=1`, `timing.json` adds `kv_reused_tokens`, `kv_computed_tokens`,
`kv_commit_requests`, `kv_snapshot_misses` and `kv_snapshot_unsaved`. `target_rpc`
includes page transfers and extra commit requests; the existing `server_forward`
timer alone does not include snapshot copies. `eval_backend.json` distinguishes
snapshot replay from full-prefix evaluation.

This is pinned to vLLM 0.26.0 / Ascend 0.26.0rc1 and the existing eager, synchronous
V1 bridge. CPU tests exercise page remapping, state isolation across rejection,
bounded eviction, DP affinity and control flow; **Ascend kernel parity and speed
have not been measured**. Different prefill/decode shapes can change BF16 or
quantized rounding. Compare generated tokens, acceptance length and probabilities
on the same short samples before enabling it for reported evaluation results.

### Draft-side context/KV reuse (independent of target reuse)

The evaluator also offers `DRAFT_KV_REUSE=1` (`--draft-kv-reuse`). It is **off by
default** for on-device A/B validation. Unlike `DSV4_KV_REUSE`, this is local to
each draft worker, works with both `reference` and `block` targets, and does not
require target-side changes or a server restart:

```bash
VERIFICATION_MODE=block DRAFT_KV_REUSE=1 \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

The managed single-host script forwards the same variable to the evaluator
only. Qwen's `dspark_offline_jsonl.sh` also supports it. Keep the existing model
paths, devices, data, sampling parameters and target settings fixed; compare
`DRAFT_KV_REUSE=0` and `1` in different output directories. The target snapshot
switch can stay off or be enabled separately after its own validation.

Each sample caches the token-local fused verifier context and its per-draft-layer
rotated K/V on the **draft device**, using the existing native attention layers.
After the initial prompt, only newly confirmed context rows are fused/projected.
The full attention mask, absolute RoPE positions, sliding-window semantics and
MMuse block conditioning remain unchanged. All synthetic draft-block K/V and the
zero anchor placeholder are discarded after every proposal, including fully
accepted proposals: the next round uses the verifier's real states instead.
Samples/workers never share this cache. No trained parameter, checkpoint format,
Correction/Selector computation or training path is changed.

This saves repeated context fusion and K/V projection; it does **not** remove
attention over the history, dynamic-cache concatenation, target requests, or
Correction's sequential dependencies. It consumes extra draft-device memory
proportional to prefix length: approximately one fused hidden vector and two
K/V vectors per draft layer per context token. Default/linear/YaRN/Llama3 RoPE
are supported; dynamic, LongRoPE and unknown attention layouts fail explicitly
when opted in, since older keys may otherwise have the wrong rotation.

With `DSV4_PROFILE=1`, `timing.json` adds `draft_context_reused_tokens` and
`draft_context_projected_tokens` (the latter includes the one placeholder row per
round). `draft_propose` measures the complete proposal, not only projections.
The startup log and `eval_backend.json` record the switch; managed launches also
record it in `launcher.json`.

Acceptance/support-probability diagnostics now remain on-device until the end of
each sample, eliminating their two per-round `.tolist()` synchronizations on both
cached and uncached paths. Their JSON/CSV contents and RNG draw order are retained.
CPU tests cover native DSpark/MMuse layers, FP32/BF16, full/sliding attention,
real Correction/Selector proposals and end-to-end decoding. **Ascend throughput
and numerical parity still require hardware validation**: shorter projection
shapes can change low-precision rounding, so bitwise equality is not guaranteed.

### Compact greedy results and diagnostic timings

Update both target and evaluation checkouts before using compact block output.
The server must be restarted to load its updated connector; do not interrupt a
service used by another job. Version 2 explicitly identifies compact output and
optional timings. The updated server still accepts version-1 full-probability
clients. There is no silent protocol fallback. To use an older block server, set
`DSV4_BLOCK_OUTPUT=full DSV4_PROFILE=0 DSV4_KV_REUSE=0` on the evaluation host.

Compact mode retains the native full-vocabulary LM-head projection and FP32
log-softmax so rounding-related argmax ties agree with the full path. Only token
IDs cross the device/host and network boundaries for probability rows; HS still
cross those boundaries. The evaluator reconstructs the original FP32 one-hot
probabilities and leaves rejection sampling, RNG draws, EOS handling and metrics
unchanged. `sample_from_anchor=False` with logits Correction requires real target
logits, so auto mode retains the full path for that configuration. No checkpoint
conversion or retraining is required.

Both evaluation scripts support these variables:

```bash
# Evaluation host: optional synchronized diagnosis, retaining your other settings.
VERIFICATION_MODE=block DSV4_BLOCK_OUTPUT=auto DSV4_PROFILE=1 \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh

# Full-probability control run; use a separate output directory.
VERIFICATION_MODE=block DSV4_BLOCK_OUTPUT=full DSV4_PROFILE=1 \
  OUTPUT_DIR=dspark_dsv4_full_profile \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

`DSV4_PROFILE=1` forwards `--dsv4-profile`, logs cumulative timings after the first
sample and at normal progress intervals, and writes `timing.json`. Parallel
workers write their own reports; the parent merges them per dataset. Timings
include `generation`, `draft_propose`, `target_rpc`, `target_packet` (download,
read, validation and cleanup), and `target_to_device`. Block mode also reports
`server_forward`, `server_head` and `server_packet_prepare` (before file
publication). Counters include output tokens, target prefix tokens and packet
bytes. Reference mode does not report the block-only transport/server stages.
For a batch, shared forward/head durations are divided equally among its requests
so summing reports does not multiply the same target work. These shares are not
individual request latencies; their call counts count profiled requests, not
native forwards. If only some requests enable profiling, only their shares are
reported. Packet preparation remains measured separately per request.

These are **nested, non-additive diagnostic times**, not a serving benchmark:
`target_rpc` includes queueing, server computation/export and HTTP overhead;
its server sub-stages do not measure queue time separately. Worker totals sum
work across concurrent processes, not dataset wall time. Model loading is outside
these timers. Profiling synchronizes devices and adds overhead, so leave
`DSV4_PROFILE=0` (the default) for ordinary evaluation/timing comparisons. Neither
compact output nor profiling changes the configured batch capacity, full-prefix
recomputation, sample caps or generation budget. Hardware parity and throughput
still require an Ascend run.

### Failed samples and malformed HTTP responses

Evaluation captures prompt-formatting and generation exceptions, then re-raises
the original error: **no automatic sample/inference retry, skipped sample, or
replacement result**. HS byte-transfer retries described below do not rerun
generation. Successful samples do not write sample-failure diagnostic files;
recovered HS downloads retain their transport-failure evidence. Failure capture
is always on, independent of `DSV4_PROFILE`, `--skip-artifacts`, and the progress
display.

On the evaluation host, the error log prints an absolute diagnostic directory:

- Single worker: `$OUTPUT_DIR/errors/sample-<selected-index>-<unique-id>/`
- Parallel workers: `$OUTPUT_DIR/_shards/<dataset>/shard_<worker>/errors/sample-.../`

`error.json` records the dataset and record, **1-based index after selection and
shuffling** (not the original JSONL line or completed-progress count), 0-based
worker shard, device assignment, sampling settings, and exception. For DSV4 it
also includes the latest request ID, full prefix token IDs, block protocol
options, and whether the exception happened inside the RPC. A later draft/packet
failure must not be interpreted as a failed RPC just because a prior request is
listed. Use the request ID to correlate with the target host's service log.
With `DSV4_PROFILE=1`, the error report also retains this worker's cumulative
dataset timings, even though the dataset did not finish. These are not per-sample
timings and include failed client calls.

For `JSONDecodeError`, `response_body.txt` saves the decoded response text from
the exception, not the original wire bytes. `error.json` includes its length,
failure position/line/column and a short surrounding snippet. The offset counts
Unicode characters, not UTF-8 bytes. HTTP 200 alone does not prove valid JSON;
inspect this capture before blaming a prompt, NaN, or a particular operator.

Artifacts contain sample and response data; review/redact them before sharing.
Only allowlisted request/settings fields are saved, never client objects,
authentication headers or bearer-token environment variables. POSIX diagnostic
directories are created with mode `0700`. If saving fails (for example, a full
disk), a warning is logged and the original evaluation error is still raised.
This does not create a server log or alter the target service; its logs remain
on the target host.

### Single-host entry point (start with a few samples)

You do not need to start the service manually, set `VLLM_ENDPOINT`, use SSH, or
provide a second machine. The entry point is
`scripts/evaluate/run_dsv4_offline_eval.py`; the shell script below simply converts
environment variables into arguments. It starts separate target and evaluation
child processes on **the same host**, communicating over HTTP at `127.0.0.1`.
It does not combine the 284B target and drafter into one process. Compatible target
weights, a trained DSV4 draft, the plugin, and dependencies for both processes
must already be available.

Start with separate devices. This example assumes neither a particular device
count per A3 host nor a particular number of devices required by the target:

```bash
export VERIFIER_MODEL=/shared/models/dsv4-flash-target
export DRAFT_MODEL=/shared/output/dsv4-flash-target-corrGate0/checkpoint-path
export DATASETS_ROOT=/shared/data/eval-jsonl
export HS_PATH=/shared/hs/dsv4-eval-runs
export OUTPUT_DIR=/shared/eval/dsv4-single-runs
export VLLM_NPUS='<comma-separated target physical device IDs>'
export EVAL_NPU='<one or more comma-separated physical device IDs outside VLLM_NPUS>'
# TP_SIZE defaults to the device count in VLLM_NPUS; an explicit value must match it.
# export TP_SIZE='<target tensor-parallel size>'
# A nonempty value is passed unchanged to the target; it does not convert weights.
# export TARGET_QUANTIZATION=ascend
export MAX_SAMPLES=4
export MAX_NEW_TOKENS=64
# Defaults to block; reference switches both the target connector and eval client.
export VERIFICATION_MODE=block
bash examples/evaluate/dspark_dsv4_single_eval.sh
```

The default target memory utilization is `0.9`. This is a startup budget for the
default configuration with separate devices, not a guarantee that the model fits.
Both `VLLM_NPUS` and `EVAL_NPU` take physical device IDs on the same host. A single
evaluation ID preserves the original single-worker path. With multiple IDs, each
evaluation worker sees only its assigned physical NPU as `npu:0`, loads its own
complete draft and target IO weights, and evaluates a round-robin shard of each
dataset. The selected sample limit applies to the entire dataset, not to each
worker. Results are merged using total proposal/acceptance counts, and artifacts
are restored to sample order. Target TP is unchanged; target DP/PP remain 1.
The launcher clears inherited distributed rank environment variables.

Both DSV4 evaluation scripts leave `MAX_SAMPLES` empty by default, using the same
per-dataset caps as Qwen evaluation: 500 for gsm8k, math500, livecodebench, alpaca
and arena-hard-v2; 256 for mbpp; 164 for humaneval; 80 for mt-bench; and 30 for
aime25. Files with fewer records use all available records. An explicit
`MAX_SAMPLES` overrides these caps, including the small smoke-test value above.
Use `unset MAX_SAMPLES` to restore the defaults after exporting an override.

Multi-NPU evaluation reports one aggregate progress bar per dataset in a terminal.
Under `nohup` or redirected output it logs completed/total samples, percentage,
elapsed time and estimated remaining time every 10 seconds, plus initial/final
snapshots. The managed single-host launcher writes these snapshots to `eval.log`.
Counts advance after each complete sample, not each token; ETA is unavailable
until the first sample finishes. Worker progress excludes warmup and does not
change sample selection or acceptance statistics. The evaluator's `--no-progress`
flag disables aggregate reporting and retains the previous worker log behavior.

For example, on a host with **16 visible devices** and enough memory for this
target topology, dedicate eight to the target and eight to draft evaluation:

```bash
export VLLM_NPUS=0,1,2,3,4,5,6,7
export EVAL_NPU=8,9,10,11,12,13,14,15
export MAX_SAMPLES=500
bash examples/evaluate/dspark_dsv4_single_eval.sh
```

No change to the draft checkpoint or TP setting is needed. The Python launcher
accepts either `--eval-device` or its alias `--eval-devices` with the same list.
Duplicate/invalid device IDs are rejected, and overlap checks cover **all**
evaluation devices. `launcher.json` records `eval_devices` and `eval_num_workers`;
the legacy `eval_device` remains an integer for one worker and is null for many.

This is draft-side data parallelism; it does not guarantee eight-way target
batches. The shell launchers default to `MAX_NUM_SEQS=16` per target engine;
`MAX_NUM_BATCHED_TOKENS`, KV capacity and ready requests still bound actual batches.
Excess concurrent clients queue their requests. More draft workers do not
guarantee linear speedup and may require a larger `TARGET_REQUEST_TIMEOUT` for
queueing. Multiple
workers, like the single-worker launcher, still need real A3 runtime validation.
Failed worker startup or evaluation stops its siblings; the managed launcher also
cleans up its owned process group and target. No unrelated service is stopped.

To share a device between the target and drafter, explicitly enable sharing and
provide a memory budget:

```bash
export EVAL_NPU='<one physical device ID included in VLLM_NPUS>'
export ALLOW_SHARED_DEVICE=1
export TARGET_MEMORY_UTILIZATION='<explicit target memory fraction between 0 and 1>'
bash examples/evaluate/dspark_dsv4_single_eval.sh
```

Setting only `ALLOW_SHARED_DEVICE=1` is insufficient: overlapping devices without
an explicit memory fraction are rejected. **This controls the shared-device
budget; it does not guarantee memory safety on real hardware.** Target weights,
runtime workspaces, KV/compressed state, the draft, target IO weights, and
PyTorch/NPU overhead all consume memory. Estimate requirements for the actual
hardware and quantization format, then validate with small requests. Do not assume
that `1 - TARGET_MEMORY_UTILIZATION` is guaranteed to be available to evaluation;
OOM failures or performance interference remain possible.

The target and evaluator can use different Python environments on the same host:

```bash
export TARGET_PYTHON=/path/to/vllm-ascend-env/bin/python
export EVAL_PYTHON=/path/to/training-env/bin/python
bash examples/evaluate/dspark_dsv4_single_eval.sh
```

The controller itself uses only the Python standard library. Both environments
must have this checkout and their dependencies installed as described above, and
must access the same absolute model and HS paths. The script **does not enter
containers, install software, or start processes on another host automatically**.
For containerized use, run it within the same prepared container/filesystem view.

Each run creates a separate `run-*` subdirectory under `OUTPUT_DIR` and an `hs-*`
subdirectory under `HS_PATH`. The HS parent directory need not be empty, but the
new subdirectory must be isolated for this run; HS from other training or
evaluation runs is not reused. Logs and manifests are retained. Use the result
paths printed by the entry point. The target uses a unique served-model alias and
a temporary authentication token for this run, and binds only to the local
loopback address.

Evaluation starts only after the target is ready. On target startup failure,
evaluation failure, normal completion, or Ctrl+C, the controller cleans up **the
process groups created by this run**, without stopping existing targets or other
tasks. Cleanup cannot be guaranteed after `SIGKILL`, host failure, or other events
that prevent cleanup code from running; processes or HS files may remain.
Descendants that deliberately leave the owned process group are also outside
this cleanup guarantee. Process-tree behavior still needs validation on real A3
hardware. Confirm the task has stopped before inspecting leftover data; do not
empty the HS parent directory.

Common optional variables include `VLLM_PORT=0` to select a free local port;
`STARTUP_TIMEOUT=1800`, `SHUTDOWN_TIMEOUT=30`, and `TARGET_REQUEST_TIMEOUT=120`
(all in seconds); `DSV4_MAX_MODEL_LEN=4096`, `TEMPERATURE=0.0`, `SEED=980406`,
`ENABLE_THINKING=false`, `RAW_PROMPT_MODE=auto`, and `VERIFICATION_MODE=block`.
Use `DATASETS` to select subdatasets, `KEEP_TARGET_HS=1` to retain this run's request
HS, and `SKIP_ARTIFACTS=1` to skip per-sample artifacts. `DRY_RUN=1` displays the
plan without starting the target or evaluator. When calling the Python entry point
directly, the corresponding flags include `--keep-target-hs`, `--skip-artifacts`,
and `--dry-run`.

By default, the single entry point enables `--dsv4-block-verify` on the target and
`--dsv4-verification-mode block` on the client. `--max-logprobs 0` disables the
unneeded full-vocabulary HTTP response allowance; raw probabilities in the file
are unaffected. The service defaults to `max_num_seqs=1` and accepts only requests
using the block-verification protocol with `max_tokens=1`. It cannot also serve
training HS collection or ordinary generation. Setting
`--verification-mode reference` (or `VERIFICATION_MODE=reference` in the shell)
switches both the original HS connector and the per-position client on, and
restores the full-vocabulary HTTP response allowance.

Both modes **preserve the acceptance-length statistics and are not online
performance benchmarks**. This path has not yet completed runtime validation on
real A3 hardware; follow the checks at the end of this document on the first run.
Run `block` and `reference` with the same checkpoint, quantization, data, and seed,
then check probabilities and HS alignment before increasing the sample count.

### HTTP HS transfer without a shared filesystem (optional)

Remote **evaluation** can download HS files over HTTP instead of mounting the
target's HS directory. This does not change training's existing file backend,
load another target, or restart/reconfigure vLLM. Use
`dspark_dsv4_offline_eval.sh`, not the managed `single_eval` launcher.

The existing target must already provide the matching evaluation protocol:
`DSV4_EVAL=1` (or equivalent full-vocabulary raw-logprob options) for reference,
or the dedicated block-verification service for block. Adding the HTTP sidecar
does **not** enable these features on a training-only service. Do not interrupt
an active training job to change the target's startup options.

On the **target host**, deploy this checkout and start the CPU-only sidecar:

```bash
# Supply the same independently generated random secret on both hosts through
# your secret manager, or enter it without echo/history. Do not commit the key.
read -rsp 'HS HTTP token (at least 32 characters): ' DSV4_HS_HTTP_TOKEN; echo
export DSV4_HS_HTTP_TOKEN
export HS_PATH=/target/local/hidden_states  # Existing target HS directory.
export HS_HTTP_HOST=10.0.0.10              # Target's reachable private interface.
export HS_HTTP_PORT=8002                  # Separate from the vLLM port.
export HS_HTTP_TRAINING=0                # Evaluation namespace, not training.
bash examples/train/dspark_dsv4_hs_http_server.sh
```

The wrapper's default bind address is `.187` (the Python module defaults to
loopback). Plain HTTP carries the token and tensors
without encryption: use only a trusted LAN/VPN, or put a TLS reverse proxy in
front and use an `https://` endpoint. Do not expose this small sidecar directly
to the public Internet. It performs no NPU allocation. On a multi-host target,
the sidecar must still see artifacts from **all** target DP ranks (for example,
the existing target-side shared HS directory).

On the **evaluation host**, keep the usual model/data variables and add:

```bash
read -rsp 'Same HS HTTP token: ' DSV4_HS_HTTP_TOKEN; echo
export DSV4_HS_HTTP_TOKEN
export VLLM_ENDPOINT=http://10.0.0.10:8001/v1
export HS_HTTP_ENDPOINT=http://10.0.0.10:8002  # No /v1 suffix here.
export VERIFIER_MODEL=/eval/models/dsv4      # Local copy; server path may differ.
export HS_PATH=/eval/local/hs-downloads       # Local temporary downloads, not NFS.
export VERIFICATION_MODE=reference
export EVAL_NPU=0                            # An evaluation-only device.
bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

In HTTP mode, `HS_PATH` may be omitted; it defaults beneath `OUTPUT_DIR`.
The offline script defaults `HS_HTTP_ENDPOINT` to `http://80.48.17.187:8002`;
set it explicitly to an empty string to select shared-file transport.
The Python equivalent is `--hs-http-endpoint URL`. Set `DSV4_HS_HTTP_TOKEN` to the same
secret on the sidecar and evaluator hosts. To rotate the secret, update both
environments and restart the processes.
The token is exported to workers, never passed in CLI arguments or runtime metadata.
`OPENAI_API_KEY`, if needed by vLLM, remains a separate credential.

Only HS storage becomes remote: the evaluator still needs local access to the
draft checkpoint and the matching verifier checkpoint/IO weights. Set
`VERIFIER_MODEL` to the **evaluation host's local directory**; it may differ from
both the server's directory and the training path saved in the draft. Evaluation
checks the checkpoint signature and HS fields, not equality of host-local model
paths. The draft's borrowed weights are loaded from this local directory without
rewriting its saved config or the server's HS manifest. This also applies to
shared-file evaluation and the single-host launcher's draft loading; it does not
relax training/resume checks or change the shared HS path requirement in file mode.

The existing fingerprint includes shard sizes, headers and **nanosecond mtimes**,
as well as config/quantization metadata; it is not a full tensor-content hash.
Copy identical checkpoints with timestamps preserved (for example `rsync -a`),
on filesystems that retain their precision. Timestamp changes still fail closed;
do not edit manifests to bypass a mismatch. Relocating a draft's saved verifier
path requires its `target_training_contract`; legacy drafts without that recorded
identity retain the previous same-path behavior and require separately audited
provenance before migration. No target restart or HS manifest regeneration is
needed solely to use a different local model path.

The sidecar exposes only `cmpl-hshttp-<random-request-id>-0[...].safetensors`,
never directory listings, `hs_<index>` training caches, or ordinary completion
artifacts. It waits for producer locks, rejects traversal/symlinks/hard links,
and refuses a changed target manifest. Downloads are streamed to private
temporary directories. Keep the reference target's default producer
synchronization locks enabled (`use_synchronization_lock=true`); an unlocked
asynchronous writer cannot be made safe by the HTTP reader. Downloads use a size
limit and SHA-256 verification before tensor loading. Redirects and environment
HTTP proxies are disabled. The default file
limit is 512 MiB; larger contexts may require a coordinated client/server limit
change. This is a safety limit, not a per-request memory reservation.

The sidecar hashes and sends the same private snapshot, rather than reading the
producer file twice. Snapshots stay in memory up to 8 MiB, then spill to the
sidecar's system temporary directory (which needs sufficient free disk space).
If the source changes during snapshot creation, the client waits and retries
the same artifact within the existing timeout; it does not rerun the target.
This check does not replace the reference producer's synchronization lock.

Checksum or received-length mismatches trigger at most **three total download
attempts** for the same request handle, with 0.1/0.2-second waits before retries.
The first response's validated length and SHA-256 are pinned: a retry declaring
a different length or digest fails immediately, even if its new body would pass
its own checksum. Each attempt uses a fresh local file and must pass both checks
before tensor loading. Existing per-attempt HTTP timeouts still apply. No target
inference is repeated, and no failed sample is skipped or replaced. Invalid
headers, authentication failures, and other non-integrity errors are not retried
by this recovery path. No additional switch or sidecar restart is needed; update
and restart the evaluation client to enable it.

Successful consumption deletes only the corresponding HTTP evaluation artifact.
`KEEP_TARGET_HS=1` retains it on the **target**; successful local temporary copies
are removed. Failed downloads with received data are retained under the
evaluation host's `HS_PATH/failed-downloads/hshttp-*/`, alongside `error.json`.
Checksum/truncation errors include the artifact name, expected/received byte
counts and expected/actual SHA-256 values. Each failure record includes the
attempt number and limit; logs identify retries and successful recovery. Failed
copies remain available even after recovery (unless saving evidence itself
fails, which is logged without masking the download error). These private files
contain HS data: redact before sharing and remove them when diagnosis is complete.
Exhausted retries still stop evaluation and retain the remote artifact, without
skipping samples or bypassing verification.
Interrupted downloads or failed cleanup can also leave HTTP evaluation
artifacts on the target: inspect and remove only that dedicated namespace after
the evaluation has stopped, never bulk-clear a live training HS directory.
For reference steps that do not use HS, the evaluator avoids downloading the
tensor file and only requests safe cleanup.

Transfer preserves the binary tensors and the existing probability/HS checks;
it does not quantize or alter acceptance statistics. It does add network and
disk overhead, and shared target requests still compete with training. A full
2048-token, six-layer BF16 HS packet is about 96 MiB before metadata; reference
evaluation can issue many requests. Timing is **not** online decoding throughput.
Start with one worker and a few samples. Loopback transport and tensor tests do
not replace validation on the actual two-host network and Ascend deployment.

### Connecting to an existing service manually (advanced use)

If you already maintain a separate HS service or need two machines, use the
existing entry point below. It does not manage the service lifecycle and does not
need to run alongside the automatic single-host entry point. **The manual entry
point defaults to `block` over HTTP**, full block output, target KV reuse off,
draft KV reuse on, and datasets `gsm8k,math500,humaneval,mbpp,mt-bench`.
The following example explicitly selects the original reference/shared-file path.

Prepare the models, shared directory, and plugin as described above, then start
or restart the target service with the evaluation options:

```bash
export DSV4_BLOCK_VERIFY=0 DSV4_EVAL=1
export HS_BACKEND=file
bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

With block mode disabled, `DSV4_EVAL=1` sets `--max-logprobs 129280
--logprobs-mode raw_logprobs --generation-config vllm`. Also set `DSV4_EVAL=0`
for training-only HS options. Completion requests use `logprobs=129280`, not
`logprobs=-1`, and require token IDs as response keys so duplicate decoded strings
cannot cause probabilities to be lost. This repository's `--dsv4` HS bridge is
still required; an ordinary V4 serving instance cannot replace it.
[vLLM Completion protocol](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/entrypoints/openai/completion/protocol.py)

Start with a few samples on the evaluation machine, with training dependencies
installed:

```bash
export VERIFIER_MODEL="$MODEL"
export DRAFT_MODEL=/shared/output/dsv4-flash-target-corrGate0/checkpoint-path
export DATASETS_ROOT=/shared/data/eval-jsonl
export VLLM_ENDPOINT=http://TARGET_INTERNAL_IP:8001/v1
export EVAL_NPU='<one evaluation-only device ID>'
export OUTPUT_DIR=/shared/eval/dsv4-flash-target-reference
export MAX_SAMPLES=4
export MAX_NEW_TOKENS=64
export VERIFICATION_MODE=reference
export HS_HTTP_ENDPOINT=""  # Requires the same explicitly configured shared HS_PATH.
bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

To run block mode with the saved TP8 x DP2 / 16-device server configuration:

```bash
# Target host, on devices/port not owned by an active training/reference service:
DSV4_BLOCK_VERIFY=1 bash examples/train/dspark_dsv4_flash_bf16_server.sh

# Evaluation host, initially just one draft worker and a few samples:
VERIFICATION_MODE=block EVAL_NPU=0 MAX_SAMPLES=4 MAX_NEW_TOKENS=64 \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

`DSV4_BLOCK_VERIFY=1` adds `--dsv4-block-verify` before the launcher's `--`, takes
precedence over `DSV4_EVAL`, and uses `--max-logprobs 0 --generation-config vllm`.
It defaults `MAX_NUM_SEQS` to **16 per DP engine** (up to 32 scheduled requests at
DP2), preserving 64 for training/reference. Explicit positive values control
batched verification; DP4, graph mode and async scheduling remain rejected.
`MAX_NUM_BATCHED_TOKENS` defaults to 8192 per engine; increase only with sufficient
memory. `TP_SIZE=8`, `DP_SIZE=2`,
paths and the saved endpoint remain unchanged. The evaluator's `EVAL_NPU` worker
count is independent of target DP. Sixteen draft workers queue against two target
engines, not sixteen target replicas.

Each request stays local to its DP engine and uses that engine's native TP head;
only TP rank zero writes the request-UUID packet. Probability/HS file formats and
acceptance logic are unchanged. Idle/dummy forwards do not export files but join
error synchronization. Validation errors are synchronized within TP before the
head; publication failures reach both DP engines before another MoE forward.
Existing files are never overwritten on a request-ID collision.

Local tests use real CPU tensors/files and simulated TP2 x DP2 rendezvous, not
Ascend/HCCL. On A3, first test one active engine, concurrent unequal-length
requests, repeated active/idle transitions, and export failures on an isolated
test service. Check both engines' request logs and compare probabilities and
acceptance statistics against reference; CPU tests do not establish hardware
parity or throughput. Block mode still recomputes the full prefix and is not
cached online speculative serving.

An existing training/reference service cannot be used directly as a block
service. Do not restart a service used by active training; use separately reserved
devices/port or wait for the training job to finish. Set `TARGET_QUANTIZATION` as
required by the backend, keeping it consistent with validation and training, and
use a fresh dedicated HS directory when running separate services. This
service does not return full-vocabulary HTTP logprobs and cannot serve a reference
client. Likewise, an ordinary training HS service does not produce block
probability files and cannot serve a block client. Both ends must explicitly
match; there is no automatic fallback.

The example defaults to greedy decoding (`TEMPERATURE=0.0`). Set
`TEMPERATURE=1.0` explicitly to test stochastic sampling.
`DSV4_MAX_MODEL_LEN=8192` must match the service's actual `--max-model-len`.
The tokenized prompt length plus `MAX_NEW_TOKENS` must not exceed this limit.
The evaluator shortens the final speculative proposal to reserve one bonus token;
the longest target request uses at most this total minus one input token, plus the
one API output token used for HS export. No extra full draft block needs to be
reserved, and server-side truncation must remain disabled.
`TARGET_REQUEST_TIMEOUT` defaults to 1200 seconds in this manual script. Set
`SERVED_MODEL_NAME` when the service uses a custom alias. When omitted, evaluation
uses the **server's model path from the verified HS manifest**, not the local
`VERIFIER_MODEL`, for both completion and tokenizer requests. This example uses
dedicated evaluation devices; `EVAL_NPU` accepts one ID or a comma-separated list.
For multiple IDs, the shell forwards `--ascend-devices` to the evaluator, which
runs one draft worker per NPU against the same endpoint. Unlike the managed
launcher, this script cannot check the remote target's device allocation: keep
evaluation devices separate from target devices on the same host. It does not
change the existing service's TP or concurrency limits.

For message-based JSONL, the target service's `/tokenize` renderer applies the
current model's official chat encoding; no invented Jinja template is needed for
Preview. The default is `RAW_PROMPT_MODE=auto`. Use `RAW_PROMPT_MODE=raw` only when
the text is already fully encoded using the official protocol for that version.
Do not mix Preview and 0731 templates, tokenizers, or checkpoints.

In addition to the existing `summary.json`, `summary.csv`, and artifacts, results
include `eval_backend.json` to record the target backend and runtime contract.
**This path forbids `--measure-base-speedup`.** Elapsed time includes full-prefix
prefill, HTTP, and shared-file IO, plus full-vocabulary HTTP transfer in reference
mode. It does not represent online speculative-decoding tokens/s or speedup;
speed columns from different backends are not directly comparable.

By default, cleanup removes only temporary HS files belonging to this run's unique
request UUIDs, waiting for asynchronous writes to finish before deleting owned
files. It does not scan and empty the shared directory. `KEEP_TARGET_HS=1`
corresponds to `--keep-target-hs` and helps with comparison checks, but can consume
disk space quickly. Timeouts or interruptions may leave orphaned files from this
run. Inspect them individually only after confirming that the corresponding
requests have finished; do not delete HS used by training or other evaluations.

Local control-logic tests for this backend do not replace A3 validation. On the
first run, check full-vocabulary probabilities, input-token alignment, HS slots
and dtype, and outputs at EOS and generation limits. Successful DSV4 offline
evaluation on real A3 hardware has not yet been demonstrated.

## Checkpoint and pruned-vocabulary training safeguards

Optimizer checkpoints keep step counters at least FP32 even when model weights
and moments are saved in BF16. Loading an older low-precision counter promotes it
to FP32 but cannot recover steps already lost through rounding. A checkpoint's
initialized `t2d`/`d2t` vocabulary mappings may be reused, not replaced with a
different same-sized vocabulary: the learned output columns depend on them.

Non-finite validation losses (NaN or either infinity) cannot update the best
checkpoint or trigger its cleanup. They produce a warning and leave the previous
best untouched; ordinary periodic saves and training updates are unchanged.

Training checkpoints are now published as complete bundles: model, optimizer,
scheduler (when enabled), and training progress are written into a hidden staging
directory before the numbered checkpoint becomes visible. A same-epoch replacement
retains the latest valid previous generation for recovery; an invalid current
directory cannot displace a valid recovery copy. Incomplete staging
directories are not auto-resumed; keeping staging/recovery data requires additional
disk space. Legacy numbered checkpoints remain readable.

The first Ctrl+C requests a stop at a complete update boundary, not in the middle
of an optimizer update. The resulting `interrupted` checkpoint records its actual
epoch, completed local steps, and global step and can be auto-resumed without
renaming. Validation also checks for stop requests between batches. A timeout or
forced second interrupt can exit without a new checkpoint; the previously
published complete generation remains available. New checkpoints distinguish
completed training updates from completed validation/best-checkpoint bookkeeping.
If interrupted during validation, resuming reruns that epoch's validation and
finishes its bookkeeping without replaying training updates, including the final
epoch. Older checkpoints without this phase marker retain their legacy resume
behavior.

Validation-only resume reuses an intact checkpoint of the same weights instead of
overwriting its validation metrics. If a different generation replaces the same
numbered checkpoint, the best pointer and score stay attached to the actual old
weight generation until the new one improves validation loss.

New checkpoints also record each rank's Python, NumPy, PyTorch CPU and current
CUDA/NPU device RNG states in the progress JSON. Mid-epoch resume restores them
after recreating the data iterator and skipping completed batches, before reading
the next batch. Pending validation snapshots keep the pre-validation stream so
validation can be replayed; successful finalization atomically records the
post-validation stream with the finalized flag. This does not alter the normal
uninterrupted run's random sequence. Old checkpoints without RNG metadata remain
loadable with a warning. A changed world size or device backend warns and retains
startup RNG state rather than assigning one rank's stream to another rank.

This is main-process random-stream recovery, not a guarantee of bitwise-identical
training: DataLoader worker RNG/prefetch queues, independent generator objects,
remote generation, nondeterministic kernels and BF16 checkpoint rounding remain
outside that guarantee. Random dataset transforms are reproducible this way only
with `num_workers=0`; changing sampler seed, data order or training settings also
invalidates exact replay assumptions.

Distributed vocabulary setup reads or generates mappings on rank zero, then
broadcasts the result (or an error) to every rank. Numpy cache files are published
only after their writes finish. Arrow train/validation splits use one shared
integer boundary to prevent floating-point roundoff from creating overlap.

With `data_generation_offline.py --validate-outputs`, hidden states are checked
before publication. Existing invalid caches in the requested rank/sample range
are retained as `hs_<index>.safetensors.invalid-<unique-id>` and regenerated;
interrupted file transfers do not acquire the final reusable cache name. Training
also rejects invalid token alignment, shapes, and NaN/Inf instead of using bad
cached tensors. These checks do not repair an already damaged model checkpoint.

For the separate native multimodal data path (not DSV4 text-only training), the
service still receives complete messages and images. A longer response is accepted
only when its token IDs exactly begin with the preprocessed training tokens; token
IDs and hidden states are then sliced together to that prefix. Offline generation
publishes the shortened cache, while online training can reuse a validated longer
cache. Text-only requests retain exact-length checks. The complete multimodal
message must still fit the target service's context limit; this change does not
enable processing messages beyond that limit.
Both synchronous and asynchronous multimodal requests keep the final message's
end markers (`continue_final_message=False`), matching preprocessing even for
short, untruncated samples.

For the optional `--loss-fn ce --per-position-loss-weight dpace` combination,
confidence `match-draft` weighting reuses the main CE's D-PACE weights. Uniform
confidence weighting and the default fixed-decay CE/TV objective are unchanged.

The optional NLA loss computes negative log-overlap in log space, without flooring
valid low probabilities at `1e-5`. Low-acceptance positions therefore retain their
learning signal. CUDA NLA uses token-chunked PyTorch computation with recomputation
for backward instead of deriving overlap from the fused TV result; this avoids
cancellation and bounds intermediate activation memory, but may be slower than
the old Triton path. Fused TV and the default CE/TV objective are unchanged.

With a pruned draft vocabulary, DFlash/DSpark retain the frozen full verifier head
to compute true global greedy targets. DSpark also uses full-vocabulary probability
mass for acceptance, confidence supervision, and SSAL weights. Conditional KD,
CAT weights, and Correction's teacher-logit inputs retain their previous meaning.
Consequently, reported acceptance/accuracy can decrease and confidence/SSAL
gradients can change without any change to trainable parameter shapes. Existing
standard checkpoints remain loadable; their borrowed verifier head is reloaded.

The full frozen head adds memory and projection work for pruned-vocabulary runs.
Projection uses chunks of 128 tokens to bound full-vocabulary logit memory, and
the head remains a registered module under FSDP. Full-vocabulary runs keep the
original projection path. CPU regressions do not validate NPU kernel behavior or
full-model multi-device throughput.

## Experimental greedy trajectory replay

`VERIFICATION_MODE=replay` avoids target RPCs at every speculative round. It first
asks the native target to generate one greedy trajectory, then extracts and caches
its auxiliary hidden states. Local replay runs the unchanged draft proposal loop
against that trajectory, exposing only the committed prefix's hidden states. It
counts actual accepted prefixes, not the training validation probability-overlap
proxy. The existing `reference` and `block` modes remain available and unchanged.

This mode requires `TEMPERATURE=0`, `DSV4_BLOCK_OUTPUT=auto`, and a draft that does
not consume full target logits (for example, non-anchor logits Correction is not
supported). It rejects target host snapshots and base-speedup measurement. Draft
KV/context reuse is independent and remains optional. No retraining or checkpoint
conversion is required.

Restart a **dedicated evaluation target** with the updated checkout:

```bash
DSV4_BLOCK_VERIFY=1 DSV4_GREEDY_REPLAY=1 DSV4_KV_REUSE=0 \
  bash examples/train/dspark_dsv4_flash_bf16_server.sh
```

Keep the existing model paths, TP/DP and endpoint settings. Do not restart a target
that is serving an active training run just to enable this optional evaluator.
When invoking `scripts/launch_vllm.py` directly, the equivalent new launcher flag is
`--dsv4-greedy-replay`, alongside `--dsv4 --dsv4-block-verify` and the usual
`--provenance-dir` for that run. Replay retains the block backend's eager execution
and no-async/no-chunked-prefill restrictions; it is not a serving-speed benchmark.

On the evaluation machine, first run a small live parity audit:

```bash
VERIFICATION_MODE=replay DSV4_KV_REUSE=0 DSV4_BLOCK_OUTPUT=auto \
  DSV4_REPLAY_CACHE=./dsv4_greedy_traces DSV4_REPLAY_CACHE_TAG=stack-v1 \
  DSV4_REPLAY_AUDIT_SAMPLES=2 EVAL_NPU=0 DATASETS=aime25 MAX_SAMPLES=2 \
  OUTPUT_DIR=./dsv4_replay_audit \
  bash examples/evaluate/dspark_dsv4_offline_eval.sh
```

`DSV4_REPLAY_AUDIT_SAMPLES` runs the first N samples **per worker** through both
replay and the original live block verifier. Output IDs, every proposal length and
every accepted-prefix length must match, or evaluation fails. After checking a
representative set on the actual NPU/runtime, set it to `0` for normal replay and
restore the desired `EVAL_NPU`, dataset and sample settings. Use a new output
directory, but keep the same replay cache directory and tag across draft
checkpoints. The managed single-host script also accepts `VERIFICATION_MODE=replay`
and these cache/audit options.

Cold-cache work consists of one native greedy generation request plus checked
hidden-state extraction requests with at most 128 output rows each. Generation
requests the full `MAX_NEW_TOKENS` budget, then trims locally at the evaluator's
first stop token; early EOS therefore does not shorten the initial native request.
Each extracted next-token argmax must match the native trajectory. A mismatch
fails without publishing that trace; use live `block` evaluation for such cases.
Increase `TARGET_REQUEST_TIMEOUT` if a complete native generation needs more than
the default 120 seconds. This changes the timeout, not execution speed.

Warm-cache replay makes no target generation/verification RPCs. Startup and prompt
formatting still need the target manifest/tokenizer service, so this is not a
disconnected evaluator. Cache loading and draft computation still take time.
The trace identity includes target checkpoint/quantization metadata, auxiliary
layers, tokenized prompt, generation budget, stop IDs and cache tag, but not draft
weights. Change `DSV4_REPLAY_CACHE_TAG` when changing server software, hardware or
numeric execution settings: these are not all automatically fingerprinted. Cache
files are checksum-validated and immutable; an invalid existing entry raises an
error instead of silently overwriting it.

Use a sufficiently large local disk for `DSV4_REPLAY_CACHE`. Hidden-state storage
is approximately `(prompt + generated - 1) * layers * hidden_size * 2` bytes per
sample, plus token IDs/metadata. There is no automatic eviction. With five layers
and hidden size 4096, 4096 stored positions consume about 160 MiB per sample.

Summary acceptance counts and position acceptance rates use the existing formula.
Full-probability diagnostics are unavailable: their arrays are empty and
`probability_diagnostics_available=false`; no off-trajectory probabilities are
invented. `eval_backend.json` marks replay as experimental. With `DSV4_PROFILE=1`,
`timing.json` also reports cache hits/misses, trace preparation, local proposals
and successful audits. Reported elapsed time includes preparation/cache IO/audits,
not online speculative throughput.

CPU tests cover the control flow, cache integrity and acceptance boundaries, not
Ascend numerical equivalence or performance. Native decoding and prefills can
differ numerically; matching argmax during extraction alone does not prove equal
hidden states or draft acceptance. The optional live audit is necessary when
validating this experimental path on a new deployment. Keep live `block` results
as the reference and revert to that mode if the audit fails.

## Local tests

Control-logic tests that do not require torch:

```bash
python -m pip install -r tests/standalone/requirements.txt
make test-fast
```

Run these commands from the repository root. The same target runs in the
`Standalone tests` GitHub workflow. The repository-root `CONTRIBUTING.md` describes
commands without Make and for Windows. NumPy, datasets and PyArrow are included to
run the real Arrow checks without installing the training stack.

These cover checkpoint/manifest/HS-slot checks, hooks and guards against a
simulated native runtime, DSV4 block/reference launch wiring and rejection of
invalid combinations, API/headless process management, and Qwen launch-argument
regressions. Simulated backends do not validate real operators or tensor
computation.

Environments with the full training dependencies should also run:

```bash
pytest tests/unit/evaluate/test_dspark_offline_eval.py \
  tests/unit/evaluate/test_dsv4_offline_target.py \
  tests/unit/evaluate/test_dsv4_block_connector.py \
  tests/unit/evaluate/test_dsv4_replay.py \
  tests/unit/evaluate/test_dsv4_kv_snapshots.py \
  tests/unit/evaluate/test_dsv4_teacher_parity.py

pytest tests/unit/models/test_mmuse_optional_features.py \
  tests/unit/models/test_mmuse_core.py \
  tests/unit/train/test_trainer_scheduler.py

pytest tests/unit/train/test_checkpoint_transactions.py \
  tests/unit/train/test_rng_checkpoint.py \
  tests/unit/train/test_trainer_rng_resume.py \
  tests/unit/train/test_vocab_mapping_startup.py \
  tests/unit/train/test_arrow_cache_and_split.py \
  tests/unit/data_generation/test_hs_cache_safety.py \
  tests/unit/data_generation/test_multimodal_hs_prefix.py \
  tests/unit/models/test_dspark_dpace_confidence.py \
  tests/unit/models/test_nla_stability.py

pytest tests/unit/train/test_prepare_data.py \
  tests/unit/train/test_dsv4_preprocessing.py \
  tests/unit/train/test_dsv4_training_identity.py \
  tests/unit/train/test_scheduler_resume_lr.py \
  tests/unit/train/test_dsv4_training_smoke.py \
  tests/unit/train/test_dsv4_training_smoke_integration.py
```

Offline-backend tests use real CPU tensors and simulated services. They cover
prefix/HS alignment, refusal to fall back, greedy/T=1 acceptance and residual
sampling, multi-device argument forwarding, and request-file cleanup. They do not
start a real target.

The added PyTorch regression checks that the HS-format field does not change
dense-backbone initialization, context-fusion outputs, or input gradients. It
cannot be marked as passed when PyTorch is unavailable locally.

Preprocessing regressions read and write real Arrow/token_freq data, but use a
simulated client for the service renderer and do not start V4. Short integration
regressions run the real Trainer, Muon/AdamW, linear scheduling, and checkpoint
reads/writes with small CPU models. They adapt only device selection, tiny-model
registration, and the display symlink on Windows; they do not validate a full
DSpark/NPU/DDP run. Standalone Windows test processes must handle the POSIX `fcntl`
dependency encountered during library imports. Do not change production file
locking for these tests or interpret the workaround as platform support.
