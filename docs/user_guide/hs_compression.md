# LEAGLE、DAL 与 DSpark 的 HS 压缩方案

LEAGLE 共享 Decoder，DAL 为每个预测位置分配独立 Decoder。两者使用相同的 HS 缓存和加载方式。[逐步扩训脚本](../../examples/train/hs_compression/train_leagle_ttt.sh) 默认训练 DAL。

`speczip` 后端已经接入 [LEAGLE 和 DAL](algorithms/leagle.md) 以及 [DSpark](algorithms/dspark.md)。辅助层使用 PCA–RWF，Teacher 默认保留 BF16 HS，也可选择 FP8 量化 HS 或[自适应 Top-K 概率分布](#topk-teacher)。三种模式均保留原始 token ID。真实训练的接受长度和吞吐仍需分别测量。

## 重采样时同步保存完整 HS

从原始对话开始时，可用 [resample_and_generate.sh](../../examples/train/hs_compression/resample_and_generate.sh) 同时生成回答和离线训练数据。在仓库根目录执行，默认使用本地 `../../Qwen3-4B`、8 张 NPU、并发 32、每次回答最多 8192 个 token。输入是 `messages`、`conversations` 或 `prompt` 格式的 JSON/JSONL，省略 `SOURCE_DATASET` 时使用 `open-perfectblend`。已有预处理 Arrow 数据可继续使用下方的 `generate.sh`。

```bash
export RESAMPLED_DIR=./resampled_hs/qwen3_4b_smoke
SOURCE_DATASET=./chats.jsonl MAX_SAMPLES=64 VLLM_NPUS=0 CONCURRENCY=4 \
    bash examples/train/hs_compression/resample_and_generate.sh
cat "$RESAMPLED_DIR/ready.json"

# 以下两个训练任务分开运行
bash examples/train/hs_compression/train_leagle.sh
bash examples/train/hs_compression/train_dspark.sh
```

生成时 `MAX_SAMPLES` 限制输入会话数，省略时处理全部可用会话。多轮对话每次使用之前重采样的回答，每轮单独生成一行，只有当轮回答的 Loss Mask 为 1。训练时 `MAX_SAMPLES` 仍按 Arrow 行数计算。默认输出目录为 `./resampled_hs/qwen3_4b_700k/`，服务启动记录和临时文件在相邻的 `.generation/` 目录。

**默认无损范围**。五层辅助 HS 与最终 Teacher HS 均保留服务返回的原始 BF16，每个 token 约 30 KiB，另有 token ID、Arrow 和文件元数据。请预留足够磁盘空间。只有显式传入已有 `SPECZIP_CODEC` 才会启用有损压缩。生成端不裁剪、补零或替换末位 HS。解码与整段前向的浮点运算顺序可能不同，不能保证两个独立运行逐位相同。

[专用调度器](../../hs_connectors/src/hs_connectors/final_token_scheduler.py) 面向 [vLLM 0.27.1 同步调度接口](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/v1/core/sched/scheduler.py#L1927-L1943)。请求遇到 EOS、停止 token 或生成长度上限时，保留 KV，额外处理一次最后的真实 token。额外预测不会进入回答、下一轮历史或训练数据。该路径用于单条非流式输出，不使用字符串停止、logprobs 或结构化解码。原始[连接器会排除最后一个采样结果](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py#L481-L484)。若文件恰好只缺最后一行且此前 token 全部正确，客户端用完整原始 token ID 回放一次。上下文不足以回放、长度仍不符或 token 错位时，任务报错并停止发布，需保证服务的上下文可容纳完整序列和额外一步。

每个完整会话独立提交，中断后用相同参数重跑会跳过已完成会话。生成结束后，脚本按输入顺序分批写入最终 Arrow 文件。工作目录和输出目录需要支持文件锁与硬链接。请保留 `.work/` 以便断点恢复，最终 HS 文件通过硬链接共享同一份数据。

再次运行时，若已有 `ready.json`，脚本会在启动 vLLM 前核对模型权重、配置、本地输入文件和可选码本，并检查 Arrow 行数、词频文件及 HS 编号。校验通过即可复用，校验失败会报告具体问题，两种情况都不会启动服务。此检查不逐行读取 HS 张量。更换输入、上限、权重或码本时请另选目录。

完成后 `data/` 存放 Arrow 与 `token_freq.pt`，`hidden_states/` 存放按原始会话和轮次排列的 HS。检查 `ready.json` 的 `conversations`、`rows`、`replays` 和 `max_seq_len`。大量回放意味着需要检查后端是否使用了专用调度器。两套离线脚本在设置 `RESAMPLED_DIR` 后会校验数据和缓存，并默认把训练长度设为至少 3072、能容纳最长样本的 128 倍数。长样本可能显著增加显存占用。显式设置较小的 `SEQ_LENGTH` 会在训练时截断长样本，磁盘数据保持完整。

## 边生成边压缩，直接写离线缓存

以下命令在仓库根目录执行，服务端和离线端都需要安装本仓库的 `hs_connectors` 和 `speculators`，并能访问支持文件锁和硬链接的共享目录。服务端依赖 [vLLM 的异步隐藏状态写入接口](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py)。

### Qwen3-4B 700K 单终端生成

在独占 8 张昇腾 NPU 的机器上运行 [generate.sh](../../examples/train/hs_compression/generate.sh)。默认使用卡 0–7、8 个数据并行副本、总并发 128，服务端口为 8003。先确认前 256 条数据都是训练样本。

```bash
bash examples/train/hs_compression/generate.sh
```

脚本从 `../../Qwen3-4B` 加载权重，读取 `../../datasets/open_perfectblend_qwen3_4b_700k`。首次运行会提取前 256 条 BF16 样本，拟合辅助层 16×、Teacher BF16 的码本，随后重启服务，逐条压缩并写入 `./zipped_hs/qwen3_4b_700k/`。已有码本时会跳过校准，检查现有行并补齐缺失样本。每个阶段结束时自动停止对应服务。校准样本、暂存目录和服务启动记录保留在旁边的 `qwen3_4b_700k.generation/` 下。

首次拟合时，异常维度检测、阈值估计和协方差计算各有一条进度条，按实际参与校准的 token 计数，默认最多 131,072 个。特征分解或 SVD 期间显示矩阵大小和已用时间，终端每秒刷新，重定向到日志时每 30 秒刷新。进度写入标准错误，`scripts/speczip.py` 的标准输出仍为 JSON。复用已有的码本时跳过拟合。

可用 `MODEL`、`DATA_PATH`、`SPECZIP_CACHE` 和 `VLLM_PORT` 覆盖默认路径和端口。更换模型或数据行顺序时请使用新的缓存目录。下面的示例用 4 张卡，限制压缩输出为前 1,024 条。去掉 `MAX_SAMPLES` 后再次运行即可续跑全量。

```bash
VLLM_NPUS=0,1,2,3 CONCURRENCY=64 MAX_SAMPLES=1024 \
    bash examples/train/hs_compression/generate.sh
```

`SPECZIP_RATIO`、`TEACHER_COMPRESSION` 和 `TEACHER_THRESHOLD` 在首次拟合时写入码本。也可指定 `SPECZIP_CODEC` 复用外部码本。若显式指定的 Teacher 模式或阈值与码本冲突，生成脚本会报错。直接运行 `server.sh` 仍默认使用卡 0、1，供在线训练或下面的分步流程使用。

## 手动分步生成

有匹配的 `speczip.safetensors` 就可以从第二步开始。

### 第一步，校准一次

用默认的 `bash examples/train/leagle_qwen3_4b_700k/server.sh` 启动 BF16 提取服务。另开终端，选取有代表性的训练样本校准。下面取前 256 条作为示例，实际使用时请确认它们不含评估数据。

```bash
speculators generate-offline-data --endpoint http://127.0.0.1:8003/v1 \
    --preprocessed-data ../../datasets/open_perfectblend_qwen3_4b_700k \
    --max-samples 256 --output ./cache/calibration_train --validate-outputs --fail-on-error

python scripts/speczip.py --input-dir ./cache/calibration_train --output-dir ./zipped_hs/qwen3_4b_700k \
    --fit-only --ratio 16 --calibration-tokens 131072
```

默认保留 BF16 Teacher。若要同时压缩 Teacher，在校准命令中加 `--teacher-compression fp8`。倍率和 Teacher 模式均由码本决定。更换目标权重、层序或模式时须使用单独的码本和缓存目录。

### 第二步，重启生成服务

停止原来的服务。在终端 A 启动生成端压缩。LEAGLE 和 DSpark 示例在相同权重、层序和数据行映射下可共用这一份缓存，运行一个服务即可。

```bash
SPECZIP_CODEC="$PWD/zipped_hs/qwen3_4b_700k/speczip.safetensors" \
SPECZIP_DEVICE=auto SPECZIP_QUEUE_DEPTH=4 SPECZIP_WORKERS=1 \
    bash examples/train/leagle_qwen3_4b_700k/server.sh
```

[DSpark 服务脚本](../../examples/train/qwen3_4b_bestarch/server.sh)也接受这些变量，使用它时将下方端口换成 `8001`。两个脚本都会传入 `--provenance-dir`。手动启动时参见[生成端参数](../cli/launch_vllm.md#speczip-producer)。

### 第三步，生成全量压缩缓存

在终端 B 运行以下命令。服务端把每条样本编码为压缩文件，离线端核对码本指纹、token 和张量格式，再按数据行编号归档。完整文本样本在同一文件系统上通过硬链接发布，无需再次写入内容。跨文件系统时复制压缩文件。多模态前缀需要裁剪时只截取对应的压缩行。

```bash
speculators generate-offline-data --endpoint http://127.0.0.1:8003/v1 \
    --preprocessed-data ../../datasets/open_perfectblend_qwen3_4b_700k \
    --speczip-codec "$PWD/zipped_hs/qwen3_4b_700k/speczip.safetensors" \
    --validate-outputs --fail-on-error
```

使用 `--speczip-codec` 且预处理数据目录名为 `open_perfectblend_qwen3_4b_700k` 或 `qwen3_4b_700k` 时，压缩缓存默认写入当前工作目录下的 `./zipped_hs/qwen3_4b_700k/`。可用 `--output` 指定其他目录。

中断后重跑同一条命令即可补齐缺失行。续跑会读取已有文件的头和指纹，`--validate-outputs` 还会检查已有行的内容。在大规模共享存储上需计入这段启动时间。码本或格式不匹配时停止，避免混入其他缓存。待生成完成后停止服务，按下文的训练示例设置 `SPECZIP_CACHE=./zipped_hs/qwen3_4b_700k`。

### 并发与内存

- `SPECZIP_DEVICE=auto` 在源 CUDA 或 Ascend NPU 上做投影和标量量化，其他设备回退到 CPU。位打包和 Teacher 编码在 CPU 完成。可指定 `cpu`、`cuda[:N]` 或 `npu[:N]`，独立设备会增加数据搬运。
- 每个数据并行副本由 TP rank 0 负责写入。默认 1 个后台线程，队列上限 4 条，包含正在处理的条目。取出独立副本后，vLLM 可复用原 KV 块。队列满时生成端会等待，避免无限排队。
- `speculators generate-offline-data` 的进度条按样本显示平均请求耗时 `vllm`、返回后等待文件锁的耗时 `wait` 和校验归档耗时 `write`。压缩可与请求重叠，`wait` 还受锁轮询间隔影响，不能直接作为编码耗时。用同一批数据的总耗时或 `rps` 判断吞吐变化。
- 以 3,072 个 token、6 层和宽度 2,560 为例，单条 BF16 副本约 90 MiB，4 条约 360 MiB，另需码本、临时张量和压缩输出空间。显存紧张可先把 `SPECZIP_QUEUE_DEPTH` 降至 1 或 2。比较相同样本的端到端 tokens/s 和峰值显存后再调整线程数，投影与推理共享设备时可能竞争算力。

## 从已有 BF16 缓存转码

使用仓库根目录的训练环境，安装本地 `hs_connectors` 和 `speculators`。按[训练教程](tutorials/train.md)提取包含最后一层的原始 BF16 文件，每个 `hs_<index>.safetensors` 包含 `token_ids[T]` 和 `hidden_states[T, 辅助层数 + 1, H]`。输入是未移位的逐 token HS。输出目录必须支持硬链接，并与原始缓存分开。

```bash
python scripts/speczip.py --input-dir ./cache/bf16 --output-dir ./cache/speczip16 \
    --ratio 16 --calibration-tokens 131072 --escape-fraction 0.0012
```

[转码脚本](../../scripts/speczip.py)按固定种子打乱文件顺序，最多取指定数量的 token 校准，然后按原文件名写出压缩结果。原始文件保持不变。输出目录包含共享码本 `speczip.safetensors` 和压缩后的 `hs_<index>.safetensors`。请一起复制或移动。参数 `--ratio` 指定辅助层目标倍率。输出 JSON 中，`auxiliary_ratio` 只计算辅助层编码、异常行和索引，`cache_ratio` 包含 Teacher、token ID 和文件头，`total_ratio` 还计入共享码本。

如果输入目录混有验证集，请用独立的训练子集拟合码本，再将同一码本用于完整数据。断点续跑时，脚本会用 SHA-256 校验已写入的文件及其来源。

```bash
python scripts/speczip.py --input-dir ./cache/calibration_train --output-dir ./cache/fit16 \
    --fit-only --ratio 16
python scripts/speczip.py --input-dir ./cache/bf16 --output-dir ./cache/all16 \
    --codec ./cache/fit16/speczip.safetensors
# 仅在上述转码中断时运行
python scripts/speczip.py --input-dir ./cache/bf16 --output-dir ./cache/all16 --resume
```

### 可选的 Teacher HS 压缩

在校准或转码时传入 `--teacher-compression fp8`。下面的命令复用上面生成的 PCA 码本，单独更改 Teacher 的存储格式。输入仍为原始 BF16 缓存。首次校准时也可以直接使用 `--ratio 16 --teacher-compression fp8`，省去 BF16 Teacher 对照组。

```bash
python scripts/speczip.py --input-dir ./cache/bf16 --output-dir ./cache/speczip16_fp8 \
    --codec ./cache/speczip16/speczip.safetensors --teacher-compression fp8
```

- `bf16` 是新码本的默认值。已有 BF16 码本和缓存可以直接读取。`fp8` 只量化 Teacher，每个 token 的最后一层单独使用 E4M3FN 编码和一个 FP32 缩放值。解码时先用 FP32 乘回缩放值，再转回 BF16。辅助层的位分配、异常行和量化结果不受影响。
- `--codec` 默认沿用原码本的 Teacher 设置。显式更改模式会生成不同的码本指纹，须使用新的输出目录。`--resume` 不允许更改已有缓存的模式。在线缓存可在 `--fit-only` 时选用相同参数。训练端从码本自动读取模式，继续使用 `--hidden-states-backend speczip`。下方示例中的 `SPECZIP_CACHE` 改为 `./cache/speczip16_fp8` 即可。
- JSON 输出中的 `teacher_bytes` 和 `teacher_ratio` 已计入缩放值。以宽度 2,560 为例，每个 token 的 Teacher 从 5,120 B 减至 2,564 B。FP8 会改变用于计算损失的监督分布，建议用同一批样本比较 Teacher 的 Top-1 一致率、分布差异和最终接受长度。

<a id="topk-teacher"></a>

### 自适应 Top-K Teacher 分布

建议先在独立目录试跑 256 条。脚本默认的辅助层压缩倍率仍为 16×。保留其余设置，去掉 `MAX_SAMPLES=256` 再运行即可补齐全量缓存。训练时让下方任一训练脚本的 `SPECZIP_CACHE` 指向这个目录即可。

```bash
SPECZIP_CACHE=./zipped_hs/qwen3_4b_700k_topk MAX_SAMPLES=256 \
TEACHER_COMPRESSION=topk TEACHER_THRESHOLD=0.999 \
    bash examples/train/hs_compression/generate.sh
```

已有原始 BF16 缓存时，也可以直接转码。若复用已有辅助层 PCA，将 `--ratio 16` 换为 `--codec <原码本路径>`。中断后用相同输入和输出目录、`--resume` 和 `--teacher-model` 续跑。手动校准可在首次转码命令中加 `--fit-only`。

```bash
python scripts/speczip.py --input-dir ./cache/bf16 \
    --output-dir ./zipped_hs/qwen3_4b_700k_topk --ratio 16 \
    --teacher-compression topk --teacher-threshold 0.999 --teacher-model ../../Qwen3-4B
```

- **生成**。使用与提取 HS 一致的本地 Hugging Face safetensors 权重。[投影器](../../hs_connectors/src/hs_connectors/topk_projection.py)读取最终 RMSNorm 和无偏置 LM head。Qwen3-4B 每个写入进程的 BF16 输出权重额外占约 742 MiB，另需分块投影工作区。服务端会从启动模型路径加载权重。在线训练也需要服务端使用匹配的 Top-K 码本，训练端无法将原始 BF16 响应直接转为 Top-K。
- **存储**。每个 token 取累计概率达到阈值的最小 K，保留原始概率、词表 ID 和剩余概率总和。阈值范围为 `(0, 1]`，默认 `0.999`，设为 `1` 时保留全词表。此模式无法恢复 Teacher HS。每条记录用 FP32 概率和 int32 ID，另有 FP32 尾部概率和 int64 偏移。Teacher 约占 `12 + 8 × mean_k` B/token，另加每个文件 8 B 和文件头。Qwen3-4B 的 BF16 Teacher 为 5,120 B/token，平均 K 达到 639 时 Top-K 已更大。观察生成进度的 `mean_k` 和结束日志中的 `mean_tail_mass` 与每 token 字节数。续跑统计只计新增行。
- **训练**。[稀疏监督](../../src/speculators/models/sparse_teacher.py)支持全词表 CE 和 TV，包括示例的 0.1 CE + 0.9 TV。CE 保留投影后的原始 argmax。TV 对保留项逐项计算，把其余词合成一项，draft 仍按全词表归一化。合并尾部低估的单位置 TV 至多为该位置的 Teacher 尾部概率，忽略舍入时阈值 0.999 对应上限 0.001。这个界限不约束最终接受长度的变化。需要 Loop HS Loss、KL 或裁剪词表时请选择 BF16 或 FP8。训练得到的 checkpoint 不依赖 Top-K 文件。

### 离线训练

[train_leagle.sh](../../examples/train/hs_compression/train_leagle.sh) 和 [train_dspark.sh](../../examples/train/hs_compression/train_dspark.sh) 各自包含训练配置、昇腾环境和启动命令。修改其中一个脚本的参数不会改变另一个脚本。两者只读本地缓存，不启动或探测 vLLM。默认使用卡 0–7，两个任务请分开运行。模型和 Arrow 数据路径须与生成缓存时一致。原有的在线训练入口保持不变。

在所选脚本开头修改 `SEQ_LENGTH` 或在命令前设置 `SEQ_LENGTH=8192`。默认 `auto` 对预处理数据使用 3072，对重采样数据使用至少 3072 且能容纳最长样本的 128 倍数。`DRY_RUN=1` 可预览训练命令。断点续训时训练长度沿用原有的 `run.yaml`。

完整缓存默认位于 `./zipped_hs/qwen3_4b_700k/`。从仓库根目录任选一个脚本运行。预览训练命令可在命令前加 `DRY_RUN=1`，此时不读取数据或创建输出目录。

```bash
bash examples/train/hs_compression/train_leagle.sh
bash examples/train/hs_compression/train_dspark.sh
```

如果生成时只写了前 10 万条，训练时也设置 `MAX_SAMPLES=100000`。两个脚本先截取 Arrow 前缀，再按默认的 `TRAIN_DATA_RATIO=0.9` 划分，前 9 万条训练，后 1 万条验证。缓存行号保持不变。未设置上限时使用整个数据集。启动前会检查码本文件和所选范围内的缓存文件名，发现缺行立即报告首个缺失文件，读取时再校验具体内容。

```bash
MAX_SAMPLES=100000 OUTPUT_DIR=./output/leagle_100k \
    bash examples/train/hs_compression/train_leagle.sh

MAX_SAMPLES=100000 OUTPUT_DIR=./output/dspark_100k \
    bash examples/train/hs_compression/train_dspark.sh
```

使用自定义缓存时设置 `SPECZIP_CACHE`，例如 `SPECZIP_CACHE=./zipped_hs/qwen3_4b_700k_topk`。训练端从码本识别 BF16、FP8 或 Top-K。通过 `TRAIN_NPUS=0,1,2,3` 选择设备，进程数自动匹配。LEAGLE 离线脚本默认使用 `NUM_WORKERS=16` 和 `PREFETCH_FACTOR=4`，DSpark 默认分别为 4 和 2。每个训练进程有自己的加载器。LEAGLE 每个加载器最多预取 64 批，宿主机内存紧张时可调低这两个值。

**LEAGLE 离线训练优化** 可在 [train_leagle.sh](../../examples/train/hs_compression/train_leagle.sh) 顶部修改，也可以通过同名环境变量覆盖。

- 新训练默认使用 `LEAGLE_SAFE_OPTIMIZATIONS=1` 和 `LEAGLE_NUMERICAL_OPTIMIZATIONS=1`。两个总开关取 `0` 或 `1` 时都优先于组内单项。关闭数值优化还会关闭依赖分块和稀疏注意力的缓存。
- 新训练需要逐项控制时，将对应总开关设为 `""`。该组未指定的单项回到训练器默认值。以下预览只显式开启训练 KV 复用和分块 Loss。

```bash
DRY_RUN=1 LEAGLE_SAFE_OPTIMIZATIONS="" LEAGLE_NUMERICAL_OPTIMIZATIONS="" \
    LEAGLE_REUSE_TRAINING_KV=1 LEAGLE_CHUNKED_LOSS=1 \
    bash examples/train/hs_compression/train_leagle.sh
```

- 从头训练默认使用 SlimSpec 风格的低秩主输出头，`CANDIDATE_HEAD=1`、`CANDIDATE_RERANK=0`。`CANDIDATE_HEAD_RANK` 留空时，训练器按 `max(1, hidden_size // 8)` 计算秩。Qwen3-4B 的隐藏维度为 2560，默认秩为 320。可用 `CANDIDATE_HEAD_RANK=192` 手动指定。加载已有权重或续训时沿用原输出头和秩。
- 用 `CANDIDATE_HEAD=0` 切换到冻结的稠密头。共享 Decoder 模式下，设 `CANDIDATE_RERANK=1` 可训练辅助候选头。每个打包序列最多选取 `MAX_ANCHORS=3072` 个受监督的起点。
- 注意力和损失分块大小均为 4096。注意力掩码和 Teacher 缓存的预算各为 4096 MiB。`FSDP_SHARD` 和 `ACTIVATION_CHECKPOINTING` 默认关闭。注意力和损失分块重计算由 `LEAGLE_CHECKPOINT_ATTN_CHUNKS`、`LEAGLE_CHECKPOINT_LOSS_CHUNKS` 独立控制。可用 `PROFILE_FREQ=20` 每 20 步同步采样计时，默认关闭。
- 续训时不传优化参数即可继承 `run.yaml`。可以显式覆盖总开关、分块策略和缓存大小。空字符串不会清除已保存的总开关。最终生效的配置可在 `checkpoints/run.yaml` 中查看。

LEAGLE 离线脚本在新训练和续训时默认关闭 [Ascend C 融合 CE + TV 算子](../../src/speculators/models/leagle/ascend/README.md)。在兼容的 Ascend A2/A3 上使用普通输出头和稠密 Teacher 监督时，可先加载 CANN 环境，再按下面的示例开启。该开关通过环境变量传给训练进程，不写入 `run.yaml`，续训时也需要显式设置。

```bash
LEAGLE_ASCEND_VECTOR_LOSS=1 CANDIDATE_HEAD=0 OUTPUT_DIR=./output/leagle_ascend \
    bash examples/train/hs_compression/train_leagle.sh
```

BF16 和 FP8 隐状态解码后都可用于稠密监督。只有满足 BF16 自动混合精度、分块重计算和 Teacher 概率完整命中等条件的训练块才使用融合算子。首次命中时自动编译并缓存，日志会出现 `Using the LEAGLE Ascend C loss`。Top-K 稀疏监督沿用原有损失计算，不触发编译。编译失败会中止训练，可修复 CANN 环境或关闭开关后重试。

训练和验证读取 SpecZip 缓存时自动按训练长度解压。设每批的 token 上限为 N，DSpark 最多还原前 N 个位置，LEAGLE 为配对下一位置的 token 和 Teacher 最多保留 N+1 个位置。不会改写磁盘缓存、改变样本划分或缩短原有训练窗口。调大 `SEQ_LENGTH` 后可以继续使用同一份完整缓存。

长样本主要节省辅助层逆 PCA 计算和稠密 HS 内存。为了保持矩阵乘法分块一致，末块可能额外计算至多 255 个普通位置。加载器仍校验完整压缩包和请求的 token 序列，训练时还会分块消耗原本用于截断部分的噪声随机数，保持后续样本的随机序列。实际读盘量和耗时不会按截断比例等量下降。

LEAGLE 默认训练 5 轮，输出到 `./output/qwen3_4b_700k_leagle_offline`。DSpark 默认训练 10 轮，输出到 `./output/qwen3_4b_700k_dspark_offline`。脚本在后台启动并打印 PID 和日志路径，日志位于 `$OUTPUT_DIR/logs/`，权重位于 `$OUTPUT_DIR/checkpoints/`。首次运行请选择未使用过的输出目录。

从已有训练状态续跑时，指定原输出目录和 `RESUME=1`。训练参数、样本上限和缓存路径由 `checkpoints/run.yaml` 恢复。以下命令对应上面的 10 万条示例。

```bash
RESUME=1 OUTPUT_DIR=./output/leagle_100k bash examples/train/hs_compression/train_leagle.sh
RESUME=1 OUTPUT_DIR=./output/dspark_100k bash examples/train/hs_compression/train_dspark.sh
```

### 训练完成后移除压缩适配器

`SpecZipTransfer` 只在训练数据加载阶段工作。解码后，五层 Qwen3-4B 辅助 HS 仍以 12,800 维输入原有的 FC。码本和解码器不进入模型权重。推理时使用相同目标模型实时输出的原始 HS，保持取层顺序一致。无需合并权重、转码 checkpoint 或复制 `zipped_hs/` 到推理机器。保留原始训练记录以便复现。

使用上文的 DSpark 输出目录，可在支持 [DSpark 格式](https://github.com/vllm-project/vllm/blob/main/vllm/transformers_utils/configs/speculators/algos.py)的 vLLM 环境执行以下命令。启动脚本从本地 checkpoint 的 `config.json` 读取方法和提议长度。详见[推理指南](tutorials/serve_vllm.md)。

```bash
python scripts/launch_vllm.py eval ../../Qwen3-4B \
    --spec-model ./output/qwen3_4b_700k_dspark_offline/checkpoints/checkpoint_best \
    --provenance-dir ./output/qwen3_4b_700k_dspark_offline/serve
```

LEAGLE 也能移除压缩适配器并直接读取原始 HS。其循环推理需要独立的运行时支持，当前分支提供 [LEAGLE 离线评测](algorithms/leagle.md#offline-acceptance-length-evaluation)。不要将 LEAGLE 的方法名改为 `dspark` 或 `eagle3`。

### 边训练边缓存

已有校准码本时，在训练 CLI 中使用 `--hidden-states-backend speczip --hidden-states-path ./cache/fit16 --on-missing generate --on-generate cache`。服务端启用同一码本时，训练端直接解码压缩响应。仅 BF16 和 FP8 模式也支持由 `file` 服务或未指定 `--speczip-codec` 的 `speczip` 服务写出 BF16 临时文件，交给训练端压缩再解码。两条路径的首次训练均使用解码结果。`--on-generate delete` 会删除生成文件。

`--resume` 只适用于转码脚本生成的缓存。向压缩目录继续离线生成时，必须传入匹配的 `--speczip-codec`。当前支持 Arrow 数据和共享文件系统，未接入 HTTP、Mooncake、DSV4 专用流程或 `--legacy-data`。

### 编码细节与边界

- [编解码器](../../hs_connectors/src/hs_connectors/speczip.py)按 [SpecZip 附录 A](https://arxiv.org/html/2611.35534v1)对所有辅助层联合拟合去均值 PCA。FP64 统计量在 CPU 分块累积，码本保存 FP32 均值、保留方向和量化步长。令 `D = 辅助层数 × H`，完整协方差矩阵需要 `8D²` 字节。D 为 12,800 时约为 1.22 GiB，特征分解和工作区还需额外内存。
- 异常检测由本实现自适应校准。取校准集绝对峰值最大的 8 个坐标，按这些坐标的向量范数设阈值。超过阈值的辅助层行不参与 PCA，按 BF16 保存。Teacher 始终按所选模式处理。`--escape-fraction 0` 关闭异常分流。实际比例随数据变化。
- [反向注水和打包](../../hs_connectors/src/hs_connectors/speczip_bits.py)先预留校准集异常行及其索引开销，然后按每多一位可降低的估计方差分配 0 至 8 位。每个保留方向在 ±3σ 上做均匀量化，解码取区间中点。普通 token 使用定长字节串，不保存逐 token scale。
- 校准始终使用 CPU。`--device cuda` 可选择在可用的 CUDA 设备上转码，训练侧当前在 CPU 解码后再交给原有数据管线。尚未实现论文的可选首层投影和异步 GPU 解码。
- 文件内嵌码本指纹。读取时检查指纹、类型、形状和异常行索引。原始 HS 不包含层语义，维度相同的不同模型或层序无法自动区分。请按目标权重、层序、数据与样本索引映射隔离缓存。

## 1. 共用的数据和各自的对齐方式

两个新训练示例都使用 Open-PerfectBlend 700K、序列长度 3,072、最多 512 个锚点、主损失 0.1 CE + 0.9 TV。两个服务提取的辅助层顺序都是 `1, 9, 17, 25, 33`，最后追加一层 Teacher。恢复训练时以实际配置为准。

| 项目         | [LEAGLE](../../examples/train/hs_compression/train_leagle.sh)                                                    | [DSpark](../../examples/train/hs_compression/train_dspark.sh)                                                |
| ------------ | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 预测路径     | 新模型默认 TTT 7 步，每次预测 1 个 token，可改为块自回归                                                         | 每块 7 个 token，启用 Markov 和置信度头                                                                      |
| 输入融合     | [FC 后归一化](../../src/speculators/models/leagle/core.py#L739)                                                  | [复用 DFlash 的 FC 和归一化](../../src/speculators/models/dflash/core.py#L282)                               |
| 时间对齐     | [进入模型前移位](../../src/speculators/models/eagle3/data.py#L28)，辅助 HS 取前一位置，Teacher 与输入 token 同位 | [主干按锚点和块位置取 Teacher](../../src/speculators/models/dflash/core.py#L372)，受 sample_from_anchor 控制 |
| Teacher 用途 | [生成监督分布](../../src/speculators/models/leagle/objective.py#L129)，可选 Loop HS Loss，示例默认关闭           | [主干产生监督分布](../../src/speculators/models/dspark/core.py#L198)，再计算块预测及相关损失                 |
| 重点指标     | 分步准确率、后段接受长度损失、实际块宽                                                                           | 块内各位置接受率、首错位置、置信度校准                                                                       |

**缓存中保留未移位、未采样的逐 token 数据。** 目标模型权重、输入 token、位置与掩码、样本索引映射、层序和编码版本一致时，两个架构可读取同一份缓存。解码后恢复 `token_ids[T]`。BF16 和 FP8 模式恢复 `hidden_states[T,6,2560]`，Top-K 模式恢复 `hidden_states[T,5,2560]` 和变长的逐位置监督分布，再由[训练数据入口](../../src/speculators/train/data.py)对齐。禁止提前固化 LEAGLE 移位、DSpark 锚点或某个模型的 FC 输出。

## 2. 合并优先级

| 顺序     | 范围                                                                                                   | 决策依据                                                                                                                                                                               |
| -------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 第一轮   | 同一批 BF16 原始 HS，辅助层联合 PCA + RWF 8×、16×，Teacher 始终 BF16                                   | 隔离输入压缩误差。先还原完整形状，保持两套模型和损失不变。仓库现有 FP8 会同时量化六层，可作为独立工程基线。                                                                            |
| 第二轮   | LEAGLE 增加等字节的 KVTC 式分组量化对照。DSpark 在 16× 达标后试 32×                                    | [SpecZip 表 5](https://arxiv.org/html/2611.35534v1) 在 Qwen3-4B 上报告 DSpark 16×、32× 的 PCA–RWF 接受长度保留率为 100.14%、98.39%。论文的 EAGLE-3 结果只提供研究线索，LEAGLE 需实测。 |
| 第三轮   | 在各自优选的辅助层配置上，单独测试 [SplitZip](https://arxiv.org/html/2605.01708v4) 式 Teacher 无损压缩 | 按 BF16 原始位模式逐位核对。若空间仍不足，再对比 Teacher 单独 FP8 和 [AQUA-KV](https://arxiv.org/abs/2501.19392) 式跨层预测残差，另测 Teacher 分布和隐藏对齐误差。                     |
| 性能优化 | 仅在解码或搬运成为瓶颈时测试异步预取和 PCA 逆投影与 FC 融合                                            | 两个首批架构都具备线性入口。对普通行可用 `W(μ + Bc) = Wμ + (WB)c`，训练仍更新 W，处理均值项、异常行及训练噪声，核对前向和梯度。                                                        |
| 条件项   | 精确前缀去重、分块熵编码                                                                               | 先测真实重复率和量化后的熵。仅在计入索引、解压和随机读取后仍有收益时加入。                                                                                                             |

### 如何组合

五层辅助 HS 按每个 token 拼接为 12,800 维，使用校准集拟合去均值的 PCA 基和方差。按目标字节数用反向注水法（RWF）分配 0 至 8 位，零位方向还原到均值。异常行单独保留 BF16，并计入总字节。Teacher 独立编码，首轮保持原始位模式。解码后再执行各自的数据对齐、训练噪声和输入融合。

- 联合 PCA 和逐层 PCA 是替代方案。LEAGLE 可用 [KVTC](https://arxiv.org/abs/2511.01815) 的分组量化对照 PCA–RWF，不能把两套端到端倍率相乘。
- 参考 [Tree Training](https://arxiv.org/abs/2511.00413) 做精确因果前缀去重时，只共享上下文完全一致的 HS，保留每个样本的监督掩码和采样权重。
- 参考 [CacheGen](https://arxiv.org/abs/2310.07240) 追加熵编码时，检查恢复的量化整数完全一致。若压缩后更大则保留原块，同时测量随机读和解码吞吐。
- 预测 Teacher 时，编码和解码都使用解码后的辅助 HS 作为预测器输入。预测器随缓存版本固定。只有残差逐位可逆时才能称为无损。

## 3. 缓存接入

启用[生成端连接器](../../hs_connectors/src/hs_connectors/speczip_hidden_states_connector.py)后，只有压缩文件经过共享目录。[离线生成入口](../../src/speculators/data_generation/offline_runner.py)直接归档结果，全程无需逆 PCA。已有完整原始缓存可使用[转码脚本](../../scripts/speczip.py)。在线训练由 [SpecZipTransfer](../../hs_connectors/src/hs_connectors/transfer.py) 接收压缩文件，BF16 和 FP8 模式也兼容原始 BF16 响应。

## 4. 实验与验收

1. **先验证文件缓存。** [离线训练](#%E7%A6%BB%E7%BA%BF%E8%AE%AD%E7%BB%83)固定使用 `--on-missing raise`。两个架构共用相同的 `SPECZIP_CACHE` 和 `MAX_SAMPLES`，分别保存训练输出。计入一次性生成成本，避免把重新提取混入读取吞吐。
2. **先测数据正确性。** 校准集与评估集分离，记录模型与校准参数哈希。比对新生成和缓存命中两条路径、token ID、层序、Teacher 还原值、样本裁剪、文档边界和两种时间对齐。压缩缓存复用[离线校验](../../src/speculators/data_generation/offline.py)和[缓存读取](../../hs_connectors/src/hs_connectors/transfer.py#L303)。
3. **再测训练质量。** 每个架构单独固定初始化、数据顺序、训练 token 预算、噪声、锚点和推理设置。用压缩缓存训练后，用完整目标 HS 推理。主指标为同架构平均接受长度相对 BF16 的比值，同时报告各步或各块位置结果和多种子的波动。不能用 DFlash 或 EAGLE-3 的数字代替。
4. **最后测系统收益。** 记录磁盘总字节、每 token 字节、命中率、读取及解码耗时、NPU 峰值显存、训练 tokens/s 和多轮总时间。启动 vLLM 时传入 `--provenance-dir`，保留命令、补丁、模型哈希及校准配置。

按五层输入加一层 Teacher 的 BF16 载荷估算，原始为 30,720 B/token。Teacher 保留 BF16 时，输入 8×、16×、32× 对应整体 **3.69×、4.57×、5.19×**。输入达到 16× 后，Teacher 已占余量的 76.2%。实测以包括码表、异常行、索引和元数据的总占用为准。

## 5. 每十亿 token 的容量预算

| 五层辅助 HS | Teacher HS          | 合计 B/token | 十进制 TB | 整体压缩比 |
| ----------- | ------------------- | -----------: | --------: | ---------: |
| BF16        | BF16                |       30,720 |     30.72 |      1.00× |
| 8×          | BF16                |        8,320 |      8.32 |      3.69× |
| 16×         | BF16                |        6,720 |      6.72 |      4.57× |
| 32×         | BF16                |        5,920 |      5.92 |      5.19× |
| 16×         | 假设无损压到 1.324× |     约 5,467 |      5.47 |      5.62× |
| 16×         | FP8 含缩放值，有损  |        4,164 |     4.164 |      7.38× |

1.324× 来自 [SplitZip 表 2](https://arxiv.org/html/2605.01708v4) 的 Qwen3-32B BF16 KV 实验。这里只作容量分析，Qwen3-4B Teacher HS 的可压缩性和 NPU 解码性能需要独立测量。
