# Qwen3-4B 隐藏状态生成与离线训练

在仓库根目录运行。LEAGLE、DAL 和 DSpark 可共用同一份数据。根据输入选择一个生成入口，完成后再训练。

## 已有预处理数据

```bash
bash examples/train/hs_compression/generate.sh
```

默认将辅助层按 16× 目标倍率有损压缩，Teacher HS 保留 BF16，缓存写入 `./zipped_hs/qwen3_4b_700k/`。已有 BF16 缓存可用 [speczip.py](../../../scripts/speczip.py) 直接转码。

## 从原始对话重采样

```bash
export RESAMPLED_DIR=./resampled_hs/qwen3_4b_700k
SOURCE_DATASET=./chats.jsonl bash examples/train/hs_compression/resample_and_generate.sh
```

[重采样程序](../../../scripts/resample_and_generate.py)默认保存完整的 BF16 辅助层和 Teacher HS。等 `$RESAMPLED_DIR/ready.json` 出现后，沿用同一个 `RESAMPLED_DIR` 启动训练。切回预处理数据的 SpecZip 缓存时，先执行 `unset RESAMPLED_DIR`。

## 离线训练

[LEAGLE](train_leagle.sh) 和 [DSpark](train_dspark.sh) 各有一份独立训练脚本。可直接修改各自文件开头的 `SEQ_LENGTH`、`MAX_SAMPLES`、`TRAIN_NPUS`、`EPOCHS` 和 `OUTPUT_DIR` 等参数，也可以在命令行临时覆盖。两者默认都使用 8 张 NPU，请分开运行。

```bash
bash examples/train/hs_compression/train_dspark.sh
bash examples/train/hs_compression/train_leagle.sh
```

`SEQ_LENGTH=auto` 时，预处理数据默认使用 3072，重采样数据按最长样本向上对齐到 128 的倍数，至少为 3072。若只生成了前 10 万条 HS，可用以下命令预览 LEAGLE 的 8192 token 配置，去掉 `DRY_RUN=1` 即可训练。

```bash
DRY_RUN=1 MAX_SAMPLES=100000 SEQ_LENGTH=8192 bash examples/train/hs_compression/train_leagle.sh
```

LEAGLE 直训默认使用全注意力（`SLIDING_WINDOW=0`）。新建模型时，设为正整数可让所有草稿层使用对应 token 数的滑动窗口。可复用已有的 SpecZip 缓存。加载 `DRAFT_MODEL` 或用 `RESUME=1` 续训时沿用保存的注意力配置。

```bash
SLIDING_WINDOW=2048 OUTPUT_DIR=./output/leagle_offline_swa2048 bash examples/train/hs_compression/train_leagle.sh
```

[LEAGLE](train_leagle.sh) 脚本顶部可调两个优化总开关、分块重计算、缓存、FSDP 和 Ascend C 融合损失。新训练默认开启两个优化组，关闭 FSDP 和全局激活重计算。要手动选择组内单项，请把对应总开关显式设为空字符串。

单阶段训练直接编辑 [train_leagle.sh](train_leagle.sh)，默认使用共享 Decoder 的 LEAGLE。逐步扩训和最后的联合训练直接编辑 [train_leagle_ttt.sh](train_leagle_ttt.sh)，默认使用独立 Decoder 的 DAL。两份脚本的初始默认值如下。启动时指定的环境变量优先。加载已有权重时保留其输出头结构，恢复同阶段断点时沿用 `run.yaml` 的训练配置。

| 设置 | 新训练默认值 |
| --- | --- |
| 数据加载与解压 | `NUM_WORKERS=16`，`PREFETCH_FACTOR=4`，每个训练进程的加载器最多预取 64 批 |
| 每个打包序列的起点上限 | `MAX_ANCHORS=3072`，只选择有监督且非填充的位置 |
| 注意力和损失分块 | `LEAGLE_ATTN_CHUNK_SIZE=4096`，`LEAGLE_LOSS_CHUNK_SIZE=4096` |
| 每卡缓存预算 | `LEAGLE_ATTENTION_MASK_CACHE_MB=4096`，`LEAGLE_TEACHER_CACHE_MB=4096`，单位为 MiB |
| SlimSpec 低秩主输出头 | `CANDIDATE_HEAD=1`，`CANDIDATE_RERANK=0`，`CANDIDATE_HEAD_RANK` 留空自动计算 |
| Ascend C 融合损失 | `LEAGLE_ASCEND_VECTOR_LOSS=0`，每次启动和续训均默认关闭 |

新建 LEAGLE 时，训练器按 `max(1, hidden_size // 8)` 确定秩。Qwen3-4B 的隐藏维度为 2560，默认秩为 320。设置 `CANDIDATE_HEAD_RANK=192` 可手动覆盖。加载已有权重或续训时沿用原输出头和秩。设置 `CANDIDATE_HEAD=0` 可使用冻结的稠密头。共享 Decoder 时，设置 `CANDIDATE_RERANK=1` 可训练辅助候选头。

压缩参数、优化开关示例及断点续训见 [HS 压缩指南](../../../docs/user_guide/hs_compression.md)。

## LEAGLE 共享 Decoder 的七步推理

使用 [train_leagle.sh](train_leagle.sh) 默认配置直接训练的共享 Decoder 权重时，可在仓库根目录运行以下命令。将 `DRAFT_MODEL` 指向实际检查点。

```bash
DRAFT_MODEL=./output/qwen3_4b_700k_leagle_offline/checkpoints/checkpoint_best \
SPEC_TOKENS=7 TEMPERATURE=1 LEAGLE_REUSE_DRAFT_PROBS=1 LEAGLE_FUSED_ADD_RMS_NORM=1 \
LEAGLE_FUSED_QK_ROPE=1 LEAGLE_FUSED_FFN=1 LEAGLE_REDUCE_HOST_SYNC=1 \
OUTPUT_DIR=./output/eval_leagle_ttt7_shared bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

`LEAGLE_SHARED_ROLLOUT` 默认关闭。开启后，每步只做一次 QKV 投影，七步的位置编码一次算完。评估脚本自动启用静态 KV，默认还会复用已确认前缀的缓冲区。七个 token 仍依次预测，训练权重和 Block Size 不变。DAL 使用单独的 `LEAGLE_INPLACE_STEP_KV`，两个开关互斥。

以下三个开关在离线评估中默认关闭，可以分别测试。融合算子可能改变低精度计算的舍入结果，测速时应先预热。

- `LEAGLE_REUSE_DRAFT_PROBS=1` 在 `TEMPERATURE>0` 时复用采样用的 FP32 概率，省去验证阶段重复的 Draft Softmax。拒绝后仍在完整词表上按 `max(p_target - q_draft, 0)` 重新采样。贪心解码不分配概率缓存。
- `LEAGLE_FUSED_ADD_RMS_NORM=1` 在支持的昇腾环境中融合注意力残差与 FFN 前的 RMSNorm。完整 Decoder 循环且每步输出一个 token 时，也融合最后一次 FFN 残差与输出 RMSNorm。缺少对应算子时使用原计算路径。
- `LEAGLE_FUSED_QK_ROPE=1` 自动开启 `LEAGLE_SHARED_ROLLOUT`。单 token 的 Q/K 归一化和 RoPE 共用一个 Triton 内核，保留各自的归一化权重。昇腾上需要适配的 Triton Ascend，无法使用时回退到 PyTorch。DAL 不支持此开关。

### SWA 的七步离线推理

下面的示例适用于已训练的共享 SWA 检查点，窗口大小沿用检查点。七个新开关都在 [评估脚本](../../evaluate/leagle_qwen3_4b_700k.sh) 顶部，默认关闭。开启环形缓存或单 Token Attention 时，脚本会自动开启窗口截取。

```bash
DRAFT_MODEL=./output/leagle_offline_swa2048/checkpoints/checkpoint_best \
OUTPUT_DIR=./output/eval_leagle_swa2048 SPEC_TOKENS=7 TEMPERATURE=1 \
LEAGLE_SWA_RING_KV=1 LEAGLE_DECODE_ATTENTION=1 LEAGLE_FUSED_INPUT=1 \
LEAGLE_FAST_TEMP_ONE=1 LEAGLE_FUSED_SAMPLING=1 LEAGLE_SKIP_PROB_DIAGNOSTICS=1 \
bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

| 开关 | 作用 |
| --- | --- |
| `LEAGLE_SWA_WINDOW_KV` | 对连续位置、Block Size 为 1 的草稿层，只把包含当前位置的最近 W 行 KV 传给 Attention，省去 Mask。 |
| `LEAGLE_SWA_RING_KV` | 共享 Decoder 自动启用共享投机路径和前缀复用。每个符合条件的 K 或 V 缓冲区最多分配 `2 × W + 投机步数` 行，窗口 2048、投机 7 步时为 4103 行。每轮只提交来自 Target 的已验证状态。 |
| `LEAGLE_DECODE_ATTENTION` | 昇腾优先调用 `npu_incre_flash_attention`，不满足条件时沿用原 Attention 后端。 |
| `LEAGLE_FUSED_INPUT` | 融合单 Token 的 Embedding 查表、两路独立 RMSNorm 和拼接，保留原有 Input FC。 |
| `LEAGLE_FAST_TEMP_ONE` | 温度为 1 时直接执行 FP32 Softmax，跳过显式求最大值、减法和除法。 |
| `LEAGLE_FUSED_SAMPLING` | 单 Token 草稿采样使用分块 Softmax 和指数随机数抽样，自动复用 FP32 概率。相同种子下的抽样序列可能变化。 |
| `LEAGLE_SKIP_PROB_DIAGNOSTICS` | 测速时跳过分布重叠率计算和逐位置概率记录。实际接受率、接受长度和拒绝校正保持启用。 |

环形缓存需要默认的前缀复用。短请求、同层多次访问或不符合条件的层使用线性缓存。非连续位置和多 Token 块保留原来的 SWA Mask。缓存上限只针对草稿 KV，Target 的上下文和原始 HS 存储不受影响。

输入融合和融合采样在昇腾上需要 Triton Ascend，不支持时回退到 PyTorch。正式测速前应预热。要比较概率指标，请将 `LEAGLE_SKIP_PROB_DIAGNOSTICS` 设为 0。

## DAL 和 LEAGLE 逐步增加 TTT

**DAL** 表示各预测位置使用独立 Decoder，**LEAGLE** 表示各位置复用同一套 Decoder。名称由 `INDEPENDENT_DECODERS` 决定，与 TTT 步数、融合层和低秩头是否独立无关。DAL 从 TTT=1 开始就使用这个名称，联合训练也沿用。评估时查看 `eval_config.json` 的 `draft_variant` 即可区分两种模型。两种模型都沿用 `leagle` 注册标识和原有脚本路径。

[train_leagle_ttt.sh](train_leagle_ttt.sh) 在前台依次执行 TTT 1 到 7，默认每阶段训练 1 个 epoch。**DAL 默认在每次增加 Decoder 后联合训练所有已有位置。** 各位置有独立的 Decoder、融合层、RMSNorm 和 Rank 320 低秩主输出头。每次解码器调用仍预测 1 个 token。所有阶段共用离线 HS。单独运行 `train_leagle.sh` 仍默认共享 Decoder。

- `COPY_PREVIOUS_DECODER=1` 默认复制前一个位置的参数。设为 `0` 时，仅新增的 Decoder 及其独立融合层、RMSNorm 和低秩头按从头训练的规则初始化。新位置使用由 `SEED` 和位置编号确定的随机种子。已有位置和共享层保留原权重。
- `JOINT_ON_GROWTH=1` 时，TTT=1 训练 D1，TTT=2 训练 D1 和 D2，依此类推，直到 TTT=7 一起训练 D1 到 D7。每个阶段对当前全部位置的损失求和，一次反向传播。梯度能沿隐藏状态和草稿 KV 传回前面的位置。训练仍用真实 token 做 Teacher Forcing。
- `JOINT_ON_GROWTH=0` 恢复原来的冻结模式。每阶段只更新新增位置，前面的位置仍参与前向计算。该开关对共享 Decoder 的 LEAGLE 无影响。
- `TTT_EPOCHS=1 JOINT_EPOCHS=0` 时，两种模式都遍历训练集 7 次。联合扩训下，D1 参与 7 轮更新，D2 参与 6 轮，D7 参与 1 轮。默认基础学习率保持 `6e-4`。

直接修改脚本顶部的 `参数=值` 即可，启动时传入的环境变量优先。脚本会自动调用同目录的 `train_leagle.sh`，无需在两个文件里重复修改。直接编辑时，`INDEPENDENT_DECODERS`、`INDEPENDENT_FUSION`、`INDEPENDENT_HEADS` 三行分别填 `1,1,1` 表示全独立，`1,0,0` 表示仅 Decoder 独立，`0,0,0` 表示全部共享。

已生成前 10 万条 HS 时，可这样预览和启动。

```bash
export MAX_SAMPLES=100000
DRY_RUN=1 bash examples/train/hs_compression/train_leagle_ttt.sh
bash examples/train/hs_compression/train_leagle_ttt.sh
```

对照实验可以单独关闭复制，继续联合训练所有位置。两个脚本都支持 `COPY_PREVIOUS_DECODER`。该设置只在添加新位置时生效，恢复同一阶段的断点或追加 `ttt_7_joint` 时直接使用已有权重。

```bash
COPY_PREVIOUS_DECODER=0 JOINT_ON_GROWTH=1 OUTPUT_DIR=./output/dal_fresh \
  bash examples/train/hs_compression/train_leagle_ttt.sh
```

可用 `TTT_EPOCHS=1,1,1,1,1,1,3` 把第七阶段改为 3 轮。单个整数表示每阶段的轮数，未设置时取 `EPOCHS` 或 1。从头训练普通输出头时设置 `CANDIDATE_HEAD=0`。

每阶段的日志、TensorBoard 和检查点分开保存在 `./output/qwen3_4b_700k_leagle_ttt1_7/ttt_<步数>/`。所有 TTT 模式共用这个默认根目录。对比多组实验时，分别设置 `RUN_NAME` 或 `OUTPUT_DIR`。续训旧版本的实验时，用 `OUTPUT_DIR` 指向原来的根目录。

首阶段默认从头训练，也可用 `DRAFT_MODEL` 指定已有的本地 LEAGLE 权重。验证完成后，脚本用本阶段最后一轮的权重启动下一阶段，重新初始化优化器和学习率调度器。默认最终权重在 `ttt_7/checkpoints/0/`。

需要中断时使用当前阶段打印的 `kill <PID>`。待进程退出并保存断点后，保持原启动参数，加 `RESUME=1` 重新运行。脚本跳过已完成的阶段，在未完成的阶段从其自身断点恢复。已完成的冻结阶段可以接着扩训，下一阶段按当前 `JOINT_ON_GROWTH` 设置启动。恢复未完成阶段的优化器时必须沿用该阶段的训练模式，旧冻结任务需设 `JOINT_ON_GROWTH=0`。若尚无有效断点，先查看对应的 `logs/`。脚本不会覆盖已有的训练目录。

若使用 FP32 Target 权重，保存为 BF16 的 Draft 输出头可能与重新加载的 Teacher 不再逐元素相同。此时默认的输出头共享检查会拒绝加载。可在首次启动整套训练前设置 `LEAGLE_SAFE_OPTIMIZATIONS=0` 关闭该组优化，或设 `LEAGLE_SAFE_OPTIMIZATIONS="" LEAGLE_SHARE_OUTPUT_HEAD=0` 后单独配置组内其他优化。

### DAL 仅独立训练 Decoder

若只想独立训练 Decoder，保留共享的输入融合层和低秩输出头，可单独设置 `INDEPENDENT_DECODERS=1`。首次可加 `DRY_RUN=1` 预览七条训练命令。

```bash
INDEPENDENT_DECODERS=1 MAX_SAMPLES=100000 \
  bash examples/train/hs_compression/train_leagle_ttt.sh
```

- TTT=1 训练第一个 Decoder 和可训练的共享层。从 TTT=2 开始，每阶段新增一个 Decoder，默认更新全部 Decoder。共享的输入融合层、外部归一化层和输出头保持冻结。各 Decoder 内部的归一化层随本 Decoder 训练。
- 前面的位置仍按顺序计算隐藏状态和草稿 KV。训练沿用数据集中的真实 token，评估时使用草稿自己生成的 token。每个 Decoder 都用自己的权重投影已验证前缀的 KV。TTT=7 时会保存七组 Decoder 参数，输入和输出层只保存一份。缓存已验证前缀所需的空间也随 Decoder 数量增长。
- 独立 Decoder 要求 Block Size 为 1，关闭候选重排训练和 `LEAGLE_LOOP_HS_LOSS`。普通 Teacher HS 和 SpecZip Top-K 监督可沿用。
- 保持设置不变并加 `RESUME=1` 可从中断阶段恢复。独立模式只能从头开始或加载同模式权重。单阶段使用 `train_leagle.sh` 时，指定 `DRAFT_MODEL` 和 `TTT_STEPS`，步数只能保持不变或加 1。

用仓库的离线评估检查最终权重，以下示例假定最后一阶段只训练一轮。评估默认读取检查点的 Decoder 数量，设置 `SPEC_TOKENS` 可以缩短投机长度。当前尚未接入 vLLM 的独立 Decoder 推理路径。

```bash
DRAFT_MODEL=./output/qwen3_4b_700k_leagle_ttt1_7/ttt_7/checkpoints/0 \
  OUTPUT_DIR=./output/eval_leagle_independent TEMPERATURE=0 CHECK_GREEDY=1 \
  DATASETS=gsm8k MAX_SAMPLES=32 bash examples/evaluate/leagle_qwen3_4b_700k.sh
```

### DAL 全独立训练

以下命令显式开启全独立训练，从头使用前 10 万条离线 HS。默认从头训练时不需要额外开关。

```bash
INDEPENDENT_FUSION=1 INDEPENDENT_HEADS=1 MAX_SAMPLES=100000 \
  bash examples/train/hs_compression/train_leagle_ttt.sh
```

| 模式 | 额外开关 |
| --- | --- |
| LEAGLE，共享 Decoder | `INDEPENDENT_DECODERS=0` |
| DAL，仅 Decoder 独立 | `INDEPENDENT_DECODERS=1` |
| DAL，Decoder、融合层和 RMSNorm 独立，低秩头共享 | `INDEPENDENT_FUSION=1 INDEPENDENT_HEADS=0` |
| DAL，全独立，含低秩主输出头 | 无 |

全独立模式下，`COPY_PREVIOUS_DECODER` 控制位置 k 的 Decoder、`fc`、`hidden_norm`、`embed_norm`、`state_norm`、`input_fc`、输出 `norm` 和低秩头的 `down_proj`、`up_proj` 是否从位置 k−1 复制。七个位置拥有七套低秩投影，离线推理按位置选择对应权重。Embedding、原始稠密词表矩阵和 Teacher 监督层保持冻结。`LEAGLE_SHARE_OUTPUT_HEAD` 只控制冻结的原始词表矩阵与 Teacher 的权重共享，不会合并低秩头。

`INDEPENDENT_HEADS` 留空时，从头训练的独立融合模型默认使用独立低秩主头。`CANDIDATE_HEAD=0` 时沿用冻结的稠密头。独立低秩头要求 `CANDIDATE_HEAD=1` 和 `CANDIDATE_RERANK=0`。

恢复时保留原来的模式和输出目录，增加 `RESUME=1`。加载已有权重时，留空的 `INDEPENDENT_HEADS` 会继承检查点设置，旧权重缺少标记时按共享头处理。已有单步独立 Decoder 和低秩主头的权重可在新目录用 `INDEPENDENT_HEADS=1` 开始扩训。已有多位置权重和同阶段断点恢复都必须保持原结构。

### DAL 联合训练

单独从全独立 DAL 的 TTT=1 权重扩到 TTT=2 并同时更新两个 Decoder，可以用以下命令。将 `DRAFT_MODEL` 指向已保存的检查点，数据参数沿用原训练配置。

```bash
INDEPENDENT_FUSION=1 LEAGLE_JOINT_TRAINING=1 TTT_STEPS=2 EPOCHS=1 \
  DRAFT_MODEL=./output/qwen3_4b_700k_leagle_ttt1_7/ttt_1/checkpoints/0 \
  OUTPUT_DIR=./output/dal_joint_ttt2 MAX_SAMPLES=100000 \
  bash examples/train/hs_compression/train_leagle.sh
```

`JOINT_EPOCHS` 只控制 TTT=7 结束后的额外联合训练，默认 0。设为 1 时，脚本再用 TTT=7 训练一轮。以下配置共遍历训练集 8 次。

```bash
INDEPENDENT_FUSION=1 TTT_EPOCHS=1 JOINT_EPOCHS=1 MAX_SAMPLES=100000 \
  bash examples/train/hs_compression/train_leagle_ttt.sh
```

额外联合阶段从 `ttt_7` 最后一轮的权重开始，基础学习率沿用第七阶段的值。优化器和调度器重新初始化，仍使用 4% 预热和余弦衰减。

已有完整七阶段目录时，保持原配置并加 `RESUME=1 JOINT_EPOCHS=1` 即可追加联合训练。只有独立的七步权重时，可设置 `INDEPENDENT_FUSION=1 LEAGLE_JOINT_TRAINING=1 TTT_STEPS=7 EPOCHS=1 DRAFT_MODEL=/path/to/ttt_7/checkpoints/0`，搭配相同的数据参数和新 `OUTPUT_DIR` 运行 `train_leagle.sh`。仅 Decoder 独立的权重使用 `INDEPENDENT_DECODERS=1` 并关闭独立融合。

联合训练一轮后权重位于 `ttt_7_joint/checkpoints/0/`。在父目录启动 TensorBoard，勾选 `ttt_7`、`ttt_7_joint` 两组日志即可对比。

```bash
tensorboard --logdir ./output/qwen3_4b_700k_leagle_ttt1_7
```

联合训练的 `val/loss_epoch` 对当前各位置求和，冻结模式只统计最新位置。跨阶段比较用 `val/mean_position_loss_epoch` 和 `val/position_0_loss_epoch` 到 `val/position_6_loss_epoch`，也可查看逐位置准确率。均值按每个有效批次和位置组合等权计算，忽略无监督的位置。冻结模式只在记录指标时额外计算冻结位置的损失。旧日志不会自动补上新指标。

见 [Qwen3-4B 全独立模式显存估算](leagle_memory.md)。默认联合扩训需要保留当前所有位置的反向传播信息，即使 `JOINT_EPOCHS=0`，也要按七个位置一起训练规划峰值显存。
