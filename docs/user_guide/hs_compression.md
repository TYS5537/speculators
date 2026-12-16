# LEAGLE 与 DSpark 的 HS 压缩方案

分支 `hs_compression` 从 `looped_eagle` 的 `2dc967a` 分出，在 Qwen3-4B 上验证两套训练配方。**复用同一套原始 HS 和编解码接口，按架构分别选择压缩率。** 这是适配计划，尚未实现新后端或跑训练。

配套指南见 [LEAGLE](algorithms/leagle.md) 和 [DSpark](algorithms/dspark.md)。

## 1. 共用的数据和各自的对齐方式

两个新训练示例都使用 Open-PerfectBlend 700K、序列长度 3,072、最多 512 个锚点、主损失 0.1 CE + 0.9 TV。两个服务提取的辅助层顺序都是 `1, 9, 17, 25, 33`，最后追加一层 Teacher。恢复训练时以实际配置为准。

| 项目         | [LEAGLE](../../examples/train/leagle_qwen3_4b_700k/train.sh)                                                     | [DSpark](../../examples/train/qwen3_4b_bestarch/train_dspark.sh)                                             |
| ------------ | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 预测路径     | 新模型默认 TTT 7 步，每次预测 1 个 token，可改为块自回归                                                         | 每块 7 个 token，启用 Markov 和置信度头                                                                      |
| 输入融合     | [FC 后归一化](../../src/speculators/models/leagle/core.py#L739)                                                  | [复用 DFlash 的 FC 和归一化](../../src/speculators/models/dflash/core.py#L282)                               |
| 时间对齐     | [进入模型前移位](../../src/speculators/models/eagle3/data.py#L28)，辅助 HS 取前一位置，Teacher 与输入 token 同位 | [主干按锚点和块位置取 Teacher](../../src/speculators/models/dflash/core.py#L372)，受 sample_from_anchor 控制 |
| Teacher 用途 | [生成监督分布](../../src/speculators/models/leagle/objective.py#L129)，可选 Loop HS Loss，示例默认关闭           | [主干产生监督分布](../../src/speculators/models/dspark/core.py#L198)，再计算块预测及相关损失                 |
| 重点指标     | 分步准确率、后段接受长度损失、实际块宽                                                                           | 块内各位置接受率、首错位置、置信度校准                                                                       |

**缓存中保留未移位、未采样的逐 token 数据。** 目标模型权重、输入 token、位置与掩码、样本索引映射、层序和编码版本一致时，两个架构可读取同一份缓存。解码后恢复 `token_ids[T]` 与 `hidden_states[T,6,2560]`，再由[训练数据入口](../../src/speculators/train/data.py#L628)分离辅助 HS 和 Teacher。禁止提前固化 LEAGLE 移位、DSpark 锚点或某个模型的 FC 输出。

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

LEAGLE 训练默认从 `$OUTPUT_DIR/hidden_states` 取缓存，DSpark 文件后端默认从 `$DATA_PATH/hidden_states` 取缓存。复用时给两个训练进程指定同一份已校验的缓存，每种编码与校准版本使用独立目录，模型输出目录仍分开。两个脚本都有 vLLM 服务探测，完全离线时需要直接调用训练 CLI 或让脚本按需探测。

[FileTransfer.cache](../../hs_connectors/src/hs_connectors/transfer.py#L160) 直接移动生成的文件。[离线生成入口](../../src/speculators/data_generation/offline_runner.py#L46) 则直接移动或重写文件，绕过训练端 Transfer。首轮建议从同一批 BF16 文件独立转码，排除重复生成的差异。通过验证后再把编码放进生成端，避免全量 BF16 中间文件。

文件缓存与在线 HTTP 服务分开评估。[Qwen HTTP 后端](../../hs_connectors/src/hs_connectors/transfer.py) 要求生成后删除，不能直接开启缓存保留。

## 4. 实验与验收

1. **先验证文件缓存。** [LEAGLE](../../examples/train/leagle_qwen3_4b_700k/train.sh#L149) 和 [DSpark](../../examples/train/qwen3_4b_bestarch/train_dspark.sh#L97) 的新训练脚本都指定生成后删除。离线实验用独立目录，显式统一 `--hidden-states-path`。首轮 `--on-missing generate --on-generate cache`，缓存覆盖全部评测行后，复用轮改为 `--on-missing raise`。计入一次性生成成本，避免把重新提取混入读取吞吐。
2. **先测数据正确性。** 校准集与评估集分离，记录模型与校准参数哈希。比对新生成和缓存命中两条路径、token ID、层序、Teacher 位模式、样本裁剪、文档边界和两种时间对齐。压缩格式须同步适配[离线校验](../../src/speculators/data_generation/offline.py)和[缓存读取](../../hs_connectors/src/hs_connectors/transfer.py#L225)。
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
| 16×         | FP8 理想 2×，有损   |        4,160 |      4.16 |      7.38× |

1.324× 来自 [SplitZip 表 2](https://arxiv.org/html/2605.01708v4) 的 Qwen3-32B BF16 KV 实验。这里只作容量分析，Qwen3-4B Teacher HS 的可压缩性和 NPU 解码性能需要独立测量。
