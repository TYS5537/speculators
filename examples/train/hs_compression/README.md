# Qwen3-4B 隐藏状态生成与离线训练

在仓库根目录运行。LEAGLE 和 DSpark 共用同一份数据。根据输入选择一个生成入口，完成后再训练。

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

[LEAGLE](train_leagle.sh) 脚本顶部可调两个优化总开关、分块重计算、缓存、FSDP 和 Ascend C 融合损失。新训练默认开启两个优化组，关闭 FSDP 和全局激活重计算。要手动选择组内单项，请把对应总开关显式设为空字符串。

新训练和续训默认开启 Ascend C 融合损失。使用稠密 Teacher 监督时请先加载 CANN 环境，Top-K 监督会跳过该算子。可设置 `LEAGLE_ASCEND_VECTOR_LOSS=0` 关闭。

压缩参数、优化开关示例及断点续训见 [HS 压缩指南](../../../docs/user_guide/hs_compression.md)。
