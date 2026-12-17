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

以下两个入口默认都使用 8 张 NPU，请分开运行。

```bash
bash examples/train/hs_compression/train_dspark.sh
bash examples/train/hs_compression/train_leagle.sh
```

两个训练入口共用 [qwen3_4b_offline.sh](qwen3_4b_offline.sh)。压缩参数、抽样和断点续训见 [HS 压缩指南](../../../docs/user_guide/hs_compression.md)。
