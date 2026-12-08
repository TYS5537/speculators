# Train DSpark

The Qwen3-4B preset is in `examples/train/qwen3_4b_bestarch/`. Edit its `server.sh` and `train_dspark.sh` model/data/device settings, start the target service, wait for readiness, then start training.

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
# Separate terminal:
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

This preset uses block size 15, 512 anchors, five layers, ten epochs and AdamW LR 6e-4. Outputs use `output/qwen3_4b_bestarch/dspark_bs15`. Keep the server and training provenance with results. See the [CLI](../../cli/train.md) for custom YAML runs.
