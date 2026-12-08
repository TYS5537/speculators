# DSpark with a DeepSeek V4 verifier

Use `examples/train/dspark_dsv4_flash_bf16_server.sh` to run the target extraction service and `examples/train/dspark_dsv4_flash_bf16_trainer.sh` on the training host. The historical filenames refer to BF16 hidden-state transport; target weight precision is configured separately.

Configure the local verifier checkpoint, prepared Arrow data, target endpoint, devices, and file or authenticated HTTP transport before starting. The trainer uses the DSpark Markov/confidence heads and the Qwen3-style draft decoder in `examples/train/dsv4_flash_dense_config.json`. Ordered target feature layers and the final teacher slot must match the server contract.

The retained DSV4 preset uses block size 7, 512 anchors, ten epochs, Muon LR 4.5e-5 and linear scheduling. This is a separate preset from the Qwen3-4B AdamW block-size-15 run. Outputs use `output/dspark_dsv4_flash`. The server and trainer must use the same target weights/tokenizer and compatible Ascend runtime.

Use `examples/train/dspark_dsv4_training_smoke.sh` for a short fresh/resume check before full training. For evaluation use `examples/evaluate/dspark_dsv4_offline_eval.sh` or `dspark_dsv4_single_eval.sh`. Preserve the target contract, training/evaluation commands, patches and checkpoint hashes with results.

See [transport tuning](dsv4_hs_transport_tuning.md) for HTTP transfer settings. These checks do not substitute for live hardware validation.
