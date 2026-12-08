# Train DSpark

Use `speculators train`, `python -m speculators.train`, or the compatibility entrypoint `python scripts/train.py`. Only `--speculator-type dspark` is supported on this branch.

```bash
python -m speculators.train --config run.yaml
python -m speculators.train --help
```

The typed entrypoint supports `--training-recipe legacy|upstream`; select the saved recipe when resuming. The Qwen3-4B block-15 launcher explicitly chooses `legacy` for both training recipe and loss implementation.

Core options include `--verifier-name-or-path`, `--data-path`, `--save-path`, `--block-size`, `--max-anchors`, `--num-layers`, `--target-layer-ids`, `--full-attention-indices`, `--draft-attn-impl`, `--markov-rank`, `--markov-head-type`, confidence-head options, optimizer and scheduler settings. Use `--config` for typed YAML and `--dump-config` to inspect resolved configuration.

Online training uses `--vllm-endpoint`, `--on-missing generate` and `--on-generate delete|cache`. Offline training uses previously extracted hidden states. Distributed training is launched through `torchrun`; sharding and activation checkpointing are explicit options.

The shared runtime saves commands, patches and recovery metadata. Preserve these artifacts with checkpoints.
