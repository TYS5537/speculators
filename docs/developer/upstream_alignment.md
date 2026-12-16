# Training recipes

Use `python -m speculators.train` or `speculators train` when starting new experiments. Select `--training-recipe upstream` or `--training-recipe legacy` explicitly when reproducing older runs. YAML values and CLI flags can override the recipe defaults.

The Qwen3-4B LEAGLE launcher selects the upstream recipe with the legacy loss implementation. The Qwen3-4B DSpark launcher selects the legacy recipe and loss implementation. Both specify AdamW and a CE/TV mixture. Inspect the saved `run.yaml` and `train_command.txt` before comparing runs.

To resume, keep the original model configuration, parameter groups, optimizer and scheduler. Use a fresh output directory when switching recipes. When adapting a backend, keep the launcher and trainer flags aligned and verify both new and cached rows.

## Reproducibility

Pass `--provenance-dir` when running `scripts/launch_vllm.py`. Keep the model hashes, training and evaluation commands and patches with published checkpoints and results. See the [training guide](../user_guide/tutorials/train.md) for the artifact list.
