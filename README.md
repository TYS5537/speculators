<div align="center">

<picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/branding/speculators-logo-white.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/branding/speculators-logo-black.svg" />
    <img alt="Speculators logo" src="docs/assets/branding/speculators-logo-black.svg" height="64" />
  </picture>

</div>

# Speculators for LEAGLE and DSpark

This branch trains and evaluates draft models for speculative decoding. The target model provides hidden states during training and verifies draft tokens during inference.

| Drafter                                        | How it proposes tokens                                                                 | Start here                                                                                                                                       |
| ---------------------------------------------- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| [LEAGLE](docs/user_guide/algorithms/leagle.md) | Reuses decoder layers across loops and generates one token or a short block at a time. | [Qwen3-4B training scripts](examples/train/leagle_qwen3_4b_700k/) and [offline evaluation](examples/evaluate/leagle_qwen3_4b_700k.sh)            |
| [DSpark](docs/user_guide/algorithms/dspark.md) | Drafts a block in parallel with a Markov head and per-position confidence scores.      | [Qwen3-4B training script](examples/train/qwen3_4b_bestarch/train_dspark.sh) and [offline evaluation](examples/evaluate/dspark_offline_jsonl.sh) |

## Get started

Use a Python 3.10+ environment for training. Install this checkout and its local hidden-state connectors from the repository root.

```bash
python -m pip install -e ./hs_connectors -e .
python -m speculators.train --help
```

1. [Prepare data and train a draft](docs/user_guide/tutorials/train.md). Use a separate environment for the vLLM target service.
2. [Generate a compressed SpecZip cache or convert existing BF16 files](docs/user_guide/hs_compression.md) for LEAGLE and DSpark. Set `SPECZIP_CODEC` on the target server and pass the same file to `generate-offline-data --speczip-codec`. The teacher defaults to BF16. To quantize it, add `--teacher-compression fp8` during calibration.
3. [Evaluate acceptance length](docs/user_guide/tutorials/evaluating_performance.md). Use the offline evaluator for LEAGLE. For DSpark, see [serving with vLLM](docs/user_guide/tutorials/serve_vllm.md).

For Qwen3-4B, [resample raw chats and save full BF16 hidden states](examples/train/leagle_qwen3_4b_700k/resample_and_generate.sh) or [generate a SpecZip cache from prepared data](examples/train/leagle_qwen3_4b_700k/generate.sh). Both [DSpark](examples/train/qwen3_4b_700k_offline/train_dspark.sh) and [LEAGLE](examples/train/qwen3_4b_700k_offline/train_leagle.sh) can train offline on either output. Set `RESAMPLED_DIR` when training on resampled chats.

For larger targets see the [DSpark DSV4 guide](docs/user_guide/tutorials/dspark_dsv4_bf16.md), [Kimi K3 example](examples/train/kimi_k3_dspark/README.md) and [multi-node training guide](docs/user_guide/tutorials/multi_node_training.md).

When invoking `scripts/launch_vllm.py`, pass `--provenance-dir` with the associated run directory. Include the training, evaluation and server commands, checkpoint hashes and patches when publishing results.

## Project

See the [documentation](docs/index.md), [contribution guide](CONTRIBUTING.md) and [Apache 2.0 license](LICENSE).

## Cite

If you find Speculators helpful in your research or projects, please consider citing it:

```bibtex
@misc{speculators2025,
  title={Speculators: A Unified Library for Speculative Decoding Algorithms in LLM Serving},
  author={Red Hat},
  year={2025},
  howpublished={\url{https://github.com/vllm-project/speculators}},
}
```
