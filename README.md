# DSpark — Qwen3-4B block size 15

This branch trains and evaluates DSpark draft models. DSpark combines a DFlash backbone with a sequential Markov head and an acceptance-confidence head. DFlash implementation modules remain as internal dependencies.

## Qwen3-4B training

Use a compatible Linux/Ascend environment. Install this checkout and its hidden-state connector in the appropriate training and serving environments:

```bash
python -m pip install -e ./hs_connectors -e .
```

Edit model/data/device settings in [the DSpark launcher](examples/train/qwen3_4b_bestarch/train_dspark.sh) and [target server](examples/train/qwen3_4b_bestarch/server.sh). Start the target in one terminal, then the trainer in another after readiness:

```bash
bash examples/train/qwen3_4b_bestarch/server.sh
bash examples/train/qwen3_4b_bestarch/train_dspark.sh
```

The preset uses Qwen3-4B, the prepared 700k dataset, block size 15, 512 anchors, five full-attention draft layers, sequence length 3072 and ten epochs. AdamW uses LR 6e-4, zero weight decay, cosine scheduling and 4% warmup. The main loss is 0.1 CE + 0.9 TV. Target NPUs are 0–1 and training NPUs are 2–7; the target endpoint is port 8001.

The launchers resolve this checkout and explicitly set its source paths before Python runs. Settings are literal assignments inside each script. The trainer launches in the background and refuses an existing checkpoint/PID directory. Outputs go to `output/qwen3_4b_bestarch/dspark_bs15`. Model weights and prepared data are external inputs, not included in Git.

## Included workflows

- DSpark models, Markov/confidence heads and shared DFlash attention/loss utilities.
- Data preprocessing, response regeneration and online/offline hidden-state extraction.
- Typed YAML and legacy CLI training, distributed training, checkpoint recovery and vocabulary mapping.
- DSpark offline evaluation, vLLM serving/benchmarking and DeepSeek V4 verifier support.
- Filesystem, Mooncake and HTTP hidden-state connectors.

See the [DSpark guide](docs/user_guide/algorithms/dspark.md), [training reference](docs/cli/train.md) and [DSV4 workflow](docs/user_guide/tutorials/dspark_dsv4_bf16.md).

## Checks

```bash
python -m pip install -r tests/standalone/requirements.txt
make test-fast
python -m pip install -r tests/dspark_cpu_requirements.txt
make test-dspark
```

CPU tests do not validate Ascend/CUDA kernels or live vLLM services.

## Reproducibility

Always pass `--provenance-dir` to `scripts/launch_vllm.py`; the supplied server does so. Keep training/evaluation commands, patches and target/drafter checkpoint hashes with published results. See [AGENTS.md](AGENTS.md).

## License

Apache-2.0; see [LICENSE](LICENSE).
