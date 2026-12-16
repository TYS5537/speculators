# Getting started

A draft proposes tokens for the target model to verify. Start with [LEAGLE or DSpark](algorithms/index.md), a target checkpoint and examples of responses produced by that target.

## Install from this checkout

Run these commands from the repository root on a Linux training host. Use Python 3.10 or newer and select accelerator packages compatible with the host.

```bash
python -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e ./hs_connectors -e .
python -m speculators.train --help
```

For the target service, open a separate terminal at the repository root. On a CUDA host, install vLLM and the local connector package in a second environment.

```bash
python -m venv .venv-vllm
source .venv-vllm/bin/activate
python -m pip install "vllm>=0.27.1" -e ./hs_connectors
```

For Ascend, use a matching PyTorch, torch-npu and vLLM-Ascend stack. The [DSV4 instructions](tutorials/dspark_dsv4_bf16.md) describe the experimental A3 setup. Install the experiment tracker used by your recipe in the training environment.

## First experiment

Follow [Train a speculator](tutorials/train.md) to prepare a small dataset and capture its hidden states. Before scaling up, compare the [cache size](tutorials/train.md#estimating-disk-space-requirements) with available storage and run an [offline acceptance check](tutorials/evaluating_performance.md).
