# Contributing

Install the local workspace packages from the repository root.

```bash
python -m pip install -e ./hs_connectors -e ".[dev]"
make test-fast
make test-drafters
```

Run `make lint` for Python checks and `mkdocs build` to check the documentation. The [contribution guide](../../CONTRIBUTING.md) describes standalone tests and the boundary between shared evaluation utilities and backend-specific code.

For a change to training data or codecs, check both generated and cached reads. Verify token IDs, auxiliary layer order, teacher alignment and the training loss on a small fixture before measuring [runtime](../user_guide/tutorials/runtime_optimization.md).
