# Contributing to Speculators

Thank you for considering contributing to Speculators! We welcome contributions from the community to help improve and grow this project. This document outlines the process and guidelines for contributing.

## Claiming Work

**We value your time and want to ensure your contributions have the greatest impact.**

To make the contribution process as smooth as possible, we ask that you coordinate with maintainers before diving into significant changes. This helps us:

- **Avoid duplicate effort** if someone else is already working on a similar solution.
- **Align on architecture** early on so your PR can be merged quickly.
- **Protect your time** by ensuring the proposed change fits the project’s long-term roadmap.

### How to Get Started

1. **Find or create an issue:** Check if your idea is already being discussed. If not, open a new issue to propose the change.
2. **Start a conversation:** Comment on the issue to let us know you’re interested! A brief outline of your planned approach is always helpful.
3. **Wait for the "Green Light":** A maintainer will assign the issue to you. This is our signal that the approach looks good and the "floor is yours."
4. **Build away:** Once assigned, you’re all set to begin implementation.

### When should you check in?

| **Let's chat first if...**                      | **Feel free to dive right in for...**   |
| :---------------------------------------------- | :-------------------------------------- |
| Adding new training algorithms or model support | Fixing typos or improving documentation |
| Modifying the data pipeline or CLI/API          | Small bug fixes (generally < 20 lines)  |
| Large refactors or performance optimizations    | Adding missing type annotations         |
| Changes affecting 3+ files                      | Minor dependency updates                |

*Maintainers typically respond in 2-3 business days. If you haven’t heard from us after a week, please feel free to give the thread a nudge!*

## How Can You Contribute?

There are many ways to contribute to Speculators:

- **Reporting Bugs**: If you encounter a bug, please let us know by creating an issue.
- **Suggesting Features**: Have an idea for a new feature? Open an issue to discuss it.
- **Improving Documentation**: Help us improve our documentation by submitting pull requests.
- **Writing Code**: Contribute code to fix bugs, add features, or improve performance.
- **Reviewing Pull Requests**: Provide feedback on open pull requests to help maintain code quality.

## Getting Started

### Prerequisites

Before contributing, ensure you have the following installed:

- Python 3.10 or higher
- pip (Python package manager)
- Git

### Setting Up the Repository

You can either clone the repository directly or fork it if you plan to contribute changes back:

#### Option 1: Cloning the Repository

1. Clone the repository to your local machine:

   ```bash
   git clone https://github.com/vllm-project/speculators.git
   cd speculators
   ```

#### Option 2: Forking the Repository

1. Fork the repository by clicking the "Fork" button on the repository's GitHub page.

2. Clone your forked repository to your local machine:

   ```bash
   git clone https://github.com/<your-username>/speculators.git
   cd speculators
   ```

### Installing Dependencies

To install the required dependencies for the package and development, run:

```bash
pip install -e .[dev]
```

The `-e` flag installs the package in editable mode, allowing you to make changes to the code without reinstalling it. The `[dev]` part installs additional dependencies needed for development, such as testing and linting tools.

## Code Style and Guidelines

We follow strict coding standards to ensure code quality and maintainability. Please adhere to the following guidelines:

- **Code Style**: Use [Ruff](https://github.com/astral-sh/ruff) for formatting and linting.
- **Type Checking**: Use [Mypy](https://mypy-lang.org/) for type checking.
- **Testing**: Write unit tests for new features and bug fixes. Use [pytest](https://docs.pytest.org/) for testing.
- **Documentation**: Update documentation for any changes to the codebase.

To ensure consistency and quality of the codebase, we use [ruff](https://github.com/astral-sh/ruff) for linting and styling, [mypy](https://github.com/python/mypy) for type checking, and [mdformat](https://github.com/hukkin/mdformat) for formatting Markdown files.

### Code Quality and Style

For the lightweight Python lint/format gate (no model dependencies required):

```bash
python -m pip install ruff==0.15.20
make lint
```

Ruff's version is pinned in `pyproject.toml` so local and CI checks use the same rules. `make lint` scans the whole repository and checks formatting. It permits only explicitly recorded C901 complexity entries in `scripts/quality/lint_baseline.json`, keyed by file and qualified function name, not line numbers. New findings, increased complexity, stale entries and tool failures fail the gate. When simplifying a listed function, lower its recorded complexity or remove its entry once Ruff no longer reports it. Do not refresh the baseline to absorb new warnings; it is a refactoring backlog, not a general ignore list. The baseline is currently empty, so every reported finding fails the gate. Deliberate import/API-boundary exceptions remain narrowly explained beside the code.

`make lint-strict` runs Ruff directly and currently passes without baseline exceptions. The dedicated Lint workflow runs the lightweight gate on every push and pull request. The full quality checks below also run the gate before checking Markdown and types; passing `make lint` alone does not mean those additional checks passed.

To run all quality checks (linting, formatting, type checking):

```bash
make quality
```

Local `make quality` and push checks require a clean mypy report. On pull requests, CI checks both the target commit and the proposed merge with the same dependencies. The job logs the full merge report and fails on new errors or a failed comparison. To reproduce the comparison locally, set `MYPY_BASE_DIR` to a clean copy of the target commit outside this checkout when running `make quality`.

To automatically fix style issues, use:

```bash
make style
```

### Pre-commit Hooks

We provide [pre-commit](https://pre-commit.com/) hooks that run the same linting, formatting, and type checks as `make quality` (plus a DCO sign-off hook) before each commit, so problems are caught locally instead of in CI. After installing the `[dev]` dependencies, enable them once per clone:

```bash
pre-commit install
```

The hooks then run automatically on `git commit`. To run them against all files on demand:

```bash
pre-commit run --all-files
```

To bypass the hooks for a single commit, use `git commit --no-verify`; to skip one hook, prefix the command with `SKIP=<hook-id>` (e.g. `SKIP=mypy`).

## Running Tests

For testing, we use [pytest](https://docs.pytest.org/) as our testing framework. We have different test suites for unit tests, integration tests, and end-to-end tests.

### Fast Standalone Regressions

From the repository root, run the lightweight suite before changing model or training infrastructure:

```bash
python -m pip install -r tests/standalone/requirements.txt
make test-fast
```

This discovers every `test_*.py` in `tests/standalone` using standard-library `unittest`, without importing the root pytest fixtures or installing the training stack. NumPy, datasets and PyArrow are required so the real Arrow checks are not silently skipped. The Make target checks those imports before running the suite. Lightweight packaging/TOML dependencies also check that the MMuse CPU test pins remain compatible with the upstream package requirements. Use `make test-fast PYTHON=python3` to select a different interpreter.

Without Make, run the same import check and test command directly:

```bash
python -c "import datasets; import numpy; import pyarrow"
PYTHONPATH=src python -m unittest discover -s tests/standalone -v
```

In Windows PowerShell, set `$env:PYTHONPATH = "src"` and then run `python -m unittest discover -s tests/standalone -v`. Git Bash is required for the shell wiring tests; POSIX-only process-group and permission tests skip on Windows.

Shell wiring coverage includes the shared training helpers under `examples/train/common/`. The online DSpark tests capture data-preparation, target-server and training arguments with fake commands, including edited recipes and paths with spaces. Keep hardware presets separate from experiment values and preserve each launcher's proxy, readiness, cleanup and foreground/background behavior when deduplicating scripts. New sourced shell files must use LF endings.

The `Standalone tests` GitHub workflow runs this target on Ubuntu with Python 3.10 and 3.13 for pushes and pull requests, and supports manual runs. The suite uses temporary files, local fixtures and a loopback test service; it does not download model weights or start actual training or vLLM services. It complements, but does not replace, real-model, GPU/NPU and distributed integration tests.

### MMuse CPU Model and Training Resume

With the project dependencies and pytest installed, run:

```bash
make test-mmuse
```

This entry point automatically includes `tests/unit/models/test_mmuse_*.py` and `tests/unit/train/test_mmuse_*.py`. New CPU MMuse unit-test modules following those names join the suite without another Makefile or workflow edit. Shared activation checkpointing, CLI/draft initialization, RoPE configuration, vocabulary startup and the training-resume integration test remain explicitly included. Shared model loading, verifier-weight ownership, external-checkpoint conversion, typed config and legacy/upstream recipe contracts are also included; unrelated model/service tests are not collected. Keep accelerator and external-service tests in separate integration targets.

Coverage includes architecture/configuration round trips, Correction caching and LM-head fusion, metrics, optional backbone features, parallel anchor/gradient contracts, rollout feedback/input contracts, and CLI/checkpoint overrides. It also trains a tiny real MMuse model with the production Trainer, AdamW, a linear scheduler and the single-device checkpointer. It checks that restoring an epoch-boundary checkpoint preserves model/optimizer/scheduler state and training progress, and that resumed training agrees with an uninterrupted reference run. Parameters use BF16 so the production BF16 checkpoint serialization does not introduce a separate rounding difference. Vocabulary startup also covers per-file atomic cache publication and two-rank CPU Gloo success/failure when Gloo is available. No verifier download, vLLM service or accelerator is required. This is a deterministic training-resume check, not a claim of exact FP32 master-weight, mid-epoch, validation/best-checkpoint or distributed replay.

The `MMuse CPU tests` GitHub workflow runs this target separately from the fast standalone suite. It uses Python 3.12 and the numerical CPU baseline in `tests/mmuse_cpu_requirements.txt`, shared with the local installation command. The Torch/Transformers pins must satisfy the upstream ranges in `pyproject.toml`; the standalone suite checks this after dependency updates. This is not a GPU/NPU or dependency-version compatibility matrix. To reproduce it on Linux, install uv and run:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
UV_TORCH_BACKEND=cpu uv pip install ./hs_connectors . -r tests/mmuse_cpu_requirements.txt
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 make test-mmuse
```

The target uses `--noconftest` to avoid importing unrelated end-to-end service fixtures. It imports real model and training modules, rather than extracting their source. Normal Linux imports are required because the training stack's hidden-state connector imports `fcntl`; native Windows is not a supported environment for this target.

### Offline Evaluation Boundaries

The existing `scripts/evaluate/dspark_offline_eval.py` command remains the entry point for DSpark/MMuse evaluation. Backend-specific model loading, decoding, verification and per-request timing remain in that script. The lightweight `src/speculators_eval/` package owns the backend-independent parts:

- `data.py`: dataset discovery, stable identities, deterministic sample caps, prompt formatting and sample sharding.
- `reporting.py`: acceptance counters, weighted summaries, shared base-speedup calculation and CSV/JSON artifacts.
- `parallel.py`: worker arguments, device-isolated child launch, failure cleanup and shard aggregation. The caller supplies the original script entrypoint.

Keep these modules independent of `speculators`, Torch and Transformers imports: the parent process must be able to inspect data and launch workers without initializing model backends. The script re-exports its existing data/reporting helpers for compatibility. New integrations should import their owning modules; tests should patch dependencies where they are used, not the compatibility aliases.

Within the script, `_prepare_target_backend` validates the target/transport and publishes backend metadata before `_run` chooses parent-worker dispatch or local execution. `_load_evaluation_models` retains the backend-import and seeding order; `_load_evaluation_draft` owns config binding, overrides, vocabulary checks and precision, while `_load_dsv4_target` constructs remote clients and tokenization. `_log_loaded_draft` validates/reports the sequential head before `_evaluate_loaded_models` constructs runners and executes the dataset loop. The named setup/model records hold references only. `run` still owns one `ExitStack`: each DSV4 client is registered immediately and remains open through result writing; setup errors, evaluation errors and interrupts unwind in reverse acquisition order. Do not move model loading ahead of worker dispatch or close clients inside the initialization helpers.

For each dataset, `_evaluate_dataset` keeps selection/sharding and generation in order. `_warmup_dataset` owns paired draft/base warmup and the subsequent device sync/RNG reset, including when the warmup count or shard is empty. `_log_dataset_progress` reports a caller-timed snapshot without reading the clock or mutating counters. Unpaired runs still use the outer wall-clock interval; paired runs accumulate only synchronized generation times. Keep progress creation, prompt formatting, artifact collection and log cadence at their existing timing boundaries. Both local rows and worker aggregation use `reporting.add_base_speedup_metrics`; aggregation retains its slowest-worker time and zero-base-time guard. Do not sum worker elapsed times or include warmup tokens.

`verify_draft_tokens` owns input checks, the target forward, diagnostic truncation and replacement/bonus sampling. `_compute_draft_acceptance` computes full-proposal acceptance and support statistics; `_accepted_stop_prefix_length` locates the first stop only within accepted draft tokens, excluding the anchor and rejected suffix. The prefix mask stays full-width while probability diagnostics may be truncated. Preserve the uniform draw for every proposed position, even in greedy mode, and the continuation draw after an accepted stop: the outer decoder drops that token, but the draw remains part of the RNG contract. Missing/invalid draft probabilities still fail after the target forward; size/anchor checks precede it.

`make test-fast` includes package/import boundaries and worker lifecycle checks. It also tests the complete evaluator startup with fake backends, covering preflight errors, HF/DSV4 arguments, reference/block and file/HTTP modes, parent/worker dispatch, partial client acquisition, interrupts and cleanup failures. Real-tensor dtype tests call the draft-loading helper directly rather than extracting source statements from `_run`. Dataset-loop tests use deterministic clocks and fake runners to cover warmup/generation ordering, timing boundaries, progress logging, source indices, empty shards, artifacts, zero denominators and partial-pair errors. With the CPU model dependencies installed, also run the evaluator regressions:

```bash
PYTHONPATH=src:hs_connectors/src python -m pytest --noconftest -p no:cacheprovider -o addopts='' tests/unit/evaluate/test_dspark_offline*.py tests/unit/evaluate/test_dsv4_offline_target.py tests/unit/evaluate/test_dsv4_block_connector.py
```

Verifier tests cover branch outputs, FP32/FP16/BF16 logits, temperature modes, stop/rejection positions, residual fallback, validation order and exact CPU RNG state. The decoding-loop and DSV4 reference/block tests additionally cover output budgets, committed tokens, cache cropping and context updates.

These checks preserve sample selection, proposal/acceptance math, output schemas and launch arguments. They do not replace real NPU/vLLM integration checks.

### Response Regeneration Boundaries

The compatibility script `scripts/response_regeneration/script.py` keeps its existing CLI and boundary-sample format. The upstream `speculators.cli.regenerate_responses` command is a separate implementation with different options/output handling; do not silently route one through the other.

Within the compatibility script, `_regeneration_sampling_params` copies sampling options and applies thinking overrides, `_chat_completion_payload` preserves script-owned request fields, and `_next_cached_tool_result` pairs one generated call with one cached source result. Tool calls are never executed. The async `regenerate_conversation` loop still commits each valid sample before checking whether a tool result can be paired. Missing results, parallel calls and name mismatches keep that call sample but truncate all remaining turns. A cached result with `content=None` is not the same as a missing result.

Retry/backoff stays in `_post_chat` via the shared `with_retries` decorator, not around the conversation loop. `worker` writes samples only after regeneration finishes, including clean truncation; a regeneration failure writes only an error record with the count of completed generations. Cancellation propagates while finishing the queue item. Successful request statistics include retry latency; completion-token totals count the published samples, not failed conversations.

Run the compatibility and upstream regressions together with CPU dependencies:

```bash
PYTHONPATH=src:hs_connectors/src python -m pytest --noconftest -p no:cacheprovider -o addopts='' tests/unit/scripts/test_response_regeneration.py tests/unit/scripts/test_response_regeneration_contracts.py tests/unit/scripts/test_upstream_response_regeneration.py
```

These tests use fake HTTP responses and no network. They cover payload ownership, thinking options, sequential tool chains, boundary snapshots, resume identities, partial failures, request retries, statistics and cancellation/queue cleanup.

### Running All Tests

To run all tests:

```bash
python -m pytest tests/
```

### Running Specific Tests

- Unit tests (focused on individual components with mocking):

  ```bash
  python -m pytest tests/unit
  ```

- Integration tests (focused on interactions between components ideally without mocking):

  ```bash
  python -m pytest tests/integration
  ```

- End-to-end tests (focused on the entire system and user interfaces):

  ```bash
  python -m pytest tests/e2e
  ```

### Running Tests with Coverage

To ensure your changes are covered by tests, run:

```bash
python -m pytest tests/unit --cov=speculators --cov-report=html
```

Review the coverage report to confirm that your new code is adequately tested.

## DCO Signoff

We require a DCO signoff for all commits. For more information, see the [DCO Signoff](https://cert-manager.io/docs/contributing/sign-off/) documentation.

```bash
# Sign off a commit as you're making it
git commit --signoff -m "my commit"

# Add a signoff to the last commit you made
git commit --amend --signoff

# Rebase your branch against master and sign off every commit in your branch
git rebase --signoff master
```

## Submitting Changes

1. **Create a Branch**: Create a new branch for your changes:

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Make Changes**: Implement your changes in the appropriate files. Commit your changes with clear and descriptive commit messages.

3. **Update Documentation**: Update or add documentation to reflect your changes. This includes updating README files, docstrings, and any relevant guides.

4. **Run Tests and Quality Checks**: Before submitting your changes, ensure all tests pass and code quality checks are satisfied:

   ```bash
   make quality
   ```

5. **Push Changes**: Push your branch to your forked repository (if you forked):

   ```bash
   git push origin feature/your-feature-name
   ```

6. **Open a Pull Request**: From the fork repository, use the contribute button to open a pull request to the original repository's main branch. Provide a clear description of your changes and link any related issues.

## Reporting Issues

If you encounter a bug or have a feature request, please open an issue on GitHub. Include as much detail as possible, such as:

- Steps to reproduce the issue
- Expected and actual behavior
- Environment details (OS, Python version, etc.)

## Community Standards

We are committed to fostering a welcoming and inclusive community. Please read and adhere to our [Code of Conduct](https://github.com/vllm-project/speculators/blob/main/CODE_OF_CONDUCT.md).

## Additional Resources

- [CODE_OF_CONDUCT.md](https://github.com/vllm-project/speculators/blob/main/CODE_OF_CONDUCT.md): Our expectations for community behavior.
- [Makefile](https://github.com/vllm-project/speculators/blob/main/Makefile): Quality check and style commands.

## License

By contributing to Speculators, you agree that your contributions will be licensed under the [Apache License 2.0](https://github.com/vllm-project/speculators/blob/main/LICENSE).
