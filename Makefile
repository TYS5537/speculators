MDFILES := $(shell git ls-files '*.md')
PYTHON ?= python
.DEFAULT_GOAL := quality

.PHONY: lint lint-strict quality style test-fast test-drafters

# No training stack or root pytest conftest; install standalone requirements first.
test-fast:
	$(PYTHON) -c "import datasets; import numpy; import pyarrow"
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests/standalone -v

# CPU coverage for both drafters and the shared HS codecs.
test-drafters:
	PYTHONPATH=src:hs_connectors/src $(PYTHON) -m pytest --noconftest -p no:cacheprovider -o addopts='' \
		tests/unit/models/test_leagle*.py tests/unit/models/test_dspark*.py \
		tests/unit/hs_connectors/test_fp8*.py tests/unit/hs_connectors/test_speczip*.py \
		tests/integration/models/test_model_forward.py::test_speczip_training_step_cpu

# Lightweight gate: no training dependencies, no new or growing lint debt.
lint:
	$(PYTHON) tools/quality/check_lint.py
	$(PYTHON) -m ruff format --check

# Show every finding, including the documented C901 refactoring backlog.
lint-strict:
	$(PYTHON) -m ruff check
	$(PYTHON) -m ruff format --check

# run checks on all files for the repo
quality: lint
	@echo "Running quality checks"
	python -m mdformat --check $(MDFILES)
	mypy --check-untyped-defs
	$(PYTHON) tools/sync_provenance.py --check

# style the code according to accepted standards for the repo
# Note: We run `ruff format` twice. Once to fix long lines before lint check
# and again to fix any formatting issues introduced by ruff check --fix
style:
	@echo "Running style fixes"
	ruff format
	ruff check --fix
	ruff format --silent
	python -m mdformat $(MDFILES)
	$(PYTHON) tools/sync_provenance.py
