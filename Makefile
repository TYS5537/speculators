MDFILES := $(shell find . -name "*.md" -not -path "./.venv/*" -not -path "./build/*" -not -path "./.pytest_cache/*")
PYTHON ?= python
export PYTHONPATH := $(CURDIR)/src:$(CURDIR)/hs_connectors/src
.DEFAULT_GOAL := quality

.PHONY: lint lint-strict quality style test-fast test-dspark

test-fast:
	$(PYTHON) -m unittest discover -s tests/standalone -v

test-dspark:
	$(PYTHON) -m pytest -p no:cacheprovider -o addopts='' -m 'not network' tests/unit

# Lightweight gate: no training dependencies, no new or growing lint debt.
lint:
	$(PYTHON) scripts/quality/check_lint.py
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
	python scripts/sync_provenance.py --check

# style the code according to accepted standards for the repo
# Note: We run `ruff format` twice. Once to fix long lines before lint check
# and again to fix any formatting issues introduced by ruff check --fix
style:
	@echo "Running style fixes"
	ruff format
	ruff check --fix
	ruff format --silent
	python -m mdformat $(MDFILES)
	python scripts/sync_provenance.py
