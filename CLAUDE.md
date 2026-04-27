# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install
uv pip install -e ".[dev]"
pre-commit install

# Lint and type-check
make lint          # ruff check src tests scripts && mypy src

# Tests
make test          # all tests
make test-unit     # pytest tests/unit

# Run a single test
pytest tests/unit/path/to/test_file.py::test_name

# Pipeline
python -m lifeline run --stage data_understanding
```

## Architecture

This is a CRISP-DM survival-analysis ML pipeline predicting waitlist time-to-death for organ transplant candidates. Currently in the **business understanding and data understanding** phases.

### Pipeline stages (sequential, in order)
`cohort_label → eda_temporal → cleaning → timeseries_builder → modeling_strategy → training → evaluation → interpretability → monitoring`

### Key directories
- `src/lifeline/common/` — logging, path resolution, exceptions
- `src/lifeline/data/` — cohort, labels, splits

### Data tiers
`data/external/` → `data/interim/` → `data/processed/` → `data/artifacts/`

Large files tracked with DVC. No PHI may be committed to version control.

### Notebooks
Exploratory use only — they cannot be imported by `src/`. Clear outputs before committing; finalized logic must live in `src/lifeline/`.
