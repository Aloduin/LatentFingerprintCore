# Repository Guidelines

## Project Structure

Keep reusable code in `src/latent_fingerprint_core/`. Dataset adapters, the shared sample schema, preprocessing, and split logic live in `data/`. The `models/` package groups classical, minutiae, and deep matchers. Use `evaluation/` for metrics and `fusion/` for score calibration and combination.

Keep command-line entry points in `scripts/` and experiment settings in `configs/`. When adding a dataset, register its adapter in `data/adapters/` and document filename rules and provenance in `docs/DATASETS.md`. Keep biometric images, checkpoints, and generated files under `outputs/` or outside the repository.

## Setup and Development Commands

Run these commands from the repository root in an activated Python 3.11+ virtual environment.

- `python -m pip install -e ".[dev]"` installs the package in editable mode with pytest and Ruff.
- `python -m pytest -q` runs the test suite.
- `python -m ruff check src scripts tests` checks Python code for lint errors.

For a local SOCOFing run, set `dataset.root` in `configs/socofing_base.yaml` to the directory containing `Real/` and `Altered/`. Generate the manifest, splits, and evaluation pairs before running the classical baseline.

```sh
python scripts/prepare_socofing.py --config configs/socofing_base.yaml
python scripts/run_classical_baseline.py --config configs/baseline_local.yaml
```

## Coding Style

Use four-space indentation and follow Ruff’s 100-character line length setting in `pyproject.toml`. Use `snake_case` for modules, functions, and variables and `PascalCase` for classes. Add type hints to public functions.

## Testing Guidelines

Name pytest files `tests/test_*.py` and functions `test_*`. Follow `tests/test_core.py` by using synthetic manifests and ridge images so tests run without external datasets. No minimum coverage percentage is configured.

For split changes, verify that no subject appears in multiple splits. For matcher comparisons, reuse the same verification pairs and preserve score alignment. Tune fusion weights on validation data only.

## Experiments

Read the [experiment index](docs/experiments/README.md) before claiming work. Update the handoff after each run.

## Commits and Pull Requests

Keep each commit focused on one change and its tests. Use `type(scope): summary` with an optional scope and an imperative English summary. Choose `feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `build`, `ci`, or `chore`. Example: `fix(data): exclude duplicate SOCOFing captures`. Explain breaking changes and migration steps in the body.

Use the same format for PR titles. Describe the problem and solution, link related issues when available, and report checks and skipped steps. Run pytest and Ruff for Python changes. For benchmark claims, include the dataset, protocol, config, seed, sample or pair count, and before-and-after metrics. Flag protocol changes that prevent direct comparison.
