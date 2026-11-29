## Check that uv is installed. uv checks its own version against `required-version` in pyproject.toml.
uv-check:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }

## Sync the package and the dev tools (linter, type checker, Jupyter kernel) to match uv.lock. CPU only.
dev: uv-check
	@test -d .venv || uv venv --prompt text-classification-workshop
	uv sync --locked

## Like `dev`, plus torch and transformers to run the GPU parts of the notebook locally (large download).
dev-gpu: uv-check
	@test -d .venv || uv venv --prompt text-classification-workshop
	uv sync --locked --extra gpu

## Run linter + formatter on the code and the notebooks. Safe fixes are applied. Unsafe ones are printed to console.
stylecheck:
	uv run ruff format
	uv run ruff check --fix
	uv run ruff check --diff --unsafe-fixes
	uv run rumdl check --fix

## Run type checker with auto-fixes.
typecheck:
	uv run ty check --fix --output-format concise

## Run the fast tests.
test:
	uv run pytest

## Run all tests, including both notebooks on a CPU (downloads both datasets from Hugging Face, ~1 min).
test-slow:
	uv run pytest -m ""

## Clear the outputs of the tutor notebook and regenerate the participant notebook from it.
notebooks:
	uv run python scripts/make_participant_notebook.py

## Fail if a notebook has outputs or the participant notebook is out of date.
notebooks-check:
	uv run python scripts/make_participant_notebook.py --check

.PHONY: uv-check dev dev-gpu stylecheck typecheck test test-slow notebooks notebooks-check
