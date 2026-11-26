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

## Run linter + formatter. Safe fixes are automatically applied. Unsafe ones are printed to console.
stylecheck:
	uv run ruff format
	uv run ruff check --fix
	uv run ruff check --diff --unsafe-fixes
	$(MAKE) notebook-lint
	uv run rumdl check --fix

## Check the notebooks for real errors only (syntax, undefined or unused names). The participant notebook imports
## names that only the participants' TODO code uses, so unused imports are allowed there.
notebook-lint:
	uv run ruff check notebooks/workshop_tutor.ipynb --select E9,F
	uv run ruff check notebooks/workshop.ipynb --select E9,F --ignore F401

## Run type checker with auto-fixes.
typecheck:
	uv run ty check --fix --output-format concise

## Run the fast tests.
test:
	uv run pytest

## Run all tests, including the notebook run on a CPU (downloads both datasets from Hugging Face, ~2 min).
test-slow:
	uv run pytest -m ""

## Clean the tutor notebook and regenerate the participant notebook from it.
notebooks:
	uv run -m text_classification_workshop.participant_notebook

## Fail if a notebook has outputs or the participant notebook is out of date.
notebooks-check:
	uv run -m text_classification_workshop.participant_notebook --check

.PHONY: uv-check dev dev-gpu stylecheck notebook-lint typecheck test test-slow notebooks notebooks-check
