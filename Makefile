## Check that uv is installed. uv checks its own version against `required-version` in pyproject.toml.
uv-check:
	@command -v uv >/dev/null 2>&1 || { echo "uv is not installed. See https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }

## Sync the package and the dev tools (linter, type checker, Jupyter kernel) to match uv.lock. CPU only.
dev: uv-check
	@test -d .venv || uv venv --prompt text-classification-workshop
	uv sync --locked

## Like `dev`, plus torch and transformers to run the GPU parts of the notebook locally: a CUDA GPU or an
## Apple Silicon Mac (large download).
dev-gpu: uv-check
	@test -d .venv || uv venv --prompt text-classification-workshop
	uv sync --locked --extra gpu

## Like `dev-gpu`, plus mlx-lm, to run Qwen3.5 inside the notebook kernel on an Apple Silicon Mac (`MAC_LLM`).
dev-mlx: uv-check
	@test -d .venv || uv venv --prompt text-classification-workshop
	uv sync --locked --extra gpu --extra mlx

## Apple Silicon only: start the vllm-metal server with the D3 decision model for the notebook. Stop it with Ctrl+C.
serve-d3: uv-check
	uv run python scripts/serve_model.py d3

## Apple Silicon only: start the vllm-metal server with Qwen3.5-4B. QWEN_BUILD=mxfp4 needs 2 GB less memory
## (for a Mac with 18 GB or less) and loses about 6 points of routing accuracy. Stop it with Ctrl+C.
QWEN_BUILD ?= mxfp8
serve-qwen: uv-check
	uv run python scripts/serve_model.py qwen --qwen-build $(QWEN_BUILD)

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

.PHONY: uv-check dev dev-gpu dev-mlx serve-d3 serve-qwen stylecheck typecheck test test-slow notebooks notebooks-check
