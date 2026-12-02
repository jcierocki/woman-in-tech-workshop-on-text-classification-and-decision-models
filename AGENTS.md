# Agent instructions

## Repository layout

- `notebooks/workshop_tutor.ipynb` is the single source of truth of the workshop. Edit only this notebook.
- `notebooks/workshop.ipynb` is generated from it by `make notebooks`. Never edit it by hand.
- `src/text_classification_workshop/` holds the notebook's plumbing: data, metrics, self-checks, scoreboard, plots. The teaching code (models, prompts, TODOs) stays in the notebook, so participants can read it.
- `config.py` holds the values that the organisers can tune (models, servers, API, run limits, names of the environment variables). `reference_run.py` holds the values fixed by the measured reference runs (pinned revisions, test-set md5 values, task definition, label curve). `reference_run.py` imports `config.py`, never the other way round.
- `scripts/make_participant_notebook.py` is a dev tool. It is not part of the package that Colab installs.
- The package has no global state. Helpers get the tasks (`SPAM_TASK`, `ROUTE_TASK`), the `Scoreboard` (`board`) and the run mode as arguments.
- The package must keep running on Google Colab: no new heavy dependencies, lower version bounds only, and `torch` / `transformers` stay optional (`gpu` extra; Colab has them preinstalled).

## Notebook rules

- Mark solutions in code cells with `### BEGIN SOLUTION` / `### END SOLUTION`, followed by a `### STUB <code>` line for the participant version.
- The stub of a function TODO is a pair of `#### TODO ####` lines with the shape of the answer between them (`return ...`, or the object with its type and `...`). Never `raise NotImplementedError`: a result that is `None`, `...` or empty counts as not done, and the reference answer is used.
- Mark tutor notes in markdown cells with `<!-- BEGIN SOLUTION -->` / `<!-- END SOLUTION -->`.
- A function TODO has a decorator: `@with_reference_fallback("3.1", reference_macro_f1, check=check_macro_f1)`. It runs the self-check when the cell runs, and later calls fall back to the reference answer if the function is not done. The reference answer has the same signature (parameter names and types) as the participant's function. Value TODOs use `value_or_placeholder(...)` where the value is used.
- Every function in the notebook has type annotations (ruff enforces them). The transformers types (`PreTrainedModel`, `PreTrainedTokenizerBase`, `BatchEncoding`) are `None` on a CPU-only setup, so use only them, not `torch.*`, in the annotations of the GPU functions.
- A GPU step runs through `run_gpu_step(RUN_MODE, name, function, *args, **kwargs)`: it is skipped in "results" mode, and a failure does not stop "Run all".
- The GPU code must run on both devices: CUDA (Colab T4) and MPS (Apple Silicon). Use `DEVICE`, `USE_MIXED_PRECISION`, `get_micro_batch_size(...)` and `get_padding_bucket(...)` from `gpu.py`. Never write `"cuda"` or `.cuda()` in a cell.
- A change for MPS must leave the CUDA path numerically identical, because the reference results are T4 runs.
- A model that runs outside the notebook kernel (D3 and Qwen3.5 in a local `vllm-metal` server, or a hosted API) is called through LiteLLM, with the helpers of `model_server.py` (`ask_decision_model`, `get_next_token_logprobs`). A model is a mapping of LiteLLM arguments in `config.py`, for example `D3_LOCAL_MODEL`. Do not add another HTTP client for model calls. A step that calls a hosted API uses `resolve_api_run_mode(...)`, so it is skipped without an API key. Never write an API key into a file of the repository: keys come from the Colab secrets, the environment, or an untracked `.env` file. Its step uses `resolve_server_run_mode(...)`, so it is skipped when the server does not serve that model. All servers share `MODEL_SERVER_PORT`, so that only one runs at a time.
- `mlx` and `mlx-lm` exist only on Apple Silicon (`mlx` extra). Only `mlx_llm.py` imports them, at module level, so that the type checker sees their types. Import `mlx_llm` itself only inside a code path that runs on Apple Silicon (the notebook does it in `load_llm`).
- `mlx` is typed, `mlx-lm` only in part: use `typing.cast()` for the untyped calls (tokenizer methods, calling the model), not `Any`.
- Commit notebooks without outputs. `make notebooks` clears the tutor notebook and regenerates the participant notebook.
- The data builders, seeds and the test-set md5 values must stay identical to the reference runs. If a change alters them, update `EXPECTED_TEST_MD5` and `resources/reference_results.csv` together, after a new measured Colab run.

## Tooling

- Run Python only through `uv run`, e.g. `uv run python scripts/make_participant_notebook.py`.
- Add dependencies only with `uv add ...`. Never use `pip`.
- After each code change, run `make stylecheck`, `make typecheck` and `make test`. Fix all errors before you finish.
- After each notebook change, run `make notebooks`. `make test-slow` runs both notebooks on a CPU.

## Python code

### Typing

- The package supports Python 3.12+ (Colab), and development uses Python 3.13. Do not use `from __future__ import annotations`.
- Do not quote types. Write `x: MyType`, not `x: "MyType"`.
- Do not use `object` in type annotations. For arbitrary types, use generics (`def f[T](x: T) -> T`). Use `typing.Any` only as a last resort.
- Annotate arrays as `np.ndarray`. No type aliases for array shapes or dtypes.
- For badly annotated third-party libraries, use `typing.cast()`.
- Use `# ty: ignore[<rule>]` only for deliberate exceptions. Never use it just to hide a new diagnostic.

### Naming

- Use self-documenting names for functions, methods, variables, and classes. Long names are fine.
- Start function and method names with a verb (`show_...`, `run_...`, `check_...`, `get_...`). The exercise functions that participants write keep the names that the TODO cells give them.
- Prefix module-internal functions and constants with `_`.

### Code Structure

- Prefer dataclasses or `TypedDict` over classes with a large custom `__init__()`.
- Always use `@dataclass(slots=True)`. Add `frozen=True` when possible.

### Collections

- To apply an existing function to a collection, use `map()` instead of a comprehension: `list(map(spam_record_to_json, records))`.
- If a collection is iterated only once, do not build it. Use a generator instead.

### Libraries

- Use the stdlib `json`: the test-set fingerprint depends on its exact output, and Colab has no `orjson` by default.

### Docstrings and comments

- Write a docstring only when the name and the types do not say it already. Keep it to one or two lines. No `Args:` / `Returns:` sections.
- Comments explain why, not what. No section-banner comments.
- No inline `noqa` with an explanation. Put a real exception in `pyproject.toml` with one reason.
- Every TODO in the package needs a GitHub issue number: `# TODO(#12): <description>`. The `# TODO n.m` cells of the notebook are exercises, not code TODOs.

## Writing

Applies to READMEs, notebook text, docstrings, comments, issues, and PR descriptions.

- Use simple technical English that non-native speakers can read. Use short sentences.
- No fancy wording or marketing style. Use standard industry terms and acronyms instead of long descriptions.
- Assume the reader has little or no context. Do not skip steps in reasoning. Give the minimum context needed and link to sources.
- The repository is public: never add internal company names, URLs, hostnames, registries or credentials.
