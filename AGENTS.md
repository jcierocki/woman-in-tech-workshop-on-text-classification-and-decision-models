# Agent instructions

## Repository layout

- `notebooks/workshop_tutor.ipynb` is the single source of truth of the workshop. Edit only this notebook.
- `notebooks/workshop.ipynb` is generated from it by `make notebooks`. Never edit it by hand.
- `src/text_classification_workshop/` holds the notebook's plumbing: data, metrics, self-checks, scoreboard, plots. The teaching code (models, prompts, TODOs) stays in the notebook, so participants can read it.
- The package must keep running on Google Colab: no new heavy dependencies, lower version bounds only, and `torch` / `transformers` stay optional (`gpu` extra; Colab has them preinstalled).

## Notebook rules

- Mark solutions in code cells with `### BEGIN SOLUTION` / `### END SOLUTION`, followed by a `### STUB <code>` line for the participant version.
- Mark tutor notes in markdown cells with `<!-- BEGIN SOLUTION -->` / `<!-- END SOLUTION -->`.
- Commit notebooks without outputs. `make notebooks` cleans the tutor notebook and regenerates the participant notebook.
- The data builders, seeds and the test-set md5 values must stay identical to the reference runs. If a change alters them, update `EXPECTED_TEST_MD5` and the static reference results together, after a new measured Colab run.

## Tooling

- Run Python only through `uv run`. Prefer module syntax: `uv run -m text_classification_workshop.participant_notebook`.
- Add dependencies only with `uv add ...`. Never use `pip`.
- After each code change, run `make stylecheck`, `make typecheck` and `make test`. Fix all errors before you finish.
- After each notebook change, run `make notebooks`.

## Python code

### Typing

- The package supports Python 3.12+ (Colab), and development uses Python 3.13. Do not use `from __future__ import annotations`.
- Do not quote types. Write `x: MyType`, not `x: "MyType"`.
- Do not use `object` in type annotations. For arbitrary types, use generics (`def f[T](x: T) -> T`). Use `typing.Any` only as a last resort.
- For badly annotated third-party libraries, use `typing.cast()`.
- Use `# ty: ignore[<rule>]` only for deliberate exceptions. Never use it just to hide a new diagnostic.

### Naming

- Use self-documenting names for functions, methods, variables, and classes. Long names are fine.
- Start function and method names with a verb. Exception: names that the notebook already uses and that participants see (`static`, `scoreboard`, `need`, `todo`).
- Prefix module-internal functions and constants with `_`.

### Code Structure

- Prefer dataclasses or `TypedDict` over classes with a large custom `__init__()`.
- Always use `@dataclass(slots=True)`. Add `frozen=True` when possible.

### Collections

- To apply an existing function to a collection, use `map()` instead of a comprehension: `list(map(rec_json, records))`.
- If a collection is iterated only once, do not build it. Use a generator instead.

### Libraries

- Use the stdlib `json`: the test-set fingerprint depends on its exact output, and Colab has no `orjson` by default.

### Docstrings and comments

- Keep docstrings short. Skip `Args:` and `Returns:` for simple functions with one argument.
- Every TODO in the package needs a GitHub issue number: `# TODO(#12): <description>`. The `# TODO n.m` cells of the notebook are exercises, not code TODOs.

## Writing

Applies to READMEs, notebook text, docstrings, comments, issues, and PR descriptions.

- Use simple technical English that non-native speakers can read. Use short sentences.
- No fancy wording or marketing style. Use standard industry terms and acronyms instead of long descriptions.
- Assume the reader has little or no context. Do not skip steps in reasoning. Give the minimum context needed and link to sources.
- The repository is public: never add internal company names, URLs, hostnames, registries or credentials.
