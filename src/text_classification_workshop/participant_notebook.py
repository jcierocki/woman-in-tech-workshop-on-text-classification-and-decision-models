"""Generate the participant notebook from the tutor notebook, and check that both are clean.

The tutor notebook is the single source of truth. It marks solutions like this:

- Code: lines between `### BEGIN SOLUTION` and `### END SOLUTION` are removed. A line `### STUB <code>` becomes
  `<code>` (same indentation).
- Markdown: everything between `<!-- BEGIN SOLUTION -->` and `<!-- END SOLUTION -->` is removed. A cell that becomes
  empty is dropped.

Outputs, execution counts and widget state are removed from both notebooks.

Usage:
    uv run -m text_classification_workshop.participant_notebook           # write notebooks/workshop.ipynb
    uv run -m text_classification_workshop.participant_notebook --check   # fail if it is out of date
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

type Notebook = dict[str, Any]
type Cell = dict[str, Any]

TUTOR_PATH = Path("notebooks/workshop_tutor.ipynb")
PARTICIPANT_PATH = Path("notebooks/workshop.ipynb")

_BEGIN_CODE = "### BEGIN SOLUTION"
_END_CODE = "### END SOLUTION"
_STUB = re.compile(r"^(\s*)### STUB ?(.*)$")
_MD_SOLUTION = re.compile(r"<!-- BEGIN SOLUTION -->.*?<!-- END SOLUTION -->\n?", re.DOTALL)
_LEFTOVER_MARKERS = ("BEGIN SOLUTION", "END SOLUTION", "### STUB")


class SolutionMarkerError(ValueError):
    """A solution block is not closed, or markers are left after the conversion."""


def _get_source(cell: Cell) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


def _set_source(cell: Cell, text: str) -> None:
    cell["source"] = text.splitlines(keepends=True)


def strip_code_solutions(text: str) -> str:
    """Remove the solution blocks of one code cell and turn its `### STUB` lines into code.

    Returns:
        The participant version of the cell.

    Raises:
        SolutionMarkerError: when a solution block is not closed.
    """
    out: list[str] = []
    in_solution = False
    for line in text.splitlines(keepends=True):
        marker = line.strip()
        if marker == _BEGIN_CODE:
            if in_solution:
                raise SolutionMarkerError(f"nested {_BEGIN_CODE}")
            in_solution = True
        elif marker == _END_CODE:
            if not in_solution:
                raise SolutionMarkerError(f"{_END_CODE} without {_BEGIN_CODE}")
            in_solution = False
        elif not in_solution:
            stub = _STUB.match(line.rstrip("\n"))
            if stub:
                line = stub.group(1) + stub.group(2) + ("\n" if line.endswith("\n") else "")  # noqa: PLW2901
            out.append(line)
    if in_solution:
        raise SolutionMarkerError(f"{_BEGIN_CODE} without {_END_CODE}")
    return "".join(out)


def strip_markdown_solutions(text: str) -> str:
    """Remove the `<!-- BEGIN SOLUTION -->` ... `<!-- END SOLUTION -->` blocks of one markdown cell.

    Returns:
        The participant version of the cell.
    """
    return _MD_SOLUTION.sub("", text).strip("\n")


def clean_notebook(notebook: Notebook) -> Notebook:
    """Remove outputs, execution counts and widget state.

    Returns:
        The same notebook object, cleaned in place.
    """
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    notebook.get("metadata", {}).pop("widgets", None)
    return notebook


def make_participant_notebook(tutor: Notebook) -> Notebook:
    """Build the participant notebook from the tutor notebook.

    Returns:
        A new notebook without solutions and tutor notes.

    Raises:
        SolutionMarkerError: when a marker is left in the result.
    """
    participant = clean_notebook(json.loads(json.dumps(tutor)))
    cells = []
    for cell in participant["cells"]:
        text = _get_source(cell)
        if cell["cell_type"] == "code":
            text = strip_code_solutions(text)
        elif cell["cell_type"] == "markdown":
            text = strip_markdown_solutions(text)
            if not text.strip():
                continue
        for marker in _LEFTOVER_MARKERS:
            if marker in text:
                raise SolutionMarkerError(f"marker {marker!r} left in a cell: {text[:80]!r}")
        _set_source(cell, text)
        cells.append(cell)
    participant["cells"] = cells
    return participant


def dump_notebook(notebook: Notebook) -> str:
    """Serialise like Jupyter does (indent 1, UTF-8, trailing newline).

    Returns:
        The notebook as JSON text.
    """
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def _has_outputs(notebook: Notebook) -> bool:
    return any(cell.get("outputs") or cell.get("execution_count") for cell in notebook["cells"])


def main(argv: list[str] | None = None) -> int:
    """Write (or check) the participant notebook.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if a notebook has outputs or is out of date")
    parser.add_argument("--tutor", type=Path, default=TUTOR_PATH)
    parser.add_argument("--participant", type=Path, default=PARTICIPANT_PATH)
    args = parser.parse_args(argv)

    tutor_text = args.tutor.read_text(encoding="utf-8")
    tutor = json.loads(tutor_text)
    expected = dump_notebook(make_participant_notebook(tutor))
    clean_tutor = dump_notebook(clean_notebook(tutor))
    if not args.check:
        args.tutor.write_text(clean_tutor, encoding="utf-8")
        args.participant.write_text(expected, encoding="utf-8")
        print(f"wrote {args.participant} (and cleaned {args.tutor})")
        return 0

    errors = []
    if tutor_text != clean_tutor:
        errors.append(f"{args.tutor} has outputs or widget state: run `make notebooks`")
    if not args.participant.exists() or args.participant.read_text(encoding="utf-8") != expected:
        errors.append(f"{args.participant} is out of date: run `make notebooks`")
    elif _has_outputs(json.loads(expected)):
        errors.append(f"{args.participant} has outputs")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
