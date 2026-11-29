"""Generate the participant notebook from the tutor notebook, or check that it is up to date (`--check`).

In the tutor notebook, code lines between `### BEGIN SOLUTION` and `### END SOLUTION` are removed and a line
`### STUB <code>` becomes `<code>`. Markdown between `<!-- BEGIN SOLUTION -->` and `<!-- END SOLUTION -->` is removed.
"""

import argparse
import re
import sys
from pathlib import Path

import nbformat
from nbformat import NotebookNode

TUTOR_NOTEBOOK = Path("notebooks/workshop_tutor.ipynb")
PARTICIPANT_NOTEBOOK = Path("notebooks/workshop.ipynb")

_CODE_SOLUTION = re.compile(r"^[ \t]*### BEGIN SOLUTION\n.*?^[ \t]*### END SOLUTION(?:\n|\Z)", re.MULTILINE | re.DOTALL)
_STUB_PREFIX = re.compile(r"^([ \t]*)### STUB ?", re.MULTILINE)
_MARKDOWN_SOLUTION = re.compile(r"<!-- BEGIN SOLUTION -->.*?<!-- END SOLUTION -->\n?", re.DOTALL)
_MARKERS = ("BEGIN SOLUTION", "END SOLUTION", "### STUB")


def remove_solutions(cell_type: str, source: str) -> str:
    if cell_type == "code":
        source = _STUB_PREFIX.sub(r"\1", _CODE_SOLUTION.sub("", source))
    elif cell_type == "markdown":
        source = _MARKDOWN_SOLUTION.sub("", source).strip("\n")
    if any(marker in source for marker in _MARKERS):
        raise ValueError(f"unclosed solution marker in a {cell_type} cell: {source[:80]!r}")
    return source


def clear_outputs(notebook: NotebookNode) -> NotebookNode:
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata.pop("widgets", None)
    return notebook


def make_participant_notebook(tutor: NotebookNode) -> NotebookNode:
    participant = clear_outputs(nbformat.from_dict(tutor))
    for cell in participant.cells:
        cell.source = remove_solutions(cell.cell_type, cell.source)
    participant.cells = [cell for cell in participant.cells if cell.cell_type != "markdown" or cell.source.strip()]
    return participant


def _get_cell_contents(notebook: NotebookNode) -> list[tuple[str, str, bool]]:
    """What the check compares: cell types, sources and whether there are outputs. Not the metadata that Jupyter
    rewrites on every save (cell ids, kernelspec)."""
    return [(cell.cell_type, cell.source, bool(cell.get("outputs"))) for cell in notebook.cells]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if a notebook has outputs or is out of date")
    check_only = parser.parse_args().check

    tutor = nbformat.read(TUTOR_NOTEBOOK, as_version=4)
    expected_tutor = clear_outputs(nbformat.from_dict(tutor))
    expected_participant = make_participant_notebook(tutor)
    if not check_only:
        nbformat.write(expected_tutor, TUTOR_NOTEBOOK)
        nbformat.write(expected_participant, PARTICIPANT_NOTEBOOK)
        print(f"wrote {PARTICIPANT_NOTEBOOK} (and cleared the outputs of {TUTOR_NOTEBOOK})")
        return 0

    errors = []
    if _get_cell_contents(tutor) != _get_cell_contents(expected_tutor):
        errors.append(f"{TUTOR_NOTEBOOK} has outputs")
    participant = nbformat.read(PARTICIPANT_NOTEBOOK, as_version=4)
    if _get_cell_contents(participant) != _get_cell_contents(expected_participant):
        errors.append(f"{PARTICIPANT_NOTEBOOK} is out of date or has outputs")
    for error in errors:
        print(f"{error}: run `make notebooks`", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
