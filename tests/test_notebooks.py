import json
from pathlib import Path

import pytest

from text_classification_workshop.participant_notebook import (
    PARTICIPANT_PATH,
    TUTOR_PATH,
    SolutionMarkerError,
    main,
    make_participant_notebook,
    strip_code_solutions,
    strip_markdown_solutions,
)

pytestmark = pytest.mark.usefixtures("run_from_repository_root")


def test_code_solution_is_replaced_by_the_stub_with_the_same_indentation() -> None:
    cell = (
        "def f(x):\n"
        '    """Doc."""\n'
        "    ### BEGIN SOLUTION\n"
        "    return x + 1\n"
        "    ### END SOLUTION\n"
        '    ### STUB raise NotImplementedError("TODO 1.1")\n'
    )

    assert strip_code_solutions(cell) == 'def f(x):\n    """Doc."""\n    raise NotImplementedError("TODO 1.1")\n'


def test_unclosed_code_solution_is_an_error() -> None:
    with pytest.raises(SolutionMarkerError):
        strip_code_solutions("### BEGIN SOLUTION\nx = 1\n")


def test_markdown_tutor_notes_are_removed() -> None:
    cell = "Question?\n\n<!-- BEGIN SOLUTION -->\n**Tutor notes.** The answer.\n<!-- END SOLUTION -->\n\n> Summary."

    assert strip_markdown_solutions(cell) == "Question?\n\n\n> Summary."


def test_participant_notebook_contains_no_solution_or_tutor_note() -> None:
    participant = make_participant_notebook(json.loads(TUTOR_PATH.read_text(encoding="utf-8")))
    text = json.dumps(participant)

    for marker in ("BEGIN SOLUTION", "END SOLUTION", "### STUB", "Tutor notes"):
        assert marker not in text
    assert "NotImplementedError" in text


def test_committed_notebooks_are_clean_and_up_to_date() -> None:
    assert main(["--check"]) == 0


def test_every_todo_of_the_tutor_notebook_has_a_stub() -> None:
    tutor = json.loads(TUTOR_PATH.read_text(encoding="utf-8"))
    for cell in tutor["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and "### BEGIN SOLUTION" in source:
            assert "### STUB" in source, source[:80]


@pytest.mark.slow
def test_participant_notebook_runs_on_a_cpu_in_results_mode(tmp_path: Path) -> None:
    """Downloads both datasets from Hugging Face and runs every cell (~2 min)."""
    import nbformat  # noqa: PLC0415 - only needed by this slow test
    from nbclient import NotebookClient  # noqa: PLC0415

    notebook = nbformat.read(PARTICIPANT_PATH, as_version=4)
    NotebookClient(
        notebook, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(tmp_path)}}
    ).execute()

    outputs = "".join(
        "".join(output.get("text", ""))
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.outputs
    )
    assert "route test set md5 97872c08a65f54d06311d4a08690392f   same as the reference test set" in outputs
    assert "DIFFERENT" not in outputs  # the TF-IDF accuracies of the reference run
