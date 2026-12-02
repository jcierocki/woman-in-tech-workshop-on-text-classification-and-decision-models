from pathlib import Path

import nbformat
import pytest
from make_participant_notebook import (
    PARTICIPANT_NOTEBOOK,
    TUTOR_NOTEBOOK,
    make_participant_notebook,
    remove_solutions,
)
from nbclient import NotebookClient

from text_classification_workshop.config import RUN_MODE_ENV_VAR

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

    assert remove_solutions("code", cell) == 'def f(x):\n    """Doc."""\n    raise NotImplementedError("TODO 1.1")\n'


def test_unclosed_code_solution_is_an_error() -> None:
    with pytest.raises(ValueError, match="unclosed"):
        remove_solutions("code", "### BEGIN SOLUTION\nx = 1\n")


def test_markdown_tutor_notes_are_removed() -> None:
    cell = "Question?\n\n<!-- BEGIN SOLUTION -->\n**Tutor notes.** The answer.\n<!-- END SOLUTION -->\n\n> Summary."

    assert remove_solutions("markdown", cell) == "Question?\n\n\n> Summary."


def test_participant_notebook_contains_no_solution_or_tutor_note() -> None:
    participant = make_participant_notebook(nbformat.read(TUTOR_NOTEBOOK, as_version=4))
    text = "\n".join(cell.source for cell in participant.cells)

    for marker in ("BEGIN SOLUTION", "END SOLUTION", "### STUB", "Tutor notes"):
        assert marker not in text
    assert (
        text.count("#### TODO ####") == 2 * 7
    )  # the function TODOs (3.1, 4.1, 5.1, 6.1, 6.2, 7.1, 7.2), two markers each


def test_committed_participant_notebook_is_up_to_date() -> None:
    committed = nbformat.read(PARTICIPANT_NOTEBOOK, as_version=4)
    expected = make_participant_notebook(nbformat.read(TUTOR_NOTEBOOK, as_version=4))

    assert [c.source for c in committed.cells] == [c.source for c in expected.cells]


def _run_notebook_on_cpu(path: Path, working_dir: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    # The kernel inherits it. Without it, a machine with a GPU (CUDA or Apple Silicon) would run the real models.
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "results")
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(
        notebook, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(working_dir)}}
    ).execute()
    return "".join(
        output.get("text", "") for cell in notebook.cells if cell.cell_type == "code" for output in cell.outputs
    )


@pytest.mark.slow
def test_tutor_notebook_runs_and_its_solutions_pass_every_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downloads both datasets from Hugging Face and runs every cell in results mode (~2 min)."""
    outputs = _run_notebook_on_cpu(TUTOR_NOTEBOOK, tmp_path, monkeypatch)

    assert "route test set md5 97872c08a65f54d06311d4a08690392f   same as the reference test set" in outputs
    assert "DIFFERENT" not in outputs  # the TF-IDF accuracies of the reference run
    assert "[check]" not in outputs
    assert "[TODO" not in outputs  # no reference answer was needed


@pytest.mark.slow
def test_participant_notebook_runs_with_the_reference_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Downloads both datasets from Hugging Face and runs every cell in results mode (~2 min)."""
    outputs = _run_notebook_on_cpu(PARTICIPANT_NOTEBOOK, tmp_path, monkeypatch)

    assert "route test set md5 97872c08a65f54d06311d4a08690392f   same as the reference test set" in outputs
    assert "DIFFERENT" not in outputs
    assert "[TODO 3.1] not implemented yet" in outputs
    assert "[TODO 4.2 not filled in]" in outputs  # a value TODO that is left as `...` gets a placeholder
