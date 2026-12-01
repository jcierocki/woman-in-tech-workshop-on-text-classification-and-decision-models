import numpy as np
import pytest

from text_classification_workshop import laya_decision
from text_classification_workshop.data import Option
from text_classification_workshop.laya_decision import LayaBackend, LayaTemperatures

_TEMPERATURES = LayaTemperatures(
    temperature=[1.5, 1.25, 2.0], temperature_by_options={"choice:2": 1.9, "choice:11+": 0.5}
)


@pytest.mark.parametrize(
    ("platform_name", "machine", "expected"),
    [
        ("darwin", "arm64", LayaBackend.COREML),
        ("darwin", "x86_64", LayaBackend.PACKAGE),
        ("linux", "x86_64", LayaBackend.PACKAGE),
    ],
)
def test_select_laya_backend(
    monkeypatch: pytest.MonkeyPatch, platform_name: str, machine: str, expected: LayaBackend
) -> None:
    monkeypatch.setattr(laya_decision.sys, "platform", platform_name)
    monkeypatch.setattr(laya_decision.platform, "machine", lambda: machine)
    assert laya_decision.select_laya_backend() == expected


@pytest.mark.parametrize(("num_options", "expected"), [(2, 1.9), (4, 1.5), (21, 0.5)])
def test_get_choice_temperature(num_options: int, expected: float) -> None:
    assert laya_decision.get_choice_temperature(_TEMPERATURES, num_options) == expected


def test_apply_temperature_to_logits() -> None:
    probs = laya_decision.apply_temperature_to_logits(np.array([0.0, 1.9]), _TEMPERATURES)
    np.testing.assert_allclose(probs, [1 / (1 + np.e), np.e / (1 + np.e)])


def test_to_laya_question() -> None:
    options = [Option(name="ham", description="Legitimate email."), Option(name="spam", description="")]
    question = laya_decision.to_laya_question("Spam?", options)
    assert question == {"type": "choice", "instructions": "Spam?", "criteria": {"ham": "Legitimate email.", "spam": ""}}
