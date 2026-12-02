"""Call the models that do not run in the notebook kernel: a local vllm-metal server or a hosted API.

LiteLLM is the one client for all of them. A model is a mapping of LiteLLM arguments, e.g. `QWEN_LOCAL_MODEL` in
config.py: `{"model": "hosted_vllm/qwen", "api_base": "http://127.0.0.1:8011/v1", ...}`.
"""

import contextlib
import importlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import httpx
from dotenv import find_dotenv, load_dotenv

# LiteLLM downloads a price list when it is imported. The copy inside the package is enough for us.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

from text_classification_workshop.config import API_REQUEST_TIMEOUT_S

litellm.suppress_debug_info = True
litellm.num_retries = 0  # LiteLLM retries at once; `_call_with_retries` waits between the attempts

# Errors that can go away when we wait: the network, the rate limit of the shared API key, a busy server.
API_REQUEST_ERRORS = (
    litellm.exceptions.APIConnectionError,  # includes timeouts
    litellm.exceptions.RateLimitError,
    litellm.exceptions.InternalServerError,
    litellm.exceptions.BadGatewayError,
    litellm.exceptions.ServiceUnavailableError,
)
_RETRY_WAITS_S = (2.0, 5.0, 10.0)


@dataclass(slots=True)
class SkippedRequests:
    """The items whose request still failed after the retries. One failure skips only that item, so one network
    error does not lose a whole step. `max_in_a_row` failures in a row raise the error: then the network or the API
    key is down, and waiting for every item would take very long."""

    max_in_a_row: int = 5
    items: list[int] = field(default_factory=list)
    failures_in_a_row: int = 0

    def skip_item(self, item: int, error: Exception) -> None:
        self.items.append(item)
        self.failures_in_a_row += 1
        print(f"   item {item}: the request failed after the retries ({type(error).__name__}), item skipped")
        if self.failures_in_a_row >= self.max_in_a_row:
            raise error

    def reset_failures_in_a_row(self) -> None:
        self.failures_in_a_row = 0


def _call_with_retries[**P, R](call: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Call again after a short wait when the error can be temporary. The error of the last attempt is raised.
    Each retry is printed, so that a wait for the rate limit does not look like a hung cell."""
    for wait_s in _RETRY_WAITS_S:
        try:
            return call(*args, **kwargs)
        except API_REQUEST_ERRORS as error:
            print(f"   request failed ({type(error).__name__}), retry in {wait_s:.0f} s")
            time.sleep(wait_s)
    return call(*args, **kwargs)


def ask_decision_model(model: Mapping[str, str], state: str | dict | list, questions: dict[str, Any]) -> dict[str, Any]:
    """One request to a decision model (D3 on a local server, Gemini Decision 1, ...). Returns question id ->
    answer, e.g. `{"q": {"type": "choice", "choice": ..., "probabilities": {option: p}, "confidence": ...}}`."""
    response = _call_with_retries(
        litellm.systemone, state=state, questions=questions, timeout=API_REQUEST_TIMEOUT_S, **model
    )
    return response.model_dump()["answers"]


def get_next_token_logprobs(
    model: Mapping[str, str],
    messages: Sequence[Mapping[str, str]],
    top_logprobs: int,
    extra_body: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """One chat request for a single token. Returns token -> log-probability for the `top_logprobs` most likely
    next tokens, without surrounding spaces. `extra_body` goes to the server as it is (vLLM options)."""
    response = _call_with_retries(
        litellm.completion,
        messages=list(messages),
        max_tokens=1,
        temperature=0,
        logprobs=True,
        top_logprobs=top_logprobs,
        extra_body=dict(extra_body or {}),
        timeout=API_REQUEST_TIMEOUT_S,
        **model,
    )
    # Without `stream=True` the result is a ModelResponse; LiteLLM annotates it as a union with the stream type.
    first_token = cast(litellm.ModelResponse, response).model_dump()["choices"][0]["logprobs"]["content"][0]
    logprob_of: dict[str, float] = {}
    for candidate in first_token["top_logprobs"]:  # the most likely token first: " A" must not replace "A"
        logprob_of.setdefault(candidate["token"].strip(), candidate["logprob"])
    return logprob_of


def choose_option(
    model: Mapping[str, str], messages: Sequence[Mapping[str, str]], choices: Sequence[str]
) -> str | None:
    """One chat request whose answer must be one of `choices` (enforced with a JSON schema). It is for a model that
    returns no log-probabilities: we get the chosen option, but no probability. None: the answer was not valid."""
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": list(choices)}},
        "required": ["answer"],
    }
    response = _call_with_retries(
        litellm.completion,
        messages=list(messages),
        max_tokens=64,
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}},
        timeout=API_REQUEST_TIMEOUT_S,
        **model,
    )
    # Without `stream=True` the result is a ModelResponse; LiteLLM annotates it as a union with the stream type.
    content = cast(litellm.ModelResponse, response).model_dump()["choices"][0]["message"]["content"]
    try:
        answer = json.loads(content)["answer"]
    except (ValueError, KeyError, TypeError):
        return None
    return answer if answer in choices else None


def load_api_key(name: str) -> bool:
    """Put the API key into the environment variable `name`, where LiteLLM reads it. It is looked up in the Colab
    secrets (key icon in the left sidebar), then in the environment, then in a `.env` file. False: no key found."""
    if not os.environ.get(name) and "google.colab" in sys.modules:
        userdata = importlib.import_module("google.colab.userdata")  # it exists only on Colab
        with contextlib.suppress(userdata.SecretNotFoundError, userdata.NotebookAccessError):
            os.environ[name] = userdata.get(name) or ""
    if not os.environ.get(name):
        load_dotenv(find_dotenv(usecwd=True))
    return bool(os.environ.get(name))


def resolve_api_run_mode(run_mode: str, key_name: str) -> str:
    """The run mode of the steps that call a hosted API: "results" when there is no API key."""
    if run_mode != "results" and not load_api_key(key_name):
        print(
            f"no {key_name} found: the hosted API steps are skipped. On Colab, add it under Secrets (the key icon "
            f"in the left sidebar) and allow notebook access. Elsewhere, set the environment variable or a .env file."
        )
        return "results"
    return run_mode


def get_served_model_repo(server_url: str, served_name: str) -> str | None:
    """The Hugging Face repository that the server serves under `served_name`. None: no server, or another model."""
    try:
        # The server runs on this machine: `trust_env=False` keeps the request away from a proxy of the environment.
        response = httpx.get(f"{server_url}/v1/models", timeout=2, trust_env=False)
        models = response.raise_for_status().json()["data"]
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    return next((model.get("root") or model["id"] for model in models if model["id"] == served_name), None)


def resolve_server_run_mode(run_mode: str, server_url: str, served_name: str, start_hint: str) -> str:
    """The run mode of a step that needs a model server: "results" when the server does not serve the model."""
    if run_mode != "results" and get_served_model_repo(server_url, served_name) is None:
        print(f"no model server with `{served_name}` at {server_url}: this step is skipped. {start_hint}")
        return "results"
    return run_mode
