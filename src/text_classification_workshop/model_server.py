"""Call the models that do not run in the notebook kernel: a local vllm-metal server or a hosted API.

LiteLLM is the one client for all of them. A model is a mapping of LiteLLM arguments, e.g. `QWEN_LOCAL_MODEL` in
config.py: `{"model": "hosted_vllm/qwen", "api_base": "http://127.0.0.1:8011/v1", ...}`.
"""

import contextlib
import importlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any, cast

import httpx
from dotenv import find_dotenv, load_dotenv

# LiteLLM downloads a price list when it is imported. The copy inside the package is enough for us.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

litellm.suppress_debug_info = True
litellm.num_retries = 3  # a shared API key can hit its rate limit for a moment


def ask_decision_model(model: Mapping[str, str], state: str | dict | list, questions: dict[str, Any]) -> dict[str, Any]:
    """One request to a decision model (D3 on a local server, Gemini Decision 1, ...). Returns question id ->
    answer, e.g. `{"q": {"type": "choice", "choice": ..., "probabilities": {option: p}, "confidence": ...}}`."""
    response = litellm.systemone(state=state, questions=questions, **model)
    return response.model_dump()["answers"]


def get_next_token_logprobs(
    model: Mapping[str, str],
    messages: Sequence[Mapping[str, str]],
    top_logprobs: int,
    extra_body: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """One chat request for a single token. Returns token -> log-probability for the `top_logprobs` most likely
    next tokens, without surrounding spaces. `extra_body` goes to the server as it is (vLLM options)."""
    response = litellm.completion(
        messages=list(messages),
        max_tokens=1,
        temperature=0,
        logprobs=True,
        top_logprobs=top_logprobs,
        extra_body=dict(extra_body or {}),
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
    response = litellm.completion(
        messages=list(messages),
        max_tokens=64,
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema, "strict": True}},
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
