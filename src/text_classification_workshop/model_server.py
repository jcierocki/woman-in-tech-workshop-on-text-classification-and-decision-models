"""Call a local model server (vllm-metal on Apple Silicon) over HTTP."""

from typing import Any

import httpx

# The server runs on this machine: `trust_env=False` keeps the requests away from a proxy set in the environment.


def post_json(url: str, payload: dict[str, Any], timeout_s: float = 120) -> dict[str, Any]:
    response = httpx.post(url, json=payload, timeout=timeout_s, trust_env=False)
    if response.is_error:
        raise RuntimeError(f"HTTP {response.status_code} from {url}: {response.text[:300]}")
    return response.json()


def get_served_model_repo(server_url: str, served_name: str) -> str | None:
    """The Hugging Face repository that the server serves under `served_name`. None: no server, or another model."""
    try:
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
