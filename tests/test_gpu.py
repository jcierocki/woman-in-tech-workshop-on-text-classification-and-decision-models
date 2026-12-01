import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from serve_model import build_server_command

from text_classification_workshop import gpu, model_server
from text_classification_workshop.config import D3_REPO, QWEN_MLX_BUILDS, RUN_MODE_ENV_VAR
from text_classification_workshop.reference_run import MODEL_REVISIONS


class _DecisionServerHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "d3", "root": "some-org/some-d3-build"}]}).encode())

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/systemone":
            probabilities = dict.fromkeys(request["questions"]["q"]["criteria"], 0.1) | {"spam": 0.9}
            answer = {"type": "choice", "choice": "spam", "confidence": 0.9, "probabilities": probabilities}
            body = {
                "id": "decision-1",
                "object": "structured_decision",
                "created": 0,
                "model": request["model"],
                "answers": {"q": answer},
                "usage": {"input_tokens": 3, "output_tokens": 0},
            }
        elif "response_format" in request:  # /v1/chat/completions with a JSON schema: the answer is the user text
            message = {"role": "assistant", "content": request["messages"][-1]["content"]}
            body = {
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
            }
        else:  # /v1/chat/completions with logprobs: " A" is listed after "A" and must not replace it
            top_logprobs = [
                {"token": "A", "logprob": -0.1, "bytes": None},
                {"token": "B", "logprob": -2.5, "bytes": None},
                {"token": " A", "logprob": -7.0, "bytes": None},
            ][: request["top_logprobs"]]
            token = {"token": "A", "logprob": -0.1, "bytes": None, "top_logprobs": top_logprobs}
            message = {"role": "assistant", "content": str(request["chat_template_kwargs"]["enable_thinking"])}
            choice = {"index": 0, "finish_reason": "length", "message": message, "logprobs": {"content": [token]}}
            body = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [choice],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())


@pytest.fixture
def decision_server_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _DecisionServerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_run_mode_is_kept_on_a_gpu(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    monkeypatch.delenv(RUN_MODE_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu, "DEVICE", device)

    assert gpu.resolve_run_mode("full") == "full"


def test_run_mode_falls_back_to_results_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(RUN_MODE_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu, "DEVICE", None)

    assert gpu.resolve_run_mode("full") == "results"


def test_environment_variable_overrides_the_requested_run_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "results")
    monkeypatch.setattr(gpu, "DEVICE", "mps")

    assert gpu.resolve_run_mode("full") == "results"


def test_unknown_run_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RUN_MODE_ENV_VAR, "fast")

    with pytest.raises(ValueError, match="RUN_MODE must be one of"):
        gpu.resolve_run_mode("full")


def test_chat_llm_runs_in_the_kernel_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu, "DEVICE", "cuda")

    assert gpu.resolve_llm_run_mode("full", "server") == "full"


def test_chat_llm_on_mps_needs_the_qwen_server(monkeypatch: pytest.MonkeyPatch, decision_server_url: str) -> None:
    monkeypatch.setattr(gpu, "DEVICE", "mps")
    monkeypatch.setattr(gpu, "MODEL_SERVER_URL", decision_server_url)  # this server serves only `d3`

    assert gpu.resolve_llm_run_mode("full", "server") == "results"

    monkeypatch.setattr(gpu, "QWEN_SERVED_NAME", "d3")
    assert gpu.resolve_llm_run_mode("full", "server") == "full"


def test_unknown_mac_llm_is_rejected() -> None:
    with pytest.raises(ValueError, match="MAC_LLM must be"):
        gpu.resolve_llm_run_mode("full", "gguf")


def test_server_step_runs_when_the_server_serves_the_model(decision_server_url: str) -> None:
    assert model_server.get_served_model_repo(decision_server_url, "d3") == "some-org/some-d3-build"
    assert model_server.resolve_server_run_mode("full", decision_server_url, "d3", "start it") == "full"
    assert model_server.resolve_server_run_mode("results", decision_server_url, "d3", "start it") == "results"


def test_server_step_is_skipped_when_the_server_serves_another_model(decision_server_url: str) -> None:
    assert model_server.resolve_server_run_mode("full", decision_server_url, "qwen", "start it") == "results"


def test_server_step_is_skipped_when_no_server_answers(capsys: pytest.CaptureFixture[str]) -> None:
    hint = "Run `make serve-d3` first."
    assert model_server.resolve_server_run_mode("full", "http://127.0.0.1:9", "d3", hint) == "results"
    assert hint in capsys.readouterr().out


def test_decision_model_is_asked_through_litellm(decision_server_url: str) -> None:
    model = {"model": "hosted_vllm/d3", "api_base": f"{decision_server_url}/v1", "api_key": "none"}
    questions = {"q": {"type": "choice", "instructions": "Spam?", "criteria": {"spam": "", "ham": ""}}}

    answers = model_server.ask_decision_model(model, "hello", questions)

    assert answers["q"]["probabilities"] == {"spam": 0.9, "ham": 0.1}


def test_next_token_logprobs_keep_the_most_likely_spelling_of_a_token(decision_server_url: str) -> None:
    model = {"model": "hosted_vllm/qwen", "api_base": f"{decision_server_url}/v1", "api_key": "none"}
    messages = [{"role": "user", "content": "A or B?"}]

    logprob_of = model_server.get_next_token_logprobs(
        model, messages, top_logprobs=3, extra_body={"chat_template_kwargs": {"enable_thinking": False}}
    )

    assert logprob_of == {"A": -0.1, "B": -2.5}


@pytest.mark.parametrize(
    ("server_answer", "expected"),
    [('{"answer": "B"}', "B"), ('{"answer": "Z"}', None), ("I think it is B.", None)],
)
def test_choose_option_returns_only_a_valid_choice(
    decision_server_url: str, server_answer: str, expected: str | None
) -> None:
    model = {"model": "hosted_vllm/chat", "api_base": f"{decision_server_url}/v1", "api_key": "none"}

    answer = model_server.choose_option(model, [{"role": "user", "content": server_answer}], "AB")

    assert answer == expected


def test_api_steps_run_when_the_key_is_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WORKSHOP_TEST_API_KEY", "a-key")

    assert model_server.resolve_api_run_mode("full", "WORKSHOP_TEST_API_KEY") == "full"


def test_api_key_is_read_from_a_dotenv_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("WORKSHOP_TEST_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("WORKSHOP_TEST_API_KEY=a-key\n")

    assert model_server.load_api_key("WORKSHOP_TEST_API_KEY")
    monkeypatch.delenv("WORKSHOP_TEST_API_KEY")  # load_dotenv wrote it into the real environment


def test_api_steps_are_skipped_without_a_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("WORKSHOP_TEST_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env file here

    assert model_server.resolve_api_run_mode("full", "WORKSHOP_TEST_API_KEY") == "results"
    assert "Secrets" in capsys.readouterr().out
    assert model_server.resolve_api_run_mode("results", "WORKSHOP_TEST_API_KEY") == "results"


def test_d3_server_command_pins_the_model_revision() -> None:
    command = build_server_command("d3")

    assert command[:3] == ["vllm", "serve", D3_REPO]
    assert command[command.index("--revision") + 1] == MODEL_REVISIONS[D3_REPO]
    assert "pooling" in command


@pytest.mark.parametrize("build", ["mxfp8", "mxfp4"])
def test_qwen_server_command_serves_the_chosen_build_with_enough_logprobs(build: str) -> None:
    command = build_server_command("qwen", build)

    assert command[2] == QWEN_MLX_BUILDS[build]
    assert command[command.index("--revision") + 1] == MODEL_REVISIONS[QWEN_MLX_BUILDS[build]]
    assert int(command[command.index("--max-logprobs") + 1]) >= 21


@pytest.mark.parametrize(("device", "max_len", "expected"), [("mps", 512, 128), ("mps", 64, None), ("cuda", 512, None)])
def test_only_long_inputs_on_mps_are_padded_to_buckets(
    monkeypatch: pytest.MonkeyPatch, device: str, max_len: int, expected: int | None
) -> None:
    monkeypatch.setattr(gpu, "DEVICE", device)

    assert gpu.get_padding_bucket(max_len) == expected


@pytest.mark.parametrize(("device", "max_len", "expected"), [("mps", 512, 2), ("mps", 64, 16), ("cuda", 512, 16)])
def test_only_long_inputs_on_mps_use_micro_batches(
    monkeypatch: pytest.MonkeyPatch, device: str, max_len: int, expected: int
) -> None:
    monkeypatch.setattr(gpu, "DEVICE", device)

    assert gpu.get_micro_batch_size(16, max_len) == expected
