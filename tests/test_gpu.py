import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from serve_model import build_server_command

from text_classification_workshop import gpu, model_server
from text_classification_workshop.config import D3_REPO, MODEL_REVISIONS, QWEN_MLX_BUILDS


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
        if request.get("fail"):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"bad request body")
            return
        body = json.dumps({"answers": {"q": {"probabilities": {"spam": 0.9, "ham": 0.1}}}, "echo": request}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def decision_server_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _DecisionServerHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_run_mode_is_kept_on_a_gpu(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    monkeypatch.delenv(gpu.RUN_MODE_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu, "DEVICE", device)

    assert gpu.resolve_run_mode("full") == "full"


def test_run_mode_falls_back_to_results_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(gpu.RUN_MODE_ENV_VAR, raising=False)
    monkeypatch.setattr(gpu, "DEVICE", None)

    assert gpu.resolve_run_mode("full") == "results"


def test_environment_variable_overrides_the_requested_run_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gpu.RUN_MODE_ENV_VAR, "results")
    monkeypatch.setattr(gpu, "DEVICE", "mps")

    assert gpu.resolve_run_mode("full") == "results"


def test_unknown_run_mode_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(gpu.RUN_MODE_ENV_VAR, "fast")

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


def test_post_json_sends_the_payload_and_returns_the_decoded_answer(decision_server_url: str) -> None:
    body = model_server.post_json(f"{decision_server_url}/v1/systemone", {"model": "d3", "state": "hello"})

    assert body["answers"]["q"]["probabilities"] == {"spam": 0.9, "ham": 0.1}
    assert body["echo"] == {"model": "d3", "state": "hello"}


def test_post_json_reports_the_http_error_body(decision_server_url: str) -> None:
    with pytest.raises(RuntimeError, match=r"HTTP 400 .* bad request body"):
        model_server.post_json(f"{decision_server_url}/v1/systemone", {"fail": True})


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
