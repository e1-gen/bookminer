"""Integration test: one frame, two engines (local + API) over HTTP.

No external network: a temporary OpenAI-compatible server on localhost plays the
role of both a local Qwen VL endpoint (vLLM/Ollama/llama.cpp) and an API provider.
The local engine also auto-discovers the model through `/v1/models`.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from bookminer.engines import create_engine
from PIL import Image, ImageDraw

EXPECTED_MARKDOWN = "## TWO-ENGINE TEST\n\nRecognized by the test vision model."


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    requests = []

    def log_message(self, *args):  # keep pytest output clean
        pass

    def _json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0].endswith("/models"):
            self._json(200, {
                "object": "list",
                "data": [
                    {"id": "text-only-7b", "object": "model", "created": 0, "owned_by": "test"},
                    {"id": "qwen3-vl-plus", "object": "model", "created": 0, "owned_by": "test"},
                    # Must be ignored by auto-selection.
                    {"id": "qwen3-vl-rerank", "object": "model", "created": 0, "owned_by": "test"},
                ],
            })
            return
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self.path.split("?")[0].endswith("/chat/completions"):
            self._json(404, {"error": {"message": "not found"}})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.requests.append(body)

        parts = body["messages"][0]["content"]
        image_part = next(part for part in parts if part["type"] == "image_url")
        assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert len(image_part["image_url"]["url"]) > len("data:image/jpeg;base64,") + 100

        self._json(200, {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": EXPECTED_MARKDOWN},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 500,
                "total_tokens": 1500,
            },
        })


@pytest.fixture
def stub_server():
    _Handler.requests = []
    server = ThreadingHTTPServer(("localhost", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://localhost:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _test_frame(path: Path) -> Path:
    image = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 60), "BOOKMINER TWO-ENGINE TEST", fill="black")
    draw.text((60, 140), "The quick brown fox jumps over the lazy dog.", fill="black")
    image.save(path)
    return path


def test_one_frame_recognized_by_local_and_api_engines(tmp_path, stub_server):
    frame = _test_frame(tmp_path / "frame.jpg")

    local = create_engine("local", base_url=stub_server, max_retries=1, timeout=30)
    api = create_engine("dashscope", api_key="test-key", base_url=stub_server,
                        model="qwen3-vl-plus", max_retries=1, timeout=30)

    import asyncio
    local_result = asyncio.run(local.recognize(frame, page_num=1))
    api_result = asyncio.run(api.recognize(frame, page_num=1))

    for result, engine in ((local_result, "local"), (api_result, "dashscope")):
        assert result.markdown == EXPECTED_MARKDOWN
        assert result.meta.engine == engine
        assert result.meta.model == "qwen3-vl-plus"
        assert (result.meta.input_tokens, result.meta.output_tokens) == (1000, 500)
        assert result.meta.total_tokens == 1500

    assert local_result.meta.cost_usd == 0.0
    assert api_result.meta.cost_usd == pytest.approx(0.001)

    assert len(_Handler.requests) == 2
    assert {request["model"] for request in _Handler.requests} == {"qwen3-vl-plus"}
    for request in _Handler.requests:
        assert request["messages"][0]["content"][0]["type"] == "text"
