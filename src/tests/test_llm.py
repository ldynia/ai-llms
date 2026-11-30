import json

import pytest

from src.llm import LLM


class FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def fake_urlopen(monkeypatch):
    captured = {}

    def install(message: dict):
        def _urlopen(request):
            captured["request"] = request
            captured["body"] = json.loads(request.data)
            return FakeHTTPResponse({
                "model": "gemma3:1b",
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
            })

        monkeypatch.setattr("src.llm.urllib.request.urlopen", _urlopen)
        return captured

    return install


def test_generate_sends_request_and_parses_content(fake_urlopen):
    captured = fake_urlopen({"content": "4"})
    llm = LLM(model="gemma3:1b", base_url="http://test/v1", api_key="secret")

    response = llm.generate([{"role": "user", "content": "2+2?"}])

    request = captured["request"]
    assert request.full_url == "http://test/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer secret"
    assert captured["body"] == {
        "model": "gemma3:1b",
        "messages": [{"role": "user", "content": "2+2?"}],
        "reasoning_effort": "none",
    }
    assert response.content == "4"
    assert response.reasoning is None
    assert response.tool_call is None
    assert response.metadata == {
        "model": "gemma3:1b",
        "prompt_tokens": 5,
        "completion_tokens": 7,
    }


def test_generate_includes_optional_fields(fake_urlopen):
    captured = fake_urlopen({"content": "ok"})
    tools = [{"type": "function", "function": {"name": "add"}}]

    LLM(model="m", think=True, temperature=0.0).generate([], tools=tools)

    assert captured["body"]["tools"] == tools
    assert captured["body"]["reasoning_effort"] == "medium"
    assert captured["body"]["temperature"] == 0.0


def test_generate_reads_reasoning_content_fallback(fake_urlopen):
    fake_urlopen({"content": "x", "reasoning_content": "thinking..."})

    response = LLM(model="m").generate([])

    assert response.reasoning == "thinking..."


def test_generate_returns_first_tool_call(fake_urlopen):
    first = {"id": "1", "function": {"name": "add", "arguments": "{}"}}
    second = {"id": "2", "function": {"name": "sub", "arguments": "{}"}}
    fake_urlopen({"content": None, "tool_calls": [first, second]})

    response = LLM(model="m").generate([])

    assert response.tool_call == first
