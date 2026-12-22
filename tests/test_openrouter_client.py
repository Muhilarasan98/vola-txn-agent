"""Exercises the real OpenRouterClient + pipeline loop against a fake HTTP session."""
import json

import pytest

from conftest import JOSE
from txn_pipeline.llm import FatalModelError, OpenRouterClient, RetryableError


class FakeResp:
    def __init__(self, status, body, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return self.responses.pop(0)


def tool_call_body(name, args):
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def text_body(text):
    return {"choices": [{"message": {"content": text}}]}


def test_request_shape_and_auth_header():
    s = FakeSession([FakeResp(200, text_body("hi"))])
    c = OpenRouterClient("sk-test", "https://openrouter.ai/api/v1/chat/completions", session=s)
    c.chat("m", [{"role": "user", "content": "q"}], [{"type": "function"}], 100, 10)
    req = s.requests[0]
    assert req["headers"]["Authorization"] == "Bearer sk-test"
    assert req["json"]["tool_choice"] == "auto" and req["json"]["max_tokens"] == 100


@pytest.mark.parametrize("resp,exc", [
    (FakeResp(429, {}, {"Retry-After": "2"}), RetryableError),
    (FakeResp(503, {}), RetryableError),
    (FakeResp(404, {}), FatalModelError),
    (FakeResp(200, ValueError("bad json")), RetryableError),
    (FakeResp(200, {"error": {"code": 429}}), RetryableError),
    (FakeResp(200, {"choices": []}), RetryableError),
])
def test_error_mapping(resp, exc):
    c = OpenRouterClient("k", "u", session=FakeSession([resp]))
    with pytest.raises(exc):
        c.chat("m", [], None, 10, 5)


def test_full_loop_through_openrouter_client(make_pipeline):
    s = FakeSession([
        FakeResp(429, {}),  # rate-limited first: retried with backoff
        FakeResp(200, tool_call_body("plot_category_breakdown",
                                     {"user_id": JOSE, "period": "last_month", "top_n": 7})),
        FakeResp(200, text_body("In November 2025 your biggest category was housing at $2,122, "
                                "out of $3,099 total.")),
    ])
    client = OpenRouterClient("k", "u", session=s)
    p = make_pipeline(client=client, mock_llm=False, models=("primary:free", "backup:free"))
    r = p.run(JOSE, "What did I spend the most on last month?")
    assert r["visualizations"] and r["visualizations"][0].endswith(f"{JOSE}_category_breakdown_2025-11.png")
    assert "$2,122" in r["response"] and r["guardrail_flags"] == []
    # second LLM call contains the tool result, keyed to the tool_call_id
    tool_msgs = [m for m in s.requests[2]["json"]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "call_1"
    assert "path" not in json.loads(tool_msgs[0]["content"])  # local paths never sent to the model
