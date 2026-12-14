"""OpenAI policy (GPT-6.2 Astra): request shape, reply parsing, retries, cost, the hidden-field
guard, the key scrub, the command line, and a fairness check against the Claude policy.
urllib is mocked: nothing here reaches the network."""
from __future__ import annotations

import io
import json
import os
import pathlib
import shlex
import sys
import urllib.error
import urllib.request

import pytest

from flexbench import bench, cases
from flexbench import claude_policy as cp
from flexbench import decision_prompt as dp
from flexbench import openai_policy as op
from flexbench.design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAKE_KEY = "sk-proj-test-0000-not-a-real-key"
GOOD = {"call": "handling_error", "suspect_wells": ["b11", "B11 "], "exclude_wells": ["B11"],
        "next": {"type": "repeat", "well": "b11"}, "rationale": "B11 holds half the expected volume."}
USAGE = {"input_tokens": 10000, "input_tokens_details": {"cached_tokens": 2000, "cache_write_tokens": 0},
         "output_tokens": 3000, "output_tokens_details": {"reasoning_tokens": 2500}, "total_tokens": 13000}
# $8 uncached input, $0.40 cached, $40 output per million; the reasoning tokens are inside output_tokens
USAGE_COST = (8000 * 8 + 2000 * 0.4 + 3000 * 40) / 1e6
PACKET = {"case_id": "ip1-0101-5", "focal_compound": "test-1",
          "plate_map": {"B11": {"compound": "test-1", "kind": "dose", "final_uM": 3.3}}}


def no_wait(_seconds):
    pass


@pytest.fixture(autouse=True)
def network_guard(monkeypatch):
    """Every test runs with urlopen replaced: a real call is recorded and fails."""
    attempts = []

    def guard(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("network call attempted")

    monkeypatch.setattr(urllib.request, "urlopen", guard)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return attempts


class FakeResponse(io.BytesIO):
    status = 200

    def __init__(self, payload):
        super().__init__(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        self.headers = {"x-request-id": "req_test"}


class FakeAPI:
    """Replays a script of replies (dicts or raw bytes) or exceptions and records every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append({"url": req.full_url, "method": req.get_method(), "timeout": timeout,
                              "headers": {k.lower(): v for k, v in req.header_items()},
                              "body": json.loads(req.data)})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)


def response(decision=None, text=None, status="completed", usage=None, model=op.DEFAULT_MODEL, refusal=None,
             incomplete=None, error=None, **extra):
    """A Responses API body: a reasoning item, then a message with output_text and/or a refusal."""
    content = []
    if refusal is not None:
        content.append({"type": "refusal", "refusal": refusal})
    if text is not None or decision is not None:
        content.append({"type": "output_text", "annotations": [],
                        "text": text if text is not None else json.dumps(decision)})
    output = [{"id": "rs_test", "type": "reasoning", "summary": []}]
    if content:
        output.append({"id": "msg_test", "type": "message", "role": "assistant", "status": "completed",
                       "content": content})
    return {"id": "resp_test", "object": "response", "created_at": 1765000000, "status": status,
            "model": model, "output": output, "error": error, "incomplete_details": incomplete,
            "usage": json.loads(json.dumps(USAGE if usage is None else usage)), **extra}


def http_error(code, err_type="server_error", message="boom", err_code=None, headers=None):
    body = json.dumps({"error": {"message": message, "type": err_type, "param": None, "code": err_code}})
    return urllib.error.HTTPError(op.API_URL, code, "error", headers or {}, io.BytesIO(body.encode()))


def run_main(monkeypatch, capsys, packet, argv):
    monkeypatch.setattr(sys, "stdin", io.StringIO(packet if isinstance(packet, str) else json.dumps(packet)))
    code = op.main(argv)
    out, err = capsys.readouterr()
    return code, json.loads(out.strip().splitlines()[-1]), out, err


# ----------------------------------------------------------------------------- request

def test_request_body_and_headers(monkeypatch):
    api = FakeAPI([response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "handling_error"
    (r,) = api.requests
    assert r["url"] == "https://api.openai.com/v1/responses" and r["method"] == "POST"
    assert r["headers"]["authorization"] == f"Bearer {FAKE_KEY}"
    assert r["headers"]["content-type"] == "application/json"
    assert 0 < r["timeout"] <= op.DEFAULT_TIMEOUT_S
    b = r["body"]
    # nothing else: no temperature, top_p, top_logprobs or logprobs (the GPT-6.2 guide says omit them)
    assert set(b) == {"model", "input", "reasoning", "text", "max_output_tokens", "store"}
    assert b["model"] == "gpt-6.2-astra" and b["max_output_tokens"] == 16000 and b["store"] is False
    assert b["reasoning"] == {"effort": "high"}
    assert b["text"] == {"format": {"type": "json_schema", "name": "decision", "schema": dp.DECISION_SCHEMA,
                                    "strict": True}}
    # the instructions first (a developer message), then the packet and the schema
    assert b["input"] == [{"role": "developer", "content": dp.SYSTEM_PROMPT},
                          {"role": "user", "content": dp.user_text(PACKET)}]
    text = b["input"][1]["content"]
    assert text.index(json.dumps(PACKET, separators=(",", ":"))) < text.index(dp.SCHEMA_TEXT)


def test_top_level_instructions_are_opt_in():
    # GPT-6.2 models read top-level instructions after the input, so this layout is not the default
    b = op.build_request(PACKET, top_level_instructions=True)
    assert b["instructions"] == dp.SYSTEM_PROMPT and b["input"] == dp.user_text(PACKET)
    assert set(b) == {"model", "instructions", "input", "reasoning", "text", "max_output_tokens", "store"}
    b = op.build_request(PACKET, model="gpt-6-astra", max_output_tokens=20000, effort="xhigh")
    assert b["model"] == "gpt-6-astra" and b["max_output_tokens"] == 20000 and b["reasoning"] == {"effort": "xhigh"}


STRICT_KEYWORDS = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf"}


def test_schema_sent_meets_strict_mode_unchanged():
    schema = op.build_request(PACKET)["text"]["format"]["schema"]
    assert schema == dp.DECISION_SCHEMA and schema is not dp.DECISION_SCHEMA
    assert schema["type"] == "object" and "anyOf" not in schema      # an object at the root

    def walk(node, depth=0):
        assert depth <= 10 and set(node) <= STRICT_KEYWORDS, node
        if node.get("type") == "object":
            assert node["additionalProperties"] is False and set(node["required"]) == set(node["properties"])
        for sub in [*node.get("properties", {}).values(), *node.get("anyOf", []), *[node.get("items") or {}]]:
            if sub:
                walk(sub, depth + 1)

    walk(schema)
    # the body holds a copy: editing it leaves the shared schema alone
    schema["properties"]["call"]["enum"].append("maybe")
    assert dp.DECISION_SCHEMA["properties"]["call"]["enum"] == ["genuine", "handling_error"]


@pytest.mark.parametrize("kwargs, why", [
    ({"effort": "none"}, "effort must be one of"),         # rejected by gpt-6.2-astra
    ({"effort": "minimal"}, "effort must be one of"),
    ({"max_output_tokens": 8}, "at least 16"),             # the API minimum
    ({"max_output_tokens": "16000"}, "at least 16"),
])
def test_bad_settings_are_refused_before_sending(network_guard, kwargs, why):
    with pytest.raises(op.PolicyError, match=why):
        op.build_request(PACKET, **kwargs)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait, **kwargs)
    assert d["call"] == "invalid" and why in d["rationale"] and network_guard == []


# ----------------------------------------------------------------------------- replies

def test_completed_response_becomes_a_scored_decision(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD)]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "handling_error"
    assert d["suspect_wells"] == ["B11"] and d["exclude_wells"] == ["B11"]
    assert d["next"] == {"type": "repeat", "well": "B11"} and d["rationale"] == GOOD["rationale"]
    assert d["model"] == "gpt-6.2-astra" and d["provider"] == "openai" and d["effort"] == "high"
    assert d["attempts"] == 1 and d["status"] == "completed"
    assert d["input_tokens"] == 10000 and d["cached_input_tokens"] == 2000 and d["cache_write_tokens"] == 0
    assert d["output_tokens"] == 3000 and d["reasoning_tokens"] == 2500
    assert d["cost_usd"] == pytest.approx(USAGE_COST) and d["cost_usd"] == pytest.approx(0.1848)
    assert isinstance(d["latency_s"], float) and d["latency_s"] >= 0
    assert d["usage"]["output_tokens_details"] == {"reasoning_tokens": 2500}


def test_the_served_model_is_reported_and_priced(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD, model="gpt-6-astra"),
                                                             response(GOOD, model="some-other-model")]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["model"] == "gpt-6-astra"
    assert d["cost_usd"] == pytest.approx((8000 * 10 + 2000 * 1 + 3000 * 50) / 1e6)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["model"] == "some-other-model" and d["cost_usd"] is None     # no price kept here


def test_a_tier_other_than_default_has_no_price(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD, service_tier="priority"),
                                                             response(GOOD, service_tier="default")]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "handling_error" and d["service_tier"] == "priority" and d["cost_usd"] is None
    assert op.decide(PACKET, FAKE_KEY, sleep=no_wait)["cost_usd"] == pytest.approx(USAGE_COST)


def test_the_auto_tier_is_priced_as_standard(monkeypatch):
    # "auto" is the request default and the value in the API reference's example response for
    # gpt-6.2-astra; it means the project's tier, "default" unless the project is set otherwise.
    # Unpriced, every row would have no cost and bench.run's cost cap could not count the calls.
    others = ("flex", "priority", "fast", "ultrafast", "scale")
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD, service_tier="auto")]
                                                           + [response(GOOD, service_tier=t) for t in others]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["service_tier"] == "auto" and d["cost_usd"] == pytest.approx(USAGE_COST)
    for t in others:
        d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
        assert d["service_tier"] == t and d["cost_usd"] is None


def test_reply_with_prose_around_the_json_still_parses(monkeypatch):
    dec = {"call": "genuine", "suspect_wells": [], "exclude_wells": [],
           "next": {"type": "new_concentration", "final_uM": 30}, "rationale": "both series agree"}
    text = "Here is the decision.\n```json\n" + json.dumps(dec) + "\n```"
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(text=text)]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "genuine" and d["next"] == {"type": "new_concentration", "final_uM": 30.0}


@pytest.mark.parametrize("text, why", [
    ("I think the response is genuine.", "not JSON"),
    ('{"call": "genuine", "suspect_wells": [', "not JSON"),
    (json.dumps(dict(GOOD, call="maybe")), "call must be"),
    (json.dumps(dict(GOOD, next={"type": "repeat"})), "next must be"),
    (json.dumps(dict(GOOD, suspect_wells="B11")), "suspect_wells must be"),
    ("", "no output_text"),
])
def test_unusable_reply_is_invalid_but_still_costed(monkeypatch, text, why):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(text=text)]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and why in d["rationale"]
    assert d["suspect_wells"] == [] and d["exclude_wells"] == [] and d["next"] == {"type": "none"}
    assert d["cost_usd"] == pytest.approx(USAGE_COST) and d["output_tokens"] == 3000   # the tokens were billed


def test_refusal_is_invalid(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(refusal="I can't help with that request.")]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "declined (refusal)" in d["rationale"]
    assert "help with that request" in d["rationale"] and d["status"] == "completed"
    assert d["cost_usd"] == pytest.approx(USAGE_COST)


@pytest.mark.parametrize("reason, hint", [("max_output_tokens", "--max-output-tokens"), ("content_filter", None)])
def test_incomplete_response_is_invalid(monkeypatch, reason, hint):
    # a cut-off reply is never used, even when its text happens to parse
    for text in ('{"call": "gen', json.dumps(GOOD)):
        monkeypatch.setattr(urllib.request, "urlopen",
                            FakeAPI([response(text=text, status="incomplete", incomplete={"reason": reason})]))
        d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
        assert d["call"] == "invalid" and f"incomplete (reason {reason}" in d["rationale"]
        assert (hint in d["rationale"]) if hint else ("--max-output-tokens" not in d["rationale"])
        assert d["status"] == "incomplete" and d["incomplete_reason"] == reason
        assert d["cost_usd"] == pytest.approx(USAGE_COST)


def test_failed_cancelled_and_malformed_responses_are_invalid(monkeypatch):
    failed = response(status="failed", error={"code": "server_error", "message": "The model failed"}, usage={})
    monkeypatch.setattr(urllib.request, "urlopen",
                        FakeAPI([failed, response(GOOD, status="cancelled"), b"<html>oops</html>", b"[1, 2]"]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "server_error: The model failed" in d["rationale"] and d["cost_usd"] == 0.0
    assert "status is 'cancelled'" in op.decide(PACKET, FAKE_KEY, sleep=no_wait)["rationale"]
    assert op.decide(PACKET, FAKE_KEY, sleep=no_wait)["rationale"] == "the API response body is not JSON"
    assert op.decide(PACKET, FAKE_KEY, sleep=no_wait)["rationale"] == "the API response is not a JSON object"


def test_an_internal_error_is_an_invalid_decision(monkeypatch):
    def boom(resp):
        raise RuntimeError(f"unexpected {FAKE_KEY}")

    monkeypatch.setattr(op, "parse_response", boom)
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD)]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and d["rationale"] == "internal error: RuntimeError: unexpected <redacted>"
    assert d["cost_usd"] == pytest.approx(USAGE_COST)


# ----------------------------------------------------------------------------- retries

def test_429_then_200_is_retried(monkeypatch):
    api = FakeAPI([http_error(429, "rate_limit_error", "slow down", "slow_down", {"retry-after": "3"}),
                   response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = op.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert d["call"] == "handling_error" and d["attempts"] == 2
    assert len(api.requests) == 2 and waits == [3.0]
    assert api.requests[0]["body"] == api.requests[1]["body"]


def test_gives_up_after_two_retries_on_5xx(monkeypatch):
    api = FakeAPI([http_error(500), http_error(503, "server_error", "overloaded", "server_is_overloaded"),
                   http_error(502)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = op.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert len(api.requests) == 3 and waits == [2.0, 4.0]
    assert d["call"] == "invalid" and "HTTP 502" in d["rationale"] and "after 3 attempts" in d["rationale"]
    assert d["cost_usd"] == 0.0 and d["input_tokens"] == 0


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_other_errors_are_not_retried(monkeypatch, code):
    api = FakeAPI([http_error(code, "invalid_request_error", "bad request")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = op.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert len(api.requests) == 1 and waits == []
    assert d["call"] == "invalid" and d["rationale"] == f"HTTP {code} invalid_request_error: bad request"


@pytest.mark.parametrize("err_type, err_code", [
    ("insufficient_quota", "credit_balance_exhausted"),
    ("insufficient_quota", None),
    ("invalid_request_error", "project_spend_limit_exceeded"),
])
def test_quota_and_spend_429s_are_not_retried(monkeypatch, err_type, err_code):
    api = FakeAPI([http_error(429, err_type, "You exceeded your current quota.", err_code, {"retry-after": "1"}),
                   response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = op.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert len(api.requests) == 1 and waits == []
    assert d["call"] == "invalid" and d["rationale"].startswith(f"HTTP 429 {err_type}: You exceeded")


def test_no_retry_that_would_overrun_the_time_budget(monkeypatch):
    # bench.run stops the command at 600 s, so a long retry-after must end the attempt instead
    api = FakeAPI([http_error(429, "rate_limit_error", "slow down", "slow_down", {"retry-after": "30"}),
                   response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = op.decide(PACKET, FAKE_KEY, timeout_s=20, sleep=waits.append)
    assert len(api.requests) == 1 and waits == [] and 0 < api.requests[0]["timeout"] <= 20
    assert d["call"] == "invalid" and d["rationale"] == "HTTP 429 rate_limit_error: slow down (code slow_down)"


def test_retry_after_is_capped_and_a_date_falls_back_to_backoff(monkeypatch):
    api = FakeAPI([http_error(503, headers={"retry-after": "600"}), response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    assert op.decide(PACKET, FAKE_KEY, sleep=waits.append)["call"] == "handling_error" and waits == [60.0]
    assert op._retry_wait(1, "Wed, 21 Oct 2026 07:28:00 GMT") == 2.0 and op._retry_wait(2, None) == 4.0
    assert op._retry_wait(1, "nan") == 2.0 and op._retry_wait(1, "-5") == 0.0


@pytest.mark.parametrize("exc", [urllib.error.URLError("no route to host"), TimeoutError("timed out")])
def test_network_errors_and_timeouts_are_not_retried(monkeypatch, exc):
    api = FakeAPI([exc, response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert len(api.requests) == 1
    assert d["call"] == "invalid" and d["rationale"] in ("network error: URLError: no route to host",
                                                         "network error: TimeoutError: timed out")


def test_an_error_body_that_is_not_json_is_shown_raw(monkeypatch):
    err = urllib.error.HTTPError(op.API_URL, 413, "Too Large", {}, io.BytesIO(b"<html>413 Too Large</html>"))
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([err]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and d["rationale"] == "HTTP 413 <html>413 Too Large</html>"


# ----------------------------------------------------------------------------- no answer vs an invalid answer

@pytest.mark.parametrize("script, kwargs, why", [
    ([http_error(500), http_error(503), http_error(502)], {}, "after 3 attempts"),
    ([http_error(429, "insufficient_quota", "You exceeded your current quota.", "insufficient_quota")], {},
     "HTTP 429"),
    ([TimeoutError("timed out")], {}, "network error"),
    ([], {"timeout_s": 0.5}, "no time left"),
    ([b"<html>502</html>"], {}, "not JSON"),
    ([response(status="failed", error={"code": "server_error", "message": "The model failed"}, usage={})], {},
     "server_error: The model failed"),
], ids=["5xx after retries", "quota", "timeout", "time budget spent", "unreadable body", "status failed"])
def test_a_call_that_got_no_answer_is_marked_no_answer(monkeypatch, script, kwargs, why):
    """bench --retry-invalid asks these again: the model never answered (status failed is the API's own
    error, as an HTTP 5xx would be)."""
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI(script))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait, **kwargs)
    assert d["call"] == "invalid" and why in d["rationale"] and d["no_answer"] is True


@pytest.mark.parametrize("resp, why", [
    (response(text="I think the response is genuine."), "not JSON"),
    (response(text=json.dumps(dict(GOOD, suspect_wells="B11"))), "suspect_wells must be"),
    (response(text='{"call": "gen', status="incomplete", incomplete={"reason": "max_output_tokens"}),
     "--max-output-tokens"),
    (response(text=json.dumps(GOOD), status="incomplete", incomplete={"reason": "content_filter"}), "content_filter"),
    (response(refusal="I can't help with that request."), "declined"),
], ids=["not JSON", "wrong shape", "cut off at the cap", "filtered", "refusal"])
def test_an_invalid_reply_from_the_model_stands(monkeypatch, resp, why):
    """Asking these again would give the model extra tries, so they carry no no_answer mark."""
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([resp]))
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and why in d["rationale"] and "no_answer" not in d


def test_nothing_sent_is_no_answer(monkeypatch, capsys, network_guard):
    assert op.API_KEY_ENV == "OPENAI_API_KEY"
    for packet, key, kw in ((PACKET, None, {}), ([PACKET], FAKE_KEY, {}), (dict(PACKET, hidden={}), FAKE_KEY, {}),
                            (PACKET, "sk-proj-abc\ndef-0000", {}), (PACKET, FAKE_KEY, {"effort": "none"})):
        d = op.decide(packet, key, sleep=no_wait, **kw)
        assert d["call"] == "invalid" and d["no_answer"] is True, d["rationale"]
    code, d, _, _ = run_main(monkeypatch, capsys, PACKET, [])          # no key in the environment
    assert code == 1 and d["no_answer"] is True and "OPENAI_API_KEY is not set" in d["rationale"]
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    for stdin, argv in (("not json", []), (PACKET, ["--effort", "none"]), (PACKET, ["--timeout", "0"])):
        code, d, _, _ = run_main(monkeypatch, capsys, stdin, argv)
        assert code == 1 and d["call"] == "invalid" and d["no_answer"] is True, argv
    assert network_guard == []


def test_an_internal_error_is_no_answer_only_before_a_reply(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(f"unexpected {FAKE_KEY}")

    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([response(GOOD)]))
    monkeypatch.setattr(op, "parse_response", boom)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["rationale"] == "internal error: RuntimeError: unexpected <redacted>" and "no_answer" not in d
    monkeypatch.setattr(op, "call_api", boom)
    d = op.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and d["no_answer"] is True and FAKE_KEY not in json.dumps(d)


# ----------------------------------------------------------------------------- cost

def test_prices_match_the_model_pages():
    assert op.PRICES_PER_MTOK["gpt-6.2-astra"] == {"input": 8.0, "cached_input": 0.4, "output": 40.0}
    assert op.PRICES_PER_MTOK["gpt-6-astra"] == {"input": 10.0, "cached_input": 1.0, "output": 50.0}
    assert op.DEFAULT_MODEL in op.PRICES_PER_MTOK


def test_cost_from_usage():
    assert op.cost_usd(USAGE) == pytest.approx(0.1848)        # reasoning is not billed a second time
    assert op.cost_usd({"input_tokens": 250_000, "output_tokens": 1_000_000}) == pytest.approx(2.0 + 40.0)
    assert op.cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(16.0 + 60.0)
    # cache writes by retention, $10 for 30 min and $20 for 12 h (the caching guide's example usage)
    u = {"input_tokens": 12000, "output_tokens": 1000,
         "input_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 7000,
                                  "cache_write_tokens_details": {"ttl_30m_tokens": 3000, "ttl_12h_tokens": 4000}}}
    assert op.cost_usd(u) == pytest.approx((1000 * 8 + 4000 * 0.4 + 3000 * 10 + 4000 * 20 + 1000 * 40) / 1e6)
    del u["input_tokens_details"]["cache_write_tokens_details"]   # no split: every write at the 30 min rate
    assert op.cost_usd(u) == pytest.approx((1000 * 8 + 4000 * 0.4 + 7000 * 10 + 1000 * 40) / 1e6)
    # over 272K input tokens: input and cache rates double and output is 1.5x, for the whole request
    big = {"input_tokens": 300_000, "input_tokens_details": {"cached_tokens": 100_000},
           "output_tokens": 10_000, "output_tokens_details": {"reasoning_tokens": 8_000}}
    assert op.cost_usd(big) == pytest.approx((200_000 * 16 + 100_000 * 0.8 + 10_000 * 60) / 1e6)
    assert op.cost_usd(big) == pytest.approx(3.88)
    assert op.cost_usd({"input_tokens": 272_000}) == pytest.approx(272_000 * 8 / 1e6)
    assert op.cost_usd({"input_tokens": 272_001}) == pytest.approx(272_001 * 16 / 1e6)
    assert op.cost_usd(USAGE, "gpt-6-astra") == pytest.approx((8000 * 10 + 2000 * 1 + 3000 * 50) / 1e6)
    assert op.cost_usd({}) == 0.0 and op.cost_usd(None) == 0.0
    assert op.cost_usd(USAGE, "some-other-model") is None


# ----------------------------------------------------------------------------- hidden fields and the key

@pytest.mark.parametrize("leak", [
    {"hidden": {"kind": "fault_well"}},
    {"derived": {"fits": {"test-1": {"truth": 1.0}}}},
    {"robot_log": [{"is_fault": True}]},
    {"plate_map": {"B11": {"affected": True}}},
    {"notes": {"Truths": {}}},
])
def test_hidden_fields_are_refused_before_anything_is_sent(monkeypatch, capsys, leak):
    packet = dict(PACKET, **leak)
    for layout in (False, True):
        with pytest.raises(op.HiddenFieldError):
            op.build_request(packet, top_level_instructions=layout)
    api = FakeAPI([response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = op.decide(packet, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "hidden-answer keys" in d["rationale"]
    # neither a real run nor a dry run shows the packet to anyone
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    for argv in ([], ["--dry-run"]):
        code, d2, _, err = run_main(monkeypatch, capsys, packet, argv)
        assert code == 1 and d2["call"] == "invalid" and "hidden-answer keys" in d2["rationale"]
        assert err == ""
    assert api.requests == []


@pytest.mark.parametrize("key", [FAKE_KEY, "plain-test-key-0042"])
def test_the_key_never_reaches_stdout_or_stderr(monkeypatch, capsys, key):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    echo = f"Incorrect API key provided: {key}. Sent as Authorization: Bearer {key}"
    api = FakeAPI([http_error(401, "invalid_request_error", echo, "invalid_api_key"),
                   response(refusal=f"echo {key}")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    for _ in range(2):
        code, d, out, err = run_main(monkeypatch, capsys, PACKET, [])
        assert code == 1 and d["call"] == "invalid" and "<redacted>" in d["rationale"]
        assert key not in out and key not in err
    assert len(api.requests) == 2 and api.requests[0]["headers"]["authorization"] == f"Bearer {key}"
    code, d, out, err = run_main(monkeypatch, capsys, PACKET, ["--dry-run"])
    assert code == 0 and json.loads(err)["headers"]["Authorization"] == "Bearer <redacted>"
    assert key not in out and key not in err
    # anything shaped like an OpenAI key or a bearer token goes too, even when it is not the key in use
    assert (op._scrub("leaked sk-proj-abcDEF_123-xyz9 and Bearer abc.def here", None)
            == "leaked <redacted> and Bearer <redacted> here")


def test_a_key_a_header_cannot_carry_is_refused_unsent(network_guard):
    d = op.decide(PACKET, "sk-proj-abc\ndef-0000", sleep=no_wait)
    assert d["call"] == "invalid" and "cannot carry" in d["rationale"] and "def-0000" not in d["rationale"]
    assert network_guard == []


# ----------------------------------------------------------------------------- command line

def test_missing_key_is_an_invalid_decision(monkeypatch, capsys, network_guard):
    code, d, out, _ = run_main(monkeypatch, capsys, PACKET, [])
    assert code == 1 and len(out.strip().splitlines()) == 1
    assert d["call"] == "invalid" and "OPENAI_API_KEY is not set" in d["rationale"]
    assert network_guard == []


def test_cli_prints_one_json_decision_on_its_last_line(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    api = FakeAPI([response(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    argv = ["--effort", "xhigh", "--max-output-tokens", "24000", "--timeout", "100"]
    code, d, out, err = run_main(monkeypatch, capsys, PACKET, argv)
    assert code == 0 and len(out.strip().splitlines()) == 1 and err == ""
    for k in ("call", "suspect_wells", "exclude_wells", "next", "rationale", "model", "provider", "effort",
              "latency_s", "cost_usd", "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"):
        assert k in d
    assert d["call"] == "handling_error" and d["provider"] == "openai" and d["effort"] == "xhigh"
    (r,) = api.requests
    assert r["body"]["reasoning"] == {"effort": "xhigh"} and r["body"]["max_output_tokens"] == 24000
    assert 0 < r["timeout"] <= 100


def test_dry_run_writes_the_redacted_request_and_sends_nothing(monkeypatch, capsys, network_guard):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    code, d, out, err = run_main(monkeypatch, capsys, PACKET, ["--dry-run", "--max-output-tokens", "20000"])
    assert code == 0 and network_guard == [] and len(out.strip().splitlines()) == 1
    # nothing was sent, so no answer from the model: bench --retry-invalid would ask it for real
    assert d == {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
                 "rationale": "dry run: nothing sent", "no_answer": True, "model": "gpt-6.2-astra",
                 "provider": "openai", "effort": "high", "latency_s": 0.0, "cost_usd": 0.0, "input_tokens": 0,
                 "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0}
    shown = json.loads(err)
    assert shown["dry_run"] is True and shown["url"] == op.API_URL
    assert shown["headers"] == {"Authorization": "Bearer <redacted>", "Content-Type": "application/json"}
    assert shown["body"] == op.build_request(PACKET, max_output_tokens=20000)
    assert FAKE_KEY not in out and FAKE_KEY not in err
    monkeypatch.delenv("OPENAI_API_KEY")
    code, d, _, err = run_main(monkeypatch, capsys, PACKET, ["--dry-run", "--top-level-instructions"])
    shown = json.loads(err)
    assert code == 0 and shown["headers"]["Authorization"] == "Bearer <not set>"
    assert shown["body"]["instructions"] == dp.SYSTEM_PROMPT and network_guard == []


@pytest.mark.parametrize("stdin, argv, why", [
    ("not json", ["--dry-run"], "JSON packet"),
    ([PACKET], [], "not a JSON object"),
    (PACKET, ["--max-output-tokens", "nope"], "bad command line"),
    (PACKET, ["--effort", "none"], "bad command line"),
    (PACKET, ["--max-output-tokens", "8"], "at least 16"),
    (PACKET, ["--timeout", "0"], "--timeout must be"),
    (PACKET, ["--timeout", "inf"], "--timeout must be"),
])
def test_bad_input_is_an_invalid_decision(monkeypatch, capsys, network_guard, stdin, argv, why):
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    code, d, out, _ = run_main(monkeypatch, capsys, stdin, argv)
    assert code == 1 and d["call"] == "invalid" and why in d["rationale"]
    assert len(out.strip().splitlines()) == 1 and network_guard == []


# ----------------------------------------------------------------------------- fairness and the bench

@pytest.fixture(scope="module")
def two_cases():
    plan = build(Config(assay="ip1", fmt="96", pipette="p1000"))
    return [cases.make_case(plan, "clean", 101), cases.make_case(plan, "fault_well", 101)]


def test_fairness_same_prompt_budget_and_checks_as_claude(two_cases):
    for c in two_cases:
        packet = c["packet"]
        claude, openai = cp.build_request(packet), op.build_request(packet)
        developer, user = openai["input"]
        # the same instructions, then the same user text, read in the same order
        assert developer == {"role": "developer", "content": claude["system"]}
        assert user == {"role": "user", "content": claude["messages"][0]["content"]}
        flat = op.build_request(packet, top_level_instructions=True)
        assert flat["instructions"] == claude["system"] and flat["input"] == claude["messages"][0]["content"]
        # the same schema enforced, the same reasoning level, the same output cap
        assert openai["text"]["format"]["schema"] == claude["output_config"]["format"]["schema"]
        assert openai["reasoning"]["effort"] == claude["output_config"]["effort"] == "high"
        assert openai["max_output_tokens"] == claude["max_tokens"]
    assert cp.DEFAULT_EFFORT == op.DEFAULT_EFFORT == "high" and cp.EFFORTS == op.EFFORTS
    # one validator for both, and the same reply text becomes the same decision through either adapter
    assert cp.validate_decision is op.validate_decision is dp.validate_decision
    assert cp.check_key is op.check_key is dp.check_key      # and the same keys refused before sending
    text = "```json\n" + json.dumps(GOOD) + "\n```"
    claude_reply = {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
    assert cp.parse_response(claude_reply) == op.parse_response(response(text=text))


def test_real_packets_pass_the_guard_and_whole_cases_do_not(two_cases):
    for c in two_cases:
        op.build_request(c["packet"])
        with pytest.raises(op.HiddenFieldError):
            op.build_request({"packet": c["packet"], "hidden": c["hidden"]})


def test_bench_runs_both_adapters_end_to_end_in_dry_run(monkeypatch, network_guard, two_cases):
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(ROOT) + (os.pathsep + old if old else ""))
    py = shlex.quote(sys.executable)
    models = {"opus-5.5": f"{py} -m flexbench.claude_policy --dry-run",
              "astra-6.2": f"{py} -m flexbench.openai_policy --dry-run"}
    rows = bench.run(two_cases, models=models, timeout=120)
    assert len(rows) == 2 * (len(bench.BUILTIN) + 2)
    mine = [r for r in rows if r["policy"] == "astra-6.2"]
    assert [r["case_id"] for r in mine] == [c["packet"]["case_id"] for c in two_cases]
    for r in mine:
        d = r["decision"]
        assert d["call"] == "invalid" and d["rationale"] == "dry run: nothing sent"   # not the hidden-field refusal
        assert r["version"] == "gpt-6.2-astra" and r["cost_usd"] == 0.0 and r["latency_s"] == 0.0
        assert d["provider"] == "openai" and d["input_tokens"] == 0 and d["output_tokens"] == 0
    summary = bench.summarize(rows)["policies"]
    assert summary["astra-6.2"]["n"] == 2 and summary["astra-6.2"]["invalid"] == 2
    assert summary["astra-6.2"]["cost_usd_total"] == 0.0 and summary["opus-5.5"]["invalid"] == 2
    assert network_guard == []
