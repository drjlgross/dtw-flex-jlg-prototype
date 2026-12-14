"""Claude policy: request shape, reply parsing, retries, cost, the hidden-field guard
and a dry-run pass through bench.run. urllib is mocked: nothing here reaches the network."""
from __future__ import annotations

import http.client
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
from flexbench.design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent
FAKE_KEY = "sk-ant-test-0000-not-a-real-key"
GOOD = {"call": "handling_error", "suspect_wells": ["b11", "B11 "], "exclude_wells": ["B11"],
        "next": {"type": "repeat", "well": "b11"}, "rationale": "B11 holds half the expected volume."}
USAGE = {"input_tokens": 9000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 1000,
         "output_tokens": 2500, "output_tokens_details": {"thinking_tokens": 2100}}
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
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return attempts


class FakeResponse(io.BytesIO):
    status = 200

    def __init__(self, payload: dict):
        super().__init__(json.dumps(payload).encode())
        self.headers = {"request-id": "req_test"}


class FakeAPI:
    """Replays a script of replies (dicts) or HTTPErrors and records every request."""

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


def reply(decision=None, text=None, stop="end_turn", usage=None, model=cp.DEFAULT_MODEL, details=None):
    content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text is not None or decision is not None:
        content.append({"type": "text", "text": text if text is not None else json.dumps(decision)})
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "stop_details": details, "usage": usage or dict(USAGE)}


def http_error(code: int, err_type: str = "overloaded_error", message: str = "Overloaded", headers=None):
    body = json.dumps({"type": "error", "error": {"type": err_type, "message": message}}).encode()
    return urllib.error.HTTPError(cp.API_URL, code, "error", headers or {}, io.BytesIO(body))


def run_main(monkeypatch, capsys, packet, argv):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(packet)))
    code = cp.main(argv)
    out, err = capsys.readouterr()
    return code, json.loads(out.strip().splitlines()[-1]), out, err


# ----------------------------------------------------------------------------- request

def test_request_sends_model_headers_and_schema(monkeypatch):
    api = FakeAPI([reply(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "handling_error"
    (r,) = api.requests
    assert r["url"] == "https://api.anthropic.com/v1/messages" and r["method"] == "POST"
    assert r["headers"]["x-api-key"] == FAKE_KEY
    assert r["headers"]["anthropic-version"] == "2026-10-21"
    assert r["headers"]["content-type"] == "application/json"
    assert "anthropic-beta" not in r["headers"]
    assert 0 < r["timeout"] <= cp.DEFAULT_TIMEOUT_S
    b = r["body"]
    assert b["model"] == "claude-opus-5-5"
    assert b["max_tokens"] == 16000
    assert b["thinking"] == {"type": "adaptive"}
    assert b["output_config"] == {"effort": "high",
                                  "format": {"type": "json_schema", "schema": cp.DECISION_SCHEMA}}
    # this model and API version reject sampling settings; no fallback unless asked
    assert not {"temperature", "top_p", "top_k", "fallbacks"} & set(b)
    assert b["system"] == cp.SYSTEM_PROMPT
    assert [m["role"] for m in b["messages"]] == ["user"]
    text = b["messages"][0]["content"]
    # system prompt states the task; the user turn is the packet, then the exact schema
    assert text.index(json.dumps(PACKET, separators=(",", ":"))) < text.index(cp.SCHEMA_TEXT)
    for word in ('"handling_error"', '"suspect_wells"', '"exclude_wells"', '"new_concentration"', '"rationale"'):
        assert word in text
    for word in ("genuine", "handling error", "wells", "one extra experiment"):
        assert word in cp.SYSTEM_PROMPT.replace("-", " ").lower()


def test_schema_is_strict_for_structured_outputs():
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)

    objs = list(objects(cp.DECISION_SCHEMA))
    assert len(objs) == 4      # the decision and the three shapes of next
    for o in objs:
        assert o["additionalProperties"] is False and set(o["required"]) == set(o["properties"])
    kinds = [o["properties"]["type"]["enum"] for o in cp.DECISION_SCHEMA["properties"]["next"]["anyOf"]]
    assert kinds == [["repeat"], ["new_concentration"], ["none"]]


def test_fallback_is_opt_in(monkeypatch):
    api = FakeAPI([reply(GOOD, model="claude-opus-4-8")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(PACKET, FAKE_KEY, fallback=True, sleep=no_wait)
    r = api.requests[0]
    assert r["body"]["fallbacks"] == "default"
    assert r["headers"]["anthropic-beta"] == "server-side-fallback-2026-07-01"
    assert d["model"] == "claude-opus-4-8"    # the model that answered, not the one asked
    assert d["cost_usd"] is None               # no price kept here for that model


# ----------------------------------------------------------------------------- replies

def test_good_reply_becomes_a_scored_decision(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(GOOD)]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "handling_error"
    assert d["suspect_wells"] == ["B11"] and d["exclude_wells"] == ["B11"]
    assert d["next"] == {"type": "repeat", "well": "B11"}
    assert d["rationale"] == GOOD["rationale"]
    assert d["model"] == "claude-opus-5-5" and d["effort"] == "high" and d["attempts"] == 1
    assert d["input_tokens"] == 10000 and d["output_tokens"] == 2500 and d["thinking_tokens"] == 2100
    assert d["cost_usd"] == pytest.approx((9000 * 4 + 1000 * 0.2 + 2500 * 20) / 1e6)
    assert isinstance(d["latency_s"], float) and d["latency_s"] >= 0
    assert d["stop_reason"] == "end_turn"


def test_reply_with_prose_around_the_json_still_parses(monkeypatch):
    dec = {"call": "genuine", "suspect_wells": [], "exclude_wells": [],
           "next": {"type": "new_concentration", "final_uM": 30}, "rationale": "both series agree"}
    text = "Here is the decision.\n```json\n" + json.dumps(dec) + "\n```"
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(text=text)]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "genuine" and d["next"] == {"type": "new_concentration", "final_uM": 30.0}


@pytest.mark.parametrize("text, why", [
    ("I think the response is genuine.", "not JSON"),
    ('{"call": "genuine", "suspect_wells": [', "not JSON"),
    (json.dumps(dict(GOOD, call="maybe")), "call must be"),
    (json.dumps(dict(GOOD, next={"type": "repeat"})), "next must be"),
    (json.dumps(dict(GOOD, suspect_wells="B11")), "suspect_wells must be"),
])
def test_unusable_reply_is_invalid_but_still_costed(monkeypatch, text, why):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(text=text)]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and why in d["rationale"]
    assert d["suspect_wells"] == [] and d["exclude_wells"] == [] and d["next"] == {"type": "none"}
    assert d["cost_usd"] == pytest.approx(0.0862) and d["output_tokens"] == 2500   # the tokens were billed


@pytest.mark.parametrize("uM", [float("inf"), float("nan"), 10 ** 400], ids=["infinity", "NaN", "an int of 401 digits"])
def test_a_concentration_no_float_can_hold_is_the_wrong_shape(monkeypatch, uM):
    """An int too big for a float raised OverflowError in the shared check, so the reply became an
    internal error instead of the model's own answer in the wrong shape."""
    text = json.dumps(dict(GOOD, call="genuine", next={"type": "new_concentration", "final_uM": uM}))
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(text=text)]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "next must be" in d["rationale"] and "no_answer" not in d


def test_truncated_reply_says_to_raise_max_tokens(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(text='{"call": "gen', stop="max_tokens")]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "max_tokens" in d["rationale"] and "--max-tokens" in d["rationale"]


def test_refusal_is_invalid_with_its_category(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen",
                        FakeAPI([reply(stop="refusal", details={"type": "refusal", "category": "bio"})]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "refusal" in d["rationale"] and "bio" in d["rationale"]
    assert d["stop_reason"] == "refusal"


# ----------------------------------------------------------------------------- retries

def test_retries_429_then_succeeds(monkeypatch):
    api = FakeAPI([http_error(429, "rate_limit_error", "slow down", {"retry-after": "3"}), reply(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = cp.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert d["call"] == "handling_error" and d["attempts"] == 2
    assert len(api.requests) == 2 and waits == [3.0]
    assert api.requests[0]["body"] == api.requests[1]["body"]


def test_gives_up_after_two_retries_on_5xx(monkeypatch):
    api = FakeAPI([http_error(529), http_error(500, "api_error", "boom"), http_error(529)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = cp.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert len(api.requests) == 3 and waits == [2.0, 4.0]
    assert d["call"] == "invalid" and "HTTP 529" in d["rationale"] and "after 3 attempts" in d["rationale"]
    assert d["cost_usd"] == 0.0 and d["input_tokens"] == 0


def test_no_retry_that_would_overrun_the_time_budget(monkeypatch):
    # bench.run stops the command at 600 s, so a long retry-after must end the attempt instead
    api = FakeAPI([http_error(429, "rate_limit_error", "slow down", {"retry-after": "30"}), reply(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = cp.decide(PACKET, FAKE_KEY, timeout_s=20, sleep=waits.append)
    assert len(api.requests) == 1 and waits == [] and 0 < api.requests[0]["timeout"] <= 20
    assert d["call"] == "invalid" and d["rationale"] == "HTTP 429 rate_limit_error: slow down"


@pytest.mark.parametrize("code", [400, 401, 404, 413])
def test_no_retry_on_other_errors(monkeypatch, code):
    api = FakeAPI([http_error(code, "invalid_request_error", "bad request")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    waits = []
    d = cp.decide(PACKET, FAKE_KEY, sleep=waits.append)
    assert len(api.requests) == 1 and waits == []
    assert d["call"] == "invalid" and d["rationale"] == f"HTTP {code} invalid_request_error: bad request"


def test_network_error_is_invalid_without_retry(monkeypatch):
    api = FakeAPI([urllib.error.URLError("no route to host")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert len(api.requests) == 1
    assert d["call"] == "invalid" and d["rationale"] == "network error: URLError: no route to host"


@pytest.mark.parametrize("key", [FAKE_KEY, "plain-test-key-0042"])
def test_error_text_never_carries_the_key(monkeypatch, key):
    api = FakeAPI([http_error(401, "authentication_error", f"invalid x-api-key {key}")])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(PACKET, key, sleep=no_wait)
    assert d["call"] == "invalid" and key not in json.dumps(d) and "<redacted>" in d["rationale"]
    assert cp._scrub("leaked sk-ant-api03-abcDEF_123-xyz here", None) == "leaked <redacted> here"


@pytest.mark.parametrize("key", ["sk-ant-test-0000\n", "sk-ant-test-0000\r\n", "sk-\nant-test-0000",
                                 "sk-ant test-0000"],
                         ids=["LF at the end", "CRLF at the end", "LF inside", "a space inside"])
def test_a_key_a_header_cannot_carry_is_refused_unsent(monkeypatch, key):
    """openai_policy refused such a key before sending; this adapter sent it, and the error text of
    http.client, which refuses the header, could carry the key into the row."""
    api = FakeAPI([reply(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(PACKET, key, sleep=no_wait)
    assert api.requests == [] and d["call"] == "invalid" and d["no_answer"] is True
    assert d["rationale"] == "ANTHROPIC_API_KEY holds characters an HTTP header cannot carry; nothing sent"


def test_the_scrub_removes_the_key_as_http_client_and_json_escape_it():
    """http.client shows a key with a line break as Python escapes it (a backslash, then n); the
    scrub looked for the key as given only, so that text kept it."""
    key = "plain-test-key\n0042"
    conn = http.client.HTTPConnection("localhost")      # nothing connects: putheader only checks the value
    conn.putrequest("POST", "/v1/messages")
    with pytest.raises(ValueError) as e:
        conn.putheader("x-api-key", key)
    text = f"internal error: {type(e.value).__name__}: {e.value}"
    assert "plain-test-key" in text
    assert cp._scrub(text, key) == "internal error: ValueError: Invalid header value b'<redacted>'"
    assert cp._scrub(json.dumps({"key": key}), key) == '{"key": "<redacted>"}'


# ----------------------------------------------------------------------------- no answer vs an invalid answer

class RawResponse(io.BytesIO):
    """A 200 response whose body is these bytes."""
    status = 200
    headers: dict = {}


@pytest.mark.parametrize("script, kwargs, why", [
    ([http_error(529), http_error(529), http_error(529)], {}, "after 3 attempts"),
    ([http_error(400, "invalid_request_error", "bad request")], {}, "HTTP 400"),
    ([urllib.error.URLError("no route to host")], {}, "network error"),
    ([], {"timeout_s": 0.5}, "no time left"),
], ids=["5xx after retries", "4xx", "network error", "time budget spent"])
def test_a_call_that_got_no_reply_is_marked_no_answer(monkeypatch, script, kwargs, why):
    """bench --retry-invalid asks these again: the model never answered."""
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI(script))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait, **kwargs)
    assert d["call"] == "invalid" and why in d["rationale"] and d["no_answer"] is True


def test_no_key_bad_input_and_an_unreadable_body_are_no_answer(monkeypatch, network_guard):
    for packet, key in ((PACKET, None), ([PACKET], FAKE_KEY), (dict(PACKET, hidden={"kind": "x"}), FAKE_KEY)):
        d = cp.decide(packet, key, sleep=no_wait)
        assert d["call"] == "invalid" and d["no_answer"] is True, d["rationale"]
    assert network_guard == []
    for raw, why in ((b"<html>502</html>", "the API response body is not JSON"),
                     (b"[1, 2]", "the API response is not a JSON object")):
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None, raw=raw: RawResponse(raw))
        d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
        assert d["rationale"] == why and d["no_answer"] is True


@pytest.mark.parametrize("resp, why", [
    (reply(text="I think the response is genuine."), "not JSON"),
    (reply(text=json.dumps(dict(GOOD, call="maybe"))), "call must be"),
    (reply(text='{"call": "gen', stop="max_tokens"), "--max-tokens"),
    (reply(stop="refusal", details={"type": "refusal", "category": "bio"}), "refusal"),
], ids=["not JSON", "wrong shape", "cut off at the cap", "refusal"])
def test_an_invalid_reply_from_the_model_stands(monkeypatch, resp, why):
    """Asking these again would give the model extra tries, so they carry no no_answer mark."""
    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([resp]))
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and why in d["rationale"] and "no_answer" not in d


def test_an_internal_error_is_no_answer_only_before_a_reply(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError(f"unexpected {FAKE_KEY}")

    monkeypatch.setattr(urllib.request, "urlopen", FakeAPI([reply(GOOD)]))
    monkeypatch.setattr(cp, "parse_response", boom)
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["rationale"] == "internal error: RuntimeError: unexpected <redacted>" and "no_answer" not in d
    assert d["cost_usd"] == pytest.approx(0.0862)          # the reply was billed, and the row says so
    monkeypatch.setattr(cp, "call_api", boom)
    d = cp.decide(PACKET, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and d["no_answer"] is True and FAKE_KEY not in json.dumps(d)


def test_command_line_failures_send_nothing_and_are_no_answer(monkeypatch, capsys, network_guard):
    assert cp.API_KEY_ENV == "ANTHROPIC_API_KEY"
    code, d, _, _ = run_main(monkeypatch, capsys, PACKET, [])          # no key in the environment
    assert code == 1 and d["no_answer"] is True and "ANTHROPIC_API_KEY is not set" in d["rationale"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    for stdin, argv in (("not json", []), (PACKET, ["--max-tokens", "nope"]), (PACKET, ["--max-tokens", "0"])):
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin if isinstance(stdin, str) else json.dumps(stdin)))
        assert cp.main(argv) == 1
        d = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert d["call"] == "invalid" and d["no_answer"] is True, argv
    assert network_guard == []


# ----------------------------------------------------------------------------- cost

def test_cost_from_usage():
    u = {"input_tokens": 10000, "output_tokens": 2000, "cache_read_input_tokens": 1000,
         "cache_creation_input_tokens": 500}
    # $4 in, $20 out, $0.20 cache read, $5 cache write (5 min) per million tokens
    assert cp.cost_usd(u) == pytest.approx((10000 * 4 + 2000 * 20 + 1000 * 0.2 + 500 * 5) / 1e6)
    assert cp.cost_usd(u) == pytest.approx(0.0827)
    u["cache_creation"] = {"ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 300}
    assert cp.cost_usd(u) == pytest.approx((40000 + 40000 + 200 + 200 * 5 + 300 * 8) / 1e6)
    assert cp.cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(24.0)
    assert cp.cost_usd({}) == 0.0
    assert cp.cost_usd(u, "some-other-model") is None


# ----------------------------------------------------------------------------- hidden fields

@pytest.mark.parametrize("leak", [
    {"hidden": {"kind": "fault_well"}},
    {"derived": {"fits": {"test-1": {"truth": 1.0}}}},
    {"robot_log": [{"is_fault": True}]},
    {"plate_map": {"B11": {"affected": True}}},
    {"notes": {"Truths": {}}},
])
def test_hidden_fields_are_refused_before_anything_is_sent(monkeypatch, capsys, leak):
    packet = dict(PACKET, **leak)
    with pytest.raises(cp.HiddenFieldError):
        cp.assert_no_hidden(packet)
    with pytest.raises(cp.HiddenFieldError):
        cp.build_request(packet)
    api = FakeAPI([reply(GOOD)])
    monkeypatch.setattr(urllib.request, "urlopen", api)
    d = cp.decide(packet, FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "hidden-answer keys" in d["rationale"]
    # neither a real run nor a dry run shows the packet to anyone
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    for argv in ([], ["--dry-run"]):
        code, d2, _, err = run_main(monkeypatch, capsys, packet, argv)
        assert code == 1 and d2["call"] == "invalid" and "hidden-answer keys" in d2["rationale"]
        assert err == ""
    assert api.requests == []


def test_a_packet_must_be_a_json_object(monkeypatch, capsys, network_guard):
    d = cp.decide([PACKET], FAKE_KEY, sleep=no_wait)
    assert d["call"] == "invalid" and "not a JSON object" in d["rationale"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    code, d, _, _ = run_main(monkeypatch, capsys, [PACKET], [])
    assert code == 1 and "not a JSON object" in d["rationale"] and network_guard == []


def test_kind_is_not_a_hidden_key():
    # plate_map wells carry "kind" (dose or vehicle); only the answer's keys are refused
    cp.assert_no_hidden({"plate_map": {"B2": {"kind": "dose"}}, "answer_format": {"next": {"type": "repeat"}}})
    assert cp.hidden_keys({"a": [{"b": {"is_fault": 1}}]}) == ["packet.a[0].b.is_fault"]


# ----------------------------------------------------------------------------- command line

def test_missing_key_is_an_invalid_decision(monkeypatch, capsys, network_guard):
    code, d, out, _ = run_main(monkeypatch, capsys, PACKET, [])
    assert code == 1 and len(out.strip().splitlines()) == 1
    assert d["call"] == "invalid" and "ANTHROPIC_API_KEY is not set" in d["rationale"]
    for k in ("model", "latency_s", "cost_usd", "input_tokens", "output_tokens"):
        assert k in d
    assert network_guard == []


def test_dry_run_writes_the_redacted_request_and_sends_nothing(monkeypatch, capsys, network_guard):
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    code, d, out, err = run_main(monkeypatch, capsys, PACKET, ["--dry-run", "--max-tokens", "20000"])
    assert code == 0 and network_guard == []
    # nothing was sent, so no answer from the model: bench --retry-invalid would ask it for real
    assert d == {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
                 "rationale": "dry run", "no_answer": True, "model": "claude-opus-5-5", "latency_s": 0.0,
                 "cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "effort": "high"}
    shown = json.loads(err)
    assert shown["dry_run"] is True and shown["url"] == cp.API_URL
    assert shown["headers"]["x-api-key"] == "<redacted>"
    assert shown["headers"]["anthropic-version"] == "2026-10-21"
    assert shown["body"]["model"] == "claude-opus-5-5" and shown["body"]["max_tokens"] == 20000
    assert shown["body"]["messages"][0]["content"].endswith(cp.SCHEMA_TEXT)
    assert FAKE_KEY not in out and FAKE_KEY not in err


def test_model_flag_and_bad_input(monkeypatch, capsys):
    code, d, _, err = run_main(monkeypatch, capsys, PACKET, ["--dry-run", "--model", "claude-sonnet-5-5"])
    assert code == 0 and d["model"] == "claude-sonnet-5-5"
    assert json.loads(err)["body"]["model"] == "claude-sonnet-5-5"
    monkeypatch.setattr(sys, "stdin", io.StringIO("not json"))
    assert cp.main(["--dry-run"]) == 1
    d = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert d["call"] == "invalid" and "JSON packet" in d["rationale"]
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(PACKET)))
    assert cp.main(["--max-tokens", "nope"]) == 1
    d = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert d["call"] == "invalid" and "bad command line" in d["rationale"]


# ----------------------------------------------------------------------------- bench, end to end

@pytest.fixture(scope="module")
def two_cases():
    plan = build(Config(assay="ip1", fmt="96", pipette="p1000"))
    return [cases.make_case(plan, "clean", 101), cases.make_case(plan, "fault_well", 101)]


def test_real_packets_pass_the_guard_and_whole_cases_do_not(two_cases):
    for c in two_cases:
        cp.assert_no_hidden(c["packet"])
        with pytest.raises(cp.HiddenFieldError):
            cp.assert_no_hidden({"packet": c["packet"], "hidden": c["hidden"]})


def test_bench_runs_the_policy_end_to_end_in_dry_run(monkeypatch, network_guard, two_cases):
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(ROOT) + (os.pathsep + old if old else ""))
    cmd = f"{shlex.quote(sys.executable)} -m flexbench.claude_policy --dry-run"
    rows = bench.run(two_cases, models={"opus-5.5": cmd}, timeout=120)
    assert len(rows) == 2 * (len(bench.BUILTIN) + 1)
    mine = [r for r in rows if r["policy"] == "opus-5.5"]
    assert [r["case_id"] for r in mine] == [c["packet"]["case_id"] for c in two_cases]
    for r in mine:
        d = r["decision"]
        assert d["call"] == "invalid" and d["rationale"] == "dry run"   # not the hidden-field refusal
        assert r["version"] == "claude-opus-5-5" and r["cost_usd"] == 0.0 and r["latency_s"] == 0.0
        assert d["input_tokens"] == 0 and d["output_tokens"] == 0
        assert r["next_choice"] == 0.0
    s = bench.summarize(rows)["policies"]["opus-5.5"]
    assert s["n"] == 2 and s["invalid"] == 2 and s["cost_usd_total"] == 0.0
    assert network_guard == []
