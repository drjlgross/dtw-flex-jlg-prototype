"""GPT-6.2 Astra (OpenAI) as a benchmark policy: one case packet in, one decision out.

    python -m flexbench.openai_policy [--model gpt-6.2-astra] [--effort high] [--max-output-tokens 16000]
                                      [--timeout 540] [--dry-run] [--top-level-instructions]
    python -m flexbench bench --model "astra-6.2=.venv/bin/python -m flexbench.openai_policy"

The same contract as claude_policy. The packet arrives as JSON on stdin. The last line of
stdout is one JSON decision with the fields score.score reads (call, suspect_wells,
exclude_wells, next, rationale) plus model (the model the response says served it; the
requested one when there is no response), provider "openai", effort, latency_s (wall time
of the API exchange, retries and waits included), cost_usd, input_tokens (cached and
cache-write tokens included), cached_input_tokens, cache_write_tokens, output_tokens
(reasoning included) and reasoning_tokens. Any failure prints a decision with call
"invalid" and the reason in rationale; a failure with no answer from the model (no key, bad
input, a dry run, an HTTP or network error, a timeout, a response with status failed) also
carries no_answer true, so bench --retry-invalid asks it again, while an invalid reply from
the model stands. A packet with a hidden-answer key at any depth is refused before a
request is built. The API key is read from OPENAI_API_KEY (API_KEY_ENV), is never printed
or logged, and is scrubbed from any error text.

The prompt is the Claude policy's: SYSTEM_PROMPT, user_text(packet) and DECISION_SCHEMA
come from decision_prompt, and the reply is checked by the same validate_decision.

One Responses API request through urllib (no SDK), retried as below. Facts read on
2026-12-06 from https://developers.openai.com/api/ (docs/models/gpt-6.2-astra.md,
docs/models/gpt-6-astra.md, docs/guides/latest-model.md, docs/guides/reasoning.md,
docs/guides/structured-outputs.md, docs/guides/prompt-caching.md,
docs/guides/error-codes.md, reference/resources/responses/methods/create.md):
- POST https://api.openai.com/v1/responses, headers Authorization: Bearer <key> and
  Content-Type: application/json. gpt-6.2-astra: Responses and Chat Completions,
  structured outputs, 1,050,000 context, 922,000 max input, 128,000 max output.
- prompt order: "Models starting with GPT-6.2 append top-level instructions after input in
  the Responses API" (latest-model guide), which puts stable instructions in a developer
  message first in input instead. So SYSTEM_PROMPT is sent as that developer message and
  the user text as the user message: the model reads the instructions, then the packet and
  the schema, the order Claude reads its system prompt and user turn. Both texts are byte
  for byte the Claude ones. --top-level-instructions sends {"instructions": SYSTEM_PROMPT,
  "input": user text} instead, which this model reads with the instructions last.
- reasoning {"effort": ...}: "high" by default, the level the Claude policy sends. The model
  page says "none" is rejected and lists no levels or default. low, medium, high, xhigh and
  max are the API's values without none and minimal (the GPT-6.2 guide says to move from
  those to low); they are the five the gpt-6-astra page lists.
- no temperature, top_p, top_logprobs or logprobs: the GPT-6.2 guide says to omit them, so
  answers are not deterministic. Repeat a case to see the spread.
- text.format {"type": "json_schema", "name": "decision", "schema": DECISION_SCHEMA,
  "strict": true}. Strict mode wants an object at the root, additionalProperties false and
  every property required on each object; anyOf (below the root, each branch valid), enum
  and number are supported. DECISION_SCHEMA meets all of that, so it is sent unchanged.
- max_output_tokens caps visible plus reasoning tokens (API minimum 16). OpenAI suggests
  reserving at least 25,000 while experimenting; the default here is 16,000, the cap the
  Claude policy uses, so both models get the same budget. store false (the API default is
  true).
- the reply: the JSON is in output_text items of the message output item; a refusal is a
  {"type": "refusal", "refusal": ...} item there. status incomplete (incomplete_details.reason
  max_output_tokens, content_filter, ...) or failed (error.code, error.message) is "invalid".
- usage: input_tokens includes input_tokens_details.cached_tokens and cache_write_tokens;
  output_tokens includes output_tokens_details.reasoning_tokens (the reasoning guide's
  example: 75 in, 1186 out of which 1024 reasoning, 1261 total), so reasoning bills once.
- price per million tokens, standard tier: gpt-6.2-astra input $8, cached input $0.40,
  output $40, cache writes $10 (30 min) or $20 (12 h); gpt-6-astra $10, $1, $50, writes
  $12.50. Over 272K input tokens the input and cache rates double and output is 1.5x, for
  the whole request. cost_usd is None for a model without a price here, or when the
  response names a service_tier other than "default" or "auto" (none is sent, so the
  project's tier applies: "auto", which is "default" unless the project is set otherwise;
  the reference's example response says "auto"; a response that names none is priced as
  standard).
- retries: at most 2, only on HTTP 429 or 5xx, and never on a 429 for credit, spend, usage
  or quota limits (the error-codes guide: retrying those "won't restore API access"). The
  wait is the API's retry-after when sent (at most 60 s), else 2 s then 4 s. Network errors
  and timeouts are not retried. Everything fits in --timeout seconds (default 540), under
  the 600 s bench.run gives each command.
- prompt caching: no prompt_cache_options is sent, and the reference says its mode "Defaults
  to implicit" (one breakpoint OpenAI places at the end of the latest eligible message). So
  each new packet (far over the 1,024-token minimum) pays cache writes at 1.25x input, and a
  repeat of it within 30 min can read at the cached rate; cost_usd counts both from the usage.

Not settled by those pages: whether gpt-6.2-astra takes xhigh and max, its default effort,
and the full JSON body of an HTTP error (error.type, error.code and error.message are read;
anything else is shown raw).
"""
from __future__ import annotations

import argparse
import copy
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request

from .decision_prompt import (  # noqa: F401  the prompt and checks the Claude policy uses too
    CALLS, DECISION_SCHEMA, SCHEMA_TEXT, SYSTEM_PROMPT, HiddenFieldError, PolicyError, _last_json_object,
    assert_no_hidden, check_key, invalid, no_answer, user_text, validate_decision,
)

API_KEY_ENV = "OPENAI_API_KEY"      # bench checks it before a run (bench.check_keys)
API_URL = "https://api.openai.com/v1/responses"
DEFAULT_MODEL = "gpt-6.2-astra"
DEFAULT_MAX_OUTPUT_TOKENS = 16000   # reasoning and reply share this cap; the Claude policy's cap too
MIN_OUTPUT_TOKENS = 16              # the API's minimum for max_output_tokens
DEFAULT_EFFORT = "high"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_RETRIES = 2
MAX_RETRY_AFTER_S = 60.0
DEFAULT_TIMEOUT_S = 540.0           # all attempts together; bench.run stops the command at 600 s
FORMAT_NAME = "decision"
PROVIDER = "openai"

# USD per million tokens, standard tier, prompts up to 272K input tokens
PRICES_PER_MTOK = {
    "gpt-6.2-astra": {"input": 8.00, "cached_input": 0.40, "output": 40.00},
    "gpt-6-astra": {"input": 10.00, "cached_input": 1.00, "output": 50.00},
}
# cache writes, USD per million tokens, by retention. The gpt-6-astra page lists one write
# price ($12.50); its 12 h rate is the caching guide's 2.5x input rule. A model missing here
# uses that rule: 1.25x input for 30 min, 2.5x for 12 h.
CACHE_WRITE_PER_MTOK = {
    "gpt-6.2-astra": {"30m": 10.00, "12h": 20.00},
    "gpt-6-astra": {"30m": 12.50, "12h": 25.00},
}
LONG_CONTEXT_INPUT_TOKENS = 272_000  # above this the whole request bills at long-context rates
LONG_CONTEXT_INPUT_X = 2.0           # input, cached input and cache writes
LONG_CONTEXT_OUTPUT_X = 1.5
# service_tier values priced with the table above. "auto" (the request default, and the value in the
# API reference's example response) is the project's tier: "default" unless the project is set otherwise
STANDARD_TIERS = (None, "default", "auto")

# 429 error types and codes for credit, spend, usage and quota limits: waiting does not help
NO_RETRY_429 = frozenset({
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded",
    "project_spend_limit_exceeded", "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
})


# ----------------------------------------------------------------------------- request

def build_request(packet: dict, model: str = DEFAULT_MODEL, max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
                  effort: str = DEFAULT_EFFORT, top_level_instructions: bool = False) -> dict:
    """Responses API body. The packet is checked first, so hidden keys never leave."""
    assert_no_hidden(packet)
    if effort not in EFFORTS:
        raise PolicyError(f"effort must be one of {', '.join(EFFORTS)}; got {effort!r}"[:200])
    try:
        n = int(max_output_tokens)
    except (TypeError, ValueError, OverflowError):
        n = None
    if n is None or n != max_output_tokens or n < MIN_OUTPUT_TOKENS:
        raise PolicyError(f"max_output_tokens must be a whole number of at least {MIN_OUTPUT_TOKENS}")
    text = user_text(packet)
    if top_level_instructions:
        prompt = {"instructions": SYSTEM_PROMPT, "input": text}
    else:
        # GPT-6.2 models read top-level instructions after the input; a leading developer
        # message keeps the Claude order: instructions, then the packet and the schema
        prompt = {"input": [{"role": "developer", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": text}]}
    return {
        "model": model,
        **prompt,
        "reasoning": {"effort": effort},
        "text": {"format": {"type": "json_schema", "name": FORMAT_NAME,
                            "schema": copy.deepcopy(DECISION_SCHEMA), "strict": True}},
        "max_output_tokens": n,
        "store": False,
    }


def request_headers(api_key: str) -> dict:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


# ----------------------------------------------------------------------------- transport

def _retry_wait(attempt: int, retry_after) -> float:
    """Seconds before retry number `attempt` (1-based): retry-after if sent (at most 60), else 2, 4."""
    if retry_after is not None:
        try:
            s = float(retry_after)
        except (TypeError, ValueError):
            s = math.nan              # an HTTP date or junk: use the backoff
        if math.isfinite(s):
            return min(max(s, 0.0), MAX_RETRY_AFTER_S)
    return 2.0 * 2 ** (attempt - 1)


def _error_info(e: urllib.error.HTTPError) -> tuple[str, set]:
    """'type: message (code c)' from an error body, and the type and code for the retry rule."""
    try:
        raw = e.read(4000) or b""
    except Exception:  # noqa: BLE001
        raw = b""
    finally:
        e.close()
    try:
        err = json.loads(raw)["error"]
        if not isinstance(err, dict):
            raise TypeError("error is not an object")
    except Exception:  # noqa: BLE001  not the documented shape: show the start of the body
        return raw.decode("utf-8", "replace")[:200].strip() or str(e.reason or ""), set()
    kind, code, message = err.get("type"), err.get("code"), err.get("message")
    text = f"{kind or 'error'}: {message or ''}".strip()
    if code and code != kind:
        text += f" (code {code})"
    return text, {str(x) for x in (kind, code) if x}


def _retryable(status: int, labels: set) -> bool:
    if 500 <= status <= 599:
        return True
    return status == 429 and not (labels & NO_RETRY_429)


def call_api(body: dict, api_key: str, *, retries: int = MAX_RETRIES, timeout_s: float = DEFAULT_TIMEOUT_S,
             sleep=time.sleep, url: str = API_URL) -> tuple[dict, int]:
    """POST the body; retry at most `retries` times, only on 429 (not quota) or 5xx. Returns (response, attempts)."""
    check_key(api_key, API_KEY_ENV)     # http.client would put such a key into its error text
    data = json.dumps(body).encode("utf-8")
    t0 = time.monotonic()
    attempt = 0
    while True:
        attempt += 1
        left = timeout_s - (time.monotonic() - t0)
        if left < 1.0:
            raise PolicyError(f"no time left for attempt {attempt} ({timeout_s:g} s budget)")
        req = urllib.request.Request(url, data=data, headers=request_headers(api_key), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=left) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            text, labels = _error_info(e)
            msg = f"HTTP {e.code} {text}"
            if _retryable(e.code, labels) and attempt <= retries:
                wait = _retry_wait(attempt, e.headers.get("retry-after") if e.headers else None)
                if wait < timeout_s - (time.monotonic() - t0) - 1.0:
                    sleep(wait)
                    continue
            raise PolicyError(msg + (f" (after {attempt} attempts)" if attempt > 1 else "")) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise PolicyError(f"network error: {type(e).__name__}: {getattr(e, 'reason', e)}") from None
        try:
            resp = json.loads(raw)
        except ValueError:
            raise PolicyError("the API response body is not JSON") from None
        if not isinstance(resp, dict):
            raise PolicyError("the API response is not a JSON object")
        return resp, attempt


# ----------------------------------------------------------------------------- response

def _count(x) -> int:
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else 0


def _obj(x) -> dict:
    return x if isinstance(x, dict) else {}


def _int_tree(d, depth: int = 0) -> dict:
    """The integer fields of a usage block, nested details included."""
    out = {}
    for k, v in _obj(d).items():
        if isinstance(v, int) and not isinstance(v, bool):
            out[k] = v
        elif isinstance(v, dict) and depth < 2:
            out[k] = _int_tree(v, depth + 1)
    return out


def cost_usd(usage: dict, model: str = DEFAULT_MODEL) -> float | None:
    """Dollars for one response at standard-tier prices; None for a model without a price here.

    Uncached input at the input rate, cached_tokens at the cached rate, cache writes at the
    rate of their retention (all at 30 min when the usage gives no split), output (reasoning
    included, so never added again) at the output rate; long-context rates for the whole
    request when input_tokens is over 272,000."""
    p = PRICES_PER_MTOK.get(model)
    if p is None:
        return None
    u = _obj(usage)
    ind = _obj(u.get("input_tokens_details"))
    total_in, out = _count(u.get("input_tokens")), _count(u.get("output_tokens"))
    cached = _count(ind.get("cached_tokens"))
    split = _obj(ind.get("cache_write_tokens_details"))
    if "ttl_30m_tokens" in split or "ttl_12h_tokens" in split:
        w30, w12 = _count(split.get("ttl_30m_tokens")), _count(split.get("ttl_12h_tokens"))
    else:                                       # no retention split: every write at the 30 min rate
        w30, w12 = _count(ind.get("cache_write_tokens")), 0
    plain = max(total_in - cached - w30 - w12, 0)
    w = CACHE_WRITE_PER_MTOK.get(model) or {"30m": 1.25 * p["input"], "12h": 2.5 * p["input"]}
    x_in, x_out = ((LONG_CONTEXT_INPUT_X, LONG_CONTEXT_OUTPUT_X) if total_in > LONG_CONTEXT_INPUT_TOKENS
                   else (1.0, 1.0))
    dollars = (x_in * (plain * p["input"] + cached * p["cached_input"] + w30 * w["30m"] + w12 * w["12h"])
               + x_out * out * p["output"])
    return round(dollars / 1e6, 6)


def usage_meta(resp: dict, requested_model: str) -> dict:
    """The model that served the reply, token counts, cost and status."""
    served = resp.get("model")
    served = served if isinstance(served, str) and served.strip() else requested_model
    usage = _obj(resp.get("usage"))
    ind, outd = _obj(usage.get("input_tokens_details")), _obj(usage.get("output_tokens_details"))
    tier = resp.get("service_tier")
    out = {"model": served,
           "input_tokens": _count(usage.get("input_tokens")),
           "cached_input_tokens": _count(ind.get("cached_tokens")),
           "cache_write_tokens": _count(ind.get("cache_write_tokens")),
           "output_tokens": _count(usage.get("output_tokens")),
           "reasoning_tokens": _count(outd.get("reasoning_tokens")),
           "cost_usd": cost_usd(usage, served) if tier in STANDARD_TIERS else None,
           "status": resp.get("status"), "usage": _int_tree(usage)}
    if tier is not None:
        out["service_tier"] = tier
    reason = _obj(resp.get("incomplete_details")).get("reason")
    if reason is not None:
        out["incomplete_reason"] = reason
    return out


def parse_response(resp: dict) -> dict:
    """The decision inside a Responses API response, validated; PolicyError otherwise."""
    status = resp.get("status")
    if status == "failed":
        err = _obj(resp.get("error"))
        raise PolicyError(f"the response failed ({err.get('code')}: {err.get('message')})"[:300])
    texts, refusals = [], []
    for item in resp.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue                            # reasoning items and anything else
        for part in item.get("content") or []:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "refusal":
                refusals.append(str(part.get("refusal") or ""))
            elif part.get("type") == "output_text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
    if refusals:
        raise PolicyError(f"the model declined (refusal): {' '.join(refusals)[:160]!r}")
    if status == "incomplete":
        reason = _obj(resp.get("incomplete_details")).get("reason")
        hint = "; raise --max-output-tokens" if reason == "max_output_tokens" else ""
        raise PolicyError(f"the response is incomplete (reason {reason}{hint})")
    if status not in (None, "completed"):
        raise PolicyError(f"the response status is {status!r}, not completed"[:200])
    text = "\n".join(texts).strip()
    if not text:
        raise PolicyError(f"no output_text in the reply (status {status})")
    try:
        obj = json.loads(text)
    except ValueError:
        obj = _last_json_object(text)
        if obj is None:
            raise PolicyError(f"the reply is not JSON: {text[:160]!r}") from None
    return validate_decision(obj)


# ----------------------------------------------------------------------------- policy

_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_*\-]{8,}")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[^\s\"',;]+")


def _scrub(text: str, api_key: str | None) -> str:
    """One line, at most 400 characters, with the key (or anything shaped like a key) removed."""
    if api_key:
        # the key as given and as repr or JSON would escape it; longest first so no piece is left
        for form in sorted({api_key, repr(api_key)[1:-1], json.dumps(api_key)[1:-1]}, key=len, reverse=True):
            if form:
                text = text.replace(form, "<redacted>")
    text = _BEARER_RE.sub("Bearer <redacted>", text)
    return " ".join(_KEY_RE.sub("<redacted>", text).split())[:400]


def _meta(model: str, effort: str) -> dict:
    return {"model": model, "provider": PROVIDER, "effort": effort, "latency_s": 0.0, "cost_usd": 0.0,
            "input_tokens": 0, "cached_input_tokens": 0, "cache_write_tokens": 0, "output_tokens": 0,
            "reasoning_tokens": 0}


def decide(packet, api_key: str | None, *, model: str = DEFAULT_MODEL,
           max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS, effort: str = DEFAULT_EFFORT,
           top_level_instructions: bool = False, timeout_s: float = DEFAULT_TIMEOUT_S, sleep=time.sleep) -> dict:
    """Ask the model for one decision. Every failure comes back as call "invalid", never raised;
    those with no answer from the model (no key, bad input, an HTTP or network error, a timeout,
    status failed) also carry no_answer true."""
    t0 = time.monotonic()
    meta = _meta(model, effort)
    replied = False
    try:
        body = build_request(packet, model, max_output_tokens, effort, top_level_instructions)
        if not api_key:
            raise PolicyError(f"{API_KEY_ENV} is not set; no request sent")
        resp, attempts = call_api(body, api_key, timeout_s=timeout_s, sleep=sleep)
        # status failed is the API's own error (as an HTTP 5xx would be), not an answer from the model
        replied = resp.get("status") != "failed"
        meta.update(usage_meta(resp, model), attempts=attempts)   # billed even if the reply is unusable
        meta["latency_s"] = round(time.monotonic() - t0, 2)
        return {**parse_response(resp), **meta}
    except PolicyError as e:
        why = str(e)
    except Exception as e:  # noqa: BLE001  the bench needs a decision whatever happens
        why = f"internal error: {type(e).__name__}: {e}"
    meta["latency_s"] = round(time.monotonic() - t0, 2)
    return (invalid if replied else no_answer)(_scrub(why, api_key), **meta)


def _emit(d: dict) -> int:
    print(json.dumps(d))
    return 0 if d.get("call") in CALLS else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.openai_policy",
                                 description="Read a case packet on stdin; print one decision as JSON.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model id (default {DEFAULT_MODEL})")
    ap.add_argument("--effort", choices=EFFORTS, default=DEFAULT_EFFORT,
                    help=f"reasoning.effort (default {DEFAULT_EFFORT}, the level the Claude policy sends)")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS,
                    help=f"cap on reasoning plus reply tokens (default {DEFAULT_MAX_OUTPUT_TOKENS})")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                    help=f"seconds for all attempts together (default {DEFAULT_TIMEOUT_S:g})")
    ap.add_argument("--dry-run", action="store_true",
                    help="send nothing: write the request (key redacted) to stderr, print a 'dry run' decision")
    ap.add_argument("--top-level-instructions", action="store_true",
                    help="send the instructions as the top-level instructions field, which GPT-6.2 models "
                         "read after the packet (default: a developer message before it)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        if not e.code:
            return 0                                  # --help
        return _emit(no_answer("bad command line (see stderr)", **_meta(DEFAULT_MODEL, DEFAULT_EFFORT)))
    meta = _meta(a.model, a.effort)
    key = os.environ.get(API_KEY_ENV, "").strip() or None
    # every failure below is before a request: decide() never raises, so these are no_answer
    try:
        if a.max_output_tokens < MIN_OUTPUT_TOKENS:
            raise PolicyError(f"--max-output-tokens must be at least {MIN_OUTPUT_TOKENS}")
        if not (math.isfinite(a.timeout) and a.timeout > 0):
            raise PolicyError("--timeout must be a positive number of seconds")
        try:
            packet = json.loads(sys.stdin.read())
        except ValueError as e:
            raise PolicyError(f"could not read a JSON packet on stdin: {e}") from None
        if a.dry_run:
            body = build_request(packet, a.model, a.max_output_tokens, a.effort, a.top_level_instructions)
            shown = request_headers("<redacted>" if key else "<not set>")
            sys.stderr.write(json.dumps({"dry_run": True, "url": API_URL, "headers": shown, "body": body},
                                        indent=1) + "\n")
            _emit(no_answer("dry run: nothing sent", **meta))
            return 0
        return _emit(decide(packet, key, model=a.model, max_output_tokens=a.max_output_tokens, effort=a.effort,
                            top_level_instructions=a.top_level_instructions, timeout_s=a.timeout))
    except PolicyError as e:
        return _emit(no_answer(_scrub(str(e), key), **meta))
    except Exception as e:  # noqa: BLE001  the bench needs a decision line whatever happens
        return _emit(no_answer(_scrub(f"internal error: {type(e).__name__}: {e}", key), **meta))


if __name__ == "__main__":
    sys.exit(main())
