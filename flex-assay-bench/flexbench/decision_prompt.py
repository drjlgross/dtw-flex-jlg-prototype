"""The prompt, the decision schema, the reply checks and the API key check every model policy shares.

claude_policy (Anthropic) and openai_policy (OpenAI) both import these names, so both
models read the same instructions and the same user text (the packet, then the schema),
are held to the same JSON shape, have their replies checked by the same
validate_decision, and refuse the same unsendable keys (check_key). Nothing here talks to
a network.
"""
from __future__ import annotations

import json
import math

# ----------------------------------------------------------------------------- prompt

CALLS = ("genuine", "handling_error")

# keys only the hidden answer carries (cases.make_case); a packet holding any is refused
FORBIDDEN_KEYS = ("hidden", "truth", "truths", "affected", "is_fault")

SYSTEM_PROMPT = """\
You review one simulated run of a cell-based GPCR assay that an Opentrons Flex liquid handler \
prepared. The focal compound's dose response looks unexpected. Decide, from the case packet alone, \
whether that response is genuine or was caused by a liquid-handling error.

The case packet is JSON. It holds the plate map (compound, series, column and final concentration of \
every assay well), the expected and the camera-measured volume of each well on the assay plate and \
the dilution plate, a summary of the robot's run log, the plate reader export, and the derived \
responses with curve fits. Its layout field explains how the plates are laid out.

Answer three things:
1. call: "handling_error" if a liquid-handling error caused the unexpected response, otherwise \
"genuine".
2. suspect_wells: the assay-plate wells whose readings the error changed (an empty list when the call \
is genuine). exclude_wells: the wells to leave out when the focal compound's curve is refit (often the \
same wells).
3. next: the one extra experiment that would be most informative. The budget is exactly one \
experiment: repeat one assay-plate well with a fresh preparation at that well's concentration, \
written {"type": "repeat", "well": "B11"}, or test the focal compound at one new final concentration \
in uM, written {"type": "new_concentration", "final_uM": 30.0}. Write {"type": "none"} only if no \
extra experiment would help.

The focal compound's curve is then refit without your excluded wells and with the result of your \
extra experiment. Use well names exactly as the plate map writes them. Give a short rationale (one or \
two sentences) that names the evidence. Reply with a single JSON object that matches the schema given \
after the packet, and nothing else."""

_WELLS = {"type": "array", "items": {"type": "string"}}


def _next_option(kind: str, **fields) -> dict:
    props = {"type": {"type": "string", "enum": [kind]}, **fields}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "call": {"type": "string", "enum": list(CALLS)},
        "suspect_wells": _WELLS,
        "exclude_wells": _WELLS,
        "next": {"anyOf": [_next_option("repeat", well={"type": "string"}),
                           _next_option("new_concentration", final_uM={"type": "number"}),
                           _next_option("none")]},
        "rationale": {"type": "string"},
    },
    "required": ["call", "suspect_wells", "exclude_wells", "next", "rationale"],
    "additionalProperties": False,
}
SCHEMA_TEXT = json.dumps(DECISION_SCHEMA, indent=1)


class PolicyError(Exception):
    """A failure that becomes a decision with call "invalid". Messages carry no secrets."""


class HiddenFieldError(PolicyError):
    """The packet carries a key that only the hidden answer should have."""


# ----------------------------------------------------------------------------- packet

def hidden_keys(obj, path: str = "packet") -> list[str]:
    """Paths of every key named like the hidden answer, at any depth."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}"
            if str(k).strip().lower() in FORBIDDEN_KEYS:
                out.append(p)
            out.extend(hidden_keys(v, p))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.extend(hidden_keys(v, f"{path}[{i}]"))
    return out


def assert_no_hidden(packet) -> None:
    """Refuse a packet that is not a JSON object or holds hidden, truth, affected or is_fault."""
    if not isinstance(packet, dict):
        raise PolicyError("the packet is not a JSON object; nothing sent")
    bad = hidden_keys(packet)
    if bad:
        raise HiddenFieldError("the packet carries hidden-answer keys, nothing sent: " + ", ".join(bad[:8]))


# ----------------------------------------------------------------------------- API key

def key_ok(api_key: str) -> bool:
    """Whether an HTTP header can carry this API key as it is: ASCII, printable, no whitespace.
    http.client refuses a value with a line break, and its error text holds the value."""
    return api_key.isascii() and api_key.isprintable() and not any(ch.isspace() for ch in api_key)


def check_key(api_key: str, var: str) -> None:
    """Refuse, before any request, a key a header cannot carry. The message names the variable the
    key came from (var), never the value."""
    if not key_ok(api_key):
        raise PolicyError(f"{var} holds characters an HTTP header cannot carry; nothing sent")


def user_text(packet: dict) -> str:
    """The packet as JSON, then the exact decision schema."""
    return ("Case packet (JSON):\n" + json.dumps(packet, separators=(",", ":"))
            + "\n\nReply with one JSON object and nothing else. It must match this JSON schema exactly:\n"
            + SCHEMA_TEXT)


# ----------------------------------------------------------------------------- reply

def _last_json_object(text: str):
    """The last top-level JSON object inside text (tolerates prose or code fences around it)."""
    dec, i, last = json.JSONDecoder(), 0, None
    while True:
        i = text.find("{", i)
        if i < 0:
            return last
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            last = obj
        i = end


def _is_number(x) -> bool:
    """A finite int or float, not a bool; an int too big for a float (JSON allows any length) is not one."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:
        return False


def validate_decision(obj) -> dict:
    """The five scored fields, in the shapes score.score reads; PolicyError otherwise."""
    if not isinstance(obj, dict):
        raise PolicyError("the decision is not a JSON object")
    call = obj.get("call")
    if call not in CALLS:
        raise PolicyError(f"call must be 'genuine' or 'handling_error', got {call!r}"[:200])
    wells = {}
    for k in ("suspect_wells", "exclude_wells"):
        v = obj.get(k) or []
        if not isinstance(v, list) or not all(isinstance(w, str) for w in v):
            raise PolicyError(f"{k} must be a list of well names")
        wells[k] = list(dict.fromkeys(w.strip().upper() for w in v if w.strip()))
    nxt = obj.get("next")
    kind = nxt.get("type") if isinstance(nxt, dict) else None
    if kind == "repeat" and isinstance(nxt.get("well"), str) and nxt["well"].strip():
        nxt = {"type": "repeat", "well": nxt["well"].strip().upper()}
    elif kind == "new_concentration" and _is_number(nxt.get("final_uM")):
        nxt = {"type": "new_concentration", "final_uM": float(nxt["final_uM"])}
    elif kind == "none":
        nxt = {"type": "none"}
    else:
        raise PolicyError(f"next must be a repeat, new_concentration or none object, got {nxt!r}"[:200])
    why = obj.get("rationale", "")
    return {"call": call, **wells, "next": nxt, "rationale": why if isinstance(why, str) else json.dumps(why)}


def invalid(rationale: str, **meta) -> dict:
    """The decision printed on any failure."""
    return {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
            "rationale": rationale, **meta}


def no_answer(rationale: str, **meta) -> dict:
    """invalid() for a call the model never answered: nothing was sent (no key, a key a header cannot
    carry, bad input, a dry run) or no reply was read (an HTTP or network error, a timeout). Its
    no_answer field lets bench --retry-invalid ask again; a model's own invalid reply has no such
    field and stands."""
    return invalid(rationale, no_answer=True, **meta)
