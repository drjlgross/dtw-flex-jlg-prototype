"""Operator go tokens: the operator's written go for 1 protocol file, on 1 robot, in 1 mode, for a limited time, once.

By Di Hu.

  python -m flexbench.go issue --protocol FILE --host HOST --mode practice|real --operator NAME [--minutes 60]
                               [--pass-criterion TEXT] [--go-dir DIR]
  python -m flexbench.go list [--go-dir DIR] [--json]
  python -m flexbench.go revoke TOKEN_ID [--go-dir DIR]

issue reads the robot's serial with GET /health (flexbench.robot's read-only client: nothing else is sent) and writes
a token bound to the protocol file's sha256, that serial and the mode, under the go folder (default ~/.flexbench/go,
readable by its owner only). The agent tools (flexbench.agent_tools) only read and spend tokens: no tool can issue
one. flex_start spends a token when it sends a run to the robot, and puts it back only when nothing was sent. A token
expires after --minutes (at most 480). --pass-criterion fixes the run's pass criterion before the run; the run record
(flexbench.runrecord) does not count without one.

Folder: <go-dir>/<id>.json are the tokens still valid to use, used/ the spent ones (with the run they started),
revoked/ the ones the operator took back.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import re
import sys
import time
import uuid

from . import robot
from .followup_io import sha256_file
from .runrecord import pass_criterion

SCHEMA = "flexbench.go/1"
DEFAULT_DIR = pathlib.Path("~/.flexbench/go")
MAX_MINUTES = 480
ID_RE = re.compile(r"go-[0-9a-f]{12}")


class GoError(Exception):
    """A token could not be issued, used or revoked; .code says why."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="seconds")


def folder(go_dir=None) -> pathlib.Path:
    d = pathlib.Path(go_dir or DEFAULT_DIR).expanduser()
    for sub in (d, d / "used", d / "revoked"):
        sub.mkdir(parents=True, exist_ok=True)
        os.chmod(sub, 0o700)
    return d


def _write(path: pathlib.Path, token: dict) -> None:
    part = path.with_name(path.name + ".part")
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(token, indent=1) + "\n")
    os.replace(part, path)


def issue(protocol, host: str, mode: str, operator: str, minutes: float = 60.0, go_dir=None,
          criterion_text: str | None = None, port: int = robot.PORT, now: float | None = None,
          timeout: float = 10.0) -> dict:
    """Write a token for this protocol file on the robot at host (its serial read from GET /health)."""
    path = pathlib.Path(protocol).expanduser().resolve()
    if mode not in robot.MODES:
        raise GoError("bad_mode", f"mode is practice or real, not {mode!r}")
    if not str(operator or "").strip():
        raise GoError("no_operator", "name the operator who gives the go (--operator)")
    if not path.is_file():
        raise GoError("no_protocol", f"{path} is not a file")
    if not 0 < float(minutes) <= MAX_MINUTES:
        raise GoError("bad_minutes", f"a token lasts more than 0 and at most {MAX_MINUTES} minutes")
    h = robot.Client(host, port, timeout).get("/health")
    serial = str(h.get("robot_serial") or "").strip()
    if not serial:
        raise GoError("no_serial", f"the robot at {robot.base_url(host, port)} reported no serial: no token")
    now = time.time() if now is None else float(now)
    expires = now + float(minutes) * 60.0
    sha = sha256_file(path)
    token = {"schema": SCHEMA, "id": f"go-{uuid.uuid4().hex[:12]}", "protocol_file": str(path),
             "protocol_name": path.name, "protocol_sha256": sha, "host": host, "robot_serial": serial,
             "robot_name": h.get("name"), "mode": mode, "operator": operator.strip(), "issued_at": _iso(now),
             "issued_ts": now, "expires_at": _iso(expires), "expires_ts": expires,
             "pass_criterion": pass_criterion(criterion_text, _iso(now)) if criterion_text else None,
             "statement": f"{operator.strip()} gives the go for 1 {mode.upper()} run of {path.name} (sha256 "
                          f"{sha[:12]}) on robot {serial}, until {_iso(expires)}."}
    _write(folder(go_dir) / f"{token['id']}.json", token)
    return token


def _read(path: pathlib.Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def tokens(go_dir=None, state: str = "active") -> list[dict]:
    """Tokens in one state (active, used, revoked), oldest first."""
    d = folder(go_dir)
    where = d if state == "active" else d / state
    out = [t for t in (_read(p) for p in sorted(where.glob("go-*.json"))) if t and t.get("schema") == SCHEMA]
    return sorted(out, key=lambda t: t.get("issued_ts", 0.0))


def load(go_dir, token_id: str) -> tuple[dict | None, str | None]:
    """(token, state) for a token id; (None, None) when there is no such token."""
    if not ID_RE.fullmatch(str(token_id)):
        return None, None
    d = folder(go_dir)
    for state, where in (("active", d), ("used", d / "used"), ("revoked", d / "revoked")):
        t = _read(where / f"{token_id}.json")
        if t:
            return t, state
    return None, None


def problem(token: dict, sha: str, serial: str, mode: str, now: float) -> tuple[str, str] | None:
    """Why this active token does not allow this start, or None."""
    if token.get("protocol_sha256") != sha:
        return "token_wrong_protocol", (f"go token {token['id']} is for {token.get('protocol_name')} (sha256 "
                                        f"{str(token.get('protocol_sha256'))[:12]}), not this file (sha256 {sha[:12]})")
    if token.get("robot_serial") != serial:
        return "token_wrong_robot", f"go token {token['id']} is for robot {token.get('robot_serial')}, not {serial}"
    if token.get("mode") != mode:
        return "token_wrong_mode", f"go token {token['id']} is for a {token.get('mode')} run, not {mode}"
    if float(token.get("expires_ts", 0.0)) <= now:
        return "token_expired", f"go token {token['id']} expired at {token.get('expires_at')}"
    return None


def select(go_dir, sha: str, serial: str, mode: str, now: float, token_id: str | None = None):
    """The token that allows this start: (token, None), or (None, (code, message)) saying why none does."""
    if token_id is not None:
        t, state = load(go_dir, token_id)
        if t is None:
            return None, ("no_token", f"no go token {token_id}")
        if state != "active":
            return None, (f"token_{state}", f"go token {token_id} was {state}" +
                          (" (a token starts 1 run)" if state == "used" else ""))
        why = problem(t, sha, serial, mode, now)
        return (None, why) if why else (t, None)
    live = tokens(go_dir)
    for t in reversed(live):                       # the newest token that fits
        if problem(t, sha, serial, mode, now) is None:
            return t, None
    if not live:
        spent = [t for t in tokens(go_dir, "used") if t.get("protocol_sha256") == sha
                 and t.get("robot_serial") == serial and t.get("mode") == mode]
        if spent:
            return None, ("token_used", f"go token {spent[-1]['id']} for this file, robot and mode was used "
                                        "already (a token starts 1 run); ask the operator for a new one")
        return None, ("no_token", f"no go token: the operator issues one with python -m flexbench.go issue "
                                  f"--protocol FILE --host HOST --mode {mode} --operator NAME")
    near = [t for t in live if t.get("protocol_sha256") == sha] or live
    near = [t for t in near if t.get("robot_serial") == serial] or near
    near = [t for t in near if t.get("mode") == mode] or near
    return None, problem(near[-1], sha, serial, mode, now)


def consume(go_dir, token: dict, info: dict) -> bool:
    """Spend a token (an atomic move to used/); False if it is no longer there to spend."""
    d = folder(go_dir)
    src, dst = d / f"{token['id']}.json", d / "used" / f"{token['id']}.json"
    try:
        os.rename(src, dst)
    except FileNotFoundError:
        return False
    _write(dst, {**token, "used": info})
    return True


def restore(go_dir, token: dict) -> None:
    """Put back a token whose start sent nothing to the robot, unless the operator revoked it meanwhile."""
    d = folder(go_dir)
    src, revoked = d / "used" / f"{token['id']}.json", d / "revoked" / f"{token['id']}.json"
    if revoked.exists():
        src.unlink(missing_ok=True)
        return
    _write(src, {k: v for k, v in token.items() if k != "used"})
    os.rename(src, d / f"{token['id']}.json")
    if revoked.exists():                 # revoked between the check and the move: it stays revoked
        (d / f"{token['id']}.json").unlink(missing_ok=True)


def mark_used(go_dir, token_id: str, info: dict) -> None:
    """Add what the spent token started (run id, return code) to its file in used/."""
    path = folder(go_dir) / "used" / f"{token_id}.json"
    t = _read(path) or {}
    _write(path, {**t, "used": {**(t.get("used") or {}), **info}})


def revoke(go_dir, token_id: str, now: float | None = None) -> dict:
    """Revoke an active token. A token a start attempt holds (in used/ with no run yet) is revoked too: if that
    attempt sends nothing, restore() leaves it revoked instead of putting it back."""
    d = folder(go_dir)
    for _ in range(3):                  # a start may move the file between the read and the move
        t, state = load(go_dir, token_id)
        if t is None:
            raise GoError("no_token", f"no go token {token_id}")
        t = {**t, "revoked_at": _iso(time.time() if now is None else now)}
        if state == "used" and "run_id" not in (t.get("used") or {}):
            _write(d / "revoked" / f"{token_id}.json", {k: v for k, v in t.items() if k != "used"})
            return {**t, "note": "a start attempt was holding it; if that attempt sends nothing, it stays revoked"}
        if state != "active":
            raise GoError(f"token_{state}", f"go token {token_id} was {state} already")
        try:
            os.rename(d / f"{token_id}.json", d / "revoked" / f"{token_id}.json")
        except FileNotFoundError:
            continue
        _write(d / "revoked" / f"{token_id}.json", t)
        return t
    raise GoError("busy", f"go token {token_id} kept changing while it was being revoked; run revoke again")


# ------------------------------------------------------------------ command line
def _cmd_issue(a) -> int:
    try:
        t = issue(a.protocol, a.host, a.mode, a.operator, a.minutes, a.go_dir, a.pass_criterion, a.port)
    except GoError as e:
        print(f"REFUSED: {e.message}. No token was written.")
        return 2
    except (robot.RobotError, OSError, ValueError) as e:
        print(f"REFUSED: could not read the robot's serial ({e}). No token was written.")
        return 2
    print(f"go token {t['id']}")
    print(f"  {t['statement']}")
    print(f"  file {folder(a.go_dir) / (t['id'] + '.json')}")
    if not t["pass_criterion"]:
        print("  no pass criterion: the run's record will not count (add --pass-criterion TEXT)")
    print("  the agent's flex_start spends it on 1 run; revoke it with python -m flexbench.go revoke " + t["id"])
    return 0


def _cmd_list(a) -> int:
    rows = {s: tokens(a.go_dir, s) for s in ("active", "used", "revoked")}
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    now = time.time()
    for state, ts in rows.items():
        for t in ts:
            note = "EXPIRED" if state == "active" and t.get("expires_ts", 0) <= now else state
            run = (t.get("used") or {}).get("run_id")
            print(f"{t['id']}  {note:8s} {t.get('mode', '?'):8s} {t.get('protocol_name')} "
                  f"sha256 {str(t.get('protocol_sha256'))[:12]} robot {t.get('robot_serial')} "
                  f"by {t.get('operator')} until {t.get('expires_at')}" + (f" run {run}" if run else ""))
    if not any(rows.values()):
        print(f"no go tokens in {folder(a.go_dir)}")
    return 0


def _cmd_revoke(a) -> int:
    try:
        t = revoke(a.go_dir, a.token_id)
    except GoError as e:
        print(f"REFUSED: {e.message}")
        return 2
    print(f"revoked {t['id']} ({t['protocol_name']}, {t['mode']}, robot {t['robot_serial']})"
          + (f": {t['note']}" if t.get("note") else ""))
    return 0


def _add_commands(p: argparse.ArgumentParser) -> None:
    sub = p.add_subparsers(dest="go_cmd", required=True, metavar="COMMAND")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--go-dir", default=None, help=f"token folder (default {DEFAULT_DIR})")
    s = sub.add_parser("issue", parents=[common], help="give the go for 1 run of 1 protocol file on 1 robot")
    s.add_argument("--protocol", required=True, help="the protocol file (its sha256 is bound to the token)")
    s.add_argument("--host", required=True, help="robot IP or IP:PORT (its serial is read with GET /health)")
    s.add_argument("--port", type=int, default=robot.PORT, help=f"robot-server port (default {robot.PORT})")
    s.add_argument("--mode", required=True, type=str.lower, choices=robot.MODES)
    s.add_argument("--operator", required=True, help="who gives the go")
    s.add_argument("--minutes", type=float, default=60.0, help=f"how long it stays valid (default 60, at most "
                                                               f"{MAX_MINUTES})")
    s.add_argument("--pass-criterion", default=None, help="the run's pass criterion, fixed now (the run record "
                                                          "does not count without one)")
    s.set_defaults(go_fn=_cmd_issue)
    s = sub.add_parser("list", parents=[common], help="tokens: valid, used and revoked")
    s.add_argument("--json", action="store_true")
    s.set_defaults(go_fn=_cmd_list)
    s = sub.add_parser("revoke", parents=[common], help="take back a token not used yet")
    s.add_argument("token_id")
    s.set_defaults(go_fn=_cmd_revoke)


def add_parser(sub) -> argparse.ArgumentParser:
    """Add the 'go' command group to flexbench's subcommands (python -m flexbench go ...)."""
    p = sub.add_parser("go", help="operator go tokens for agent starts: issue, list, revoke",
                       description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_commands(p)
    p.set_defaults(fn=lambda a: a.go_fn(a))
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.go", description="\n\n".join(__doc__.split("\n\n")[:3]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    _add_commands(ap)
    a = ap.parse_args(argv)
    return a.go_fn(a)


if __name__ == "__main__":
    sys.exit(main())
