"""MCP server for the Flex agent tools (flexbench.agent_tools), over stdio, with no dependencies.

By Di Hu.

  python -m flexbench.mcp_server [--fake | --host HOST --allow-host] [--records DIR] [--go-dir DIR]
                                 [--protocols DIR ...] [--fake-port PORT]

--fake (the default): a FakeFlex on 127.0.0.1, in this process; nothing else is contacted. --host names a robot and
needs --allow-host too, the operator's own flag at server start: no tool can change the target. Records go to
--records (default out/agent/<UTC time>-<pid>); go tokens are read from --go-dir (default ~/.flexbench/go) and are
made only by the operator (python -m flexbench.go issue).

Claude Code (from the repository folder, or with PYTHONPATH set to it):
  claude mcp add flexbench -e PYTHONPATH=/path/to/flex-assay-bench -- \\
      /path/to/flex-assay-bench/.venv/bin/python -m flexbench.mcp_server --fake
Any MCP client that starts stdio servers takes the same command, for example in an mcpServers config:
  {"mcpServers": {"flexbench": {"command": "/path/to/flex-assay-bench/.venv/bin/python",
                                "args": ["-m", "flexbench.mcp_server", "--fake"],
                                "env": {"PYTHONPATH": "/path/to/flex-assay-bench"}}}}

Wire protocol: JSON-RPC 2.0, one JSON object per line on stdin and stdout (stdout carries nothing else; logs go to
stderr). Methods: initialize (protocolVersion negotiated among PROTOCOL_VERSIONS: the client's if supported, else
the newest here), notifications/initialized, ping, tools/list, tools/call (result: content [{type: "text", text:
the tool's JSON answer}] and isError). An unknown tool or arguments that are not an object answer -32602; a tool
that runs and fails answers isError true with its error code in the text.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import pathlib
import sys

from . import __version__, robot
from .agent_tools import FAKE_INSTRUMENTS, HostRefused, Toolbox
from .fakeflex import FakeFlex
from .runrecord import git_describe

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
INSTRUCTIONS = ("Tools for an Opentrons Flex. Check a protocol before sending it: protocol_analyze, then "
                "twin_rehearse (SIMULATED). flex_upload sends only bytes that passed both. flex_start moves the robot "
                "and needs the operator's go token for that protocol, robot and mode; no tool can make one. flex_stop "
                "is always allowed. No tool resumes a paused run or recovers a failed one: ask the operator. Every "
                "result has a label: SIMULATED, FAKE ROBOT or ROBOT.")


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


class Server:
    """Answers MCP messages with a Toolbox. handle() takes 1 parsed message (or a batch list) and returns the reply
    (None for a notification); serve() runs the stdio loop."""

    def __init__(self, toolbox: Toolbox, out=None, log=None):
        self.tb, self.out, self.log = toolbox, out or sys.stdout, log or sys.stderr
        self.version: str | None = None
        self.initialized = False

    def handle(self, msg):
        if isinstance(msg, list):                  # a batch (protocol 2025-03-26 and earlier)
            if not msg:
                return _error(None, -32600, "Invalid Request: empty batch")
            replies = [r for r in (self.handle(m) for m in msg) if r is not None]
            return replies or None
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
        if "method" not in msg:                    # a client's answer to a request this server never sends
            return None
        method, mid = msg["method"], msg.get("id")
        if not isinstance(method, str):
            return _error(mid, -32600, "Invalid Request: method is not a string")
        if "id" not in msg:                        # a notification: never answered
            if method == "notifications/initialized":
                self.initialized = True
            return None
        params = msg.get("params")
        if params is not None and not isinstance(params, dict):
            return _error(mid, -32602, "Invalid params: params must be an object")
        params = params or {}
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tb.specs()}
            elif method == "tools/call":
                result = self._call(params)
            else:
                return _error(mid, -32601, f"Method not found: {method}")
        except RpcError as e:
            return _error(mid, e.code, e.message)
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _initialize(self, params: dict) -> dict:
        asked = params.get("protocolVersion")
        self.version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return {"protocolVersion": self.version, "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "flexbench", "version": f"{__version__} ({git_describe()})"},
                "instructions": INSTRUCTIONS}

    def _call(self, params: dict) -> dict:
        name, args = params.get("name"), params.get("arguments")
        if not isinstance(name, str) or name not in {s["name"] for s in self.tb.specs()}:
            raise RpcError(-32602, f"Unknown tool: {name}")
        if args is not None and not isinstance(args, dict):
            raise RpcError(-32602, "Invalid params: arguments must be an object")
        with contextlib.redirect_stdout(self.log):     # a stray print never reaches the JSON-RPC channel
            r = self.tb.call(name, args or {})
        return {"content": [{"type": "text", "text": json.dumps(r, indent=1, default=str)}], "isError": not r["ok"]}

    def serve(self, inp=None) -> None:
        for line in inp or sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply = _error(None, -32700, "Parse error")
            else:
                reply = self.handle(msg)
            if reply is not None:
                self.out.write(json.dumps(reply) + "\n")
                self.out.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.mcp_server",
                                 description="\n\n".join(__doc__.split("\n\n")[:3]),
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--fake", action="store_true", help="a FakeFlex on 127.0.0.1 in this process (the default)")
    where.add_argument("--host", help="a robot: IP or IP:PORT (needs --allow-host)")
    ap.add_argument("--allow-host", action="store_true", help="the operator's own flag: allow the --host target")
    ap.add_argument("--port", type=int, default=robot.PORT, help=f"robot-server port (default {robot.PORT})")
    ap.add_argument("--fake-port", type=int, default=0, help="127.0.0.1 port for the fake (default: a free one)")
    ap.add_argument("--records", help="records folder (default out/agent/<UTC time>-<pid>)")
    ap.add_argument("--go-dir", help="go token folder (default ~/.flexbench/go)")
    ap.add_argument("--protocols", action="append", default=[], help="another protocol folder (repeatable)")
    a = ap.parse_args(argv)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    records = pathlib.Path(a.records) if a.records else ROOT / "out" / "agent" / f"{stamp}-{os.getpid()}"
    with contextlib.ExitStack() as stack:
        fake = None
        if not a.host:
            fake = stack.enter_context(FakeFlex(instruments=FAKE_INSTRUMENTS, advance_per_poll=25,
                                                stand_in_operator=True).serve(port=a.fake_port))
        try:
            tb = Toolbox(records, host=a.host, port=a.port, allow_host=a.allow_host, go_dir=a.go_dir, fake=fake,
                         protocol_roots=a.protocols)
        except HostRefused as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            return 2
        stack.callback(tb.close)
        target = f"FAKE ROBOT at {fake.host} (serial {fake.serial})" if fake else f"ROBOT at {a.host} (--allow-host)"
        print(f"flexbench MCP server on stdio: target {target}; records {tb.records}; go tokens {tb.go_dir}",
              file=sys.stderr)
        print(f"  the operator's go: python -m flexbench.go issue --protocol FILE --host {tb.host} --mode practice "
              f"--operator NAME --go-dir {tb.go_dir}", file=sys.stderr)
        Server(tb).serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
