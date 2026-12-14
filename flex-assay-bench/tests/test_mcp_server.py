"""The MCP server (flexbench.mcp_server): JSON-RPC 2.0, 1 message per line on stdio, the full tools/list and
tools/call round trip over a pipe. The robot is fakeflex.FakeFlex on 127.0.0.1."""
from __future__ import annotations

import io
import json
import os
import pathlib
import select
import socket
import subprocess
import sys

import pytest

from flexbench import go, mcp_server
from flexbench.agent_tools import TOOLS, Toolbox
from flexbench.fakeflex import FakeFlex, plan_analysis
from flexbench.mcp_server import PROTOCOL_VERSIONS, Server

ROOT = pathlib.Path(__file__).resolve().parent.parent
DYE = ROOT / "protocols" / "dye_96_p1000.py"
NAMES = [t[0] for t in TOOLS]


def env() -> dict:
    e = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    e["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    return e


def start(tmp_path, *args) -> subprocess.Popen:
    err = (tmp_path / "stderr.txt").open("w")
    return subprocess.Popen([sys.executable, "-m", "flexbench.mcp_server", *args, "--records", str(tmp_path / "rec"),
                             "--go-dir", str(tmp_path / "go")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=err, text=True, bufsize=1, env=env(), cwd=tmp_path)


def send(proc, msg) -> None:
    proc.stdin.write((msg if isinstance(msg, str) else json.dumps(msg)) + "\n")
    proc.stdin.flush()


def reply(proc, wait=60.0):
    ready, _, _ = select.select([proc.stdout], [], [], wait)
    assert ready, "no reply from the server"
    line = proc.stdout.readline()
    assert line.endswith("\n")
    return json.loads(line)


def rpc(proc, mid, method, params=None, wait=60.0):
    send(proc, {"jsonrpc": "2.0", "id": mid, "method": method, **({} if params is None else {"params": params})})
    r = reply(proc, wait)
    assert r["id"] == mid and r["jsonrpc"] == "2.0"
    return r


def tool(proc, mid, name, wait=60.0, **args) -> tuple[dict, bool]:
    res = rpc(proc, mid, "tools/call", {"name": name, "arguments": args}, wait)["result"]
    (content,) = res["content"]
    assert content["type"] == "text"
    return json.loads(content["text"]), res["isError"]


def stop(proc) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=30)


def finish(proc, tmp_path) -> str:
    proc.stdin.close()
    assert proc.wait(timeout=60) == 0
    assert proc.stdout.read() == ""                 # stdout carried only the replies
    proc.stdout.close()
    return (tmp_path / "stderr.txt").read_text()


def test_round_trip_over_a_pipe(tmp_path):
    proc = start(tmp_path, "--fake")
    try:
        init = rpc(proc, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                           "clientInfo": {"name": "test", "version": "0"}})["result"]
        assert init["protocolVersion"] == "2025-06-18" and init["capabilities"] == {"tools": {"listChanged": False}}
        assert init["serverInfo"]["name"] == "flexbench" and "go token" in init["instructions"]
        send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})          # never answered
        assert rpc(proc, "two", "ping")["result"] == {}
        tools = rpc(proc, 3, "tools/list")["result"]["tools"]
        assert [t["name"] for t in tools] == NAMES
        assert all(t["description"] and t["inputSchema"]["type"] == "object" for t in tools)
        start_spec = next(t for t in tools if t["name"] == "flex_start")["inputSchema"]
        assert start_spec["required"] == ["protocol", "mode", "offsets_from_run"]
        assert start_spec["additionalProperties"] is False
        st, err = tool(proc, 4, "flex_status")
        assert not err and st["ok"] and st["label"] == "FAKE ROBOT"
        assert st["result"]["robot"]["robot_serial"] == "FAKE-0001"
        d, err = tool(proc, 5, "protocol_describe", protocol="dye_96_p1000.py")
        assert not err and d["label"] == "SIMULATED" and d["result"]["deck"]["D2"]["role"] == "res12"
        up, err = tool(proc, 6, "flex_upload", protocol="dye_96_p1000.py", mode="real")
        assert err and (up["rc"], up["error"]["code"]) == (2, "not_checked")
        bad, err = tool(proc, 7, "flex_runs", last="all")
        assert err and bad["error"]["code"] == "bad_args"
        assert rpc(proc, 8, "tools/call", {"name": "flex_resume", "arguments": {}})["error"]["code"] == -32602
        assert rpc(proc, 9, "tools/call", {"name": "flex_status", "arguments": [1]})["error"]["code"] == -32602
        assert rpc(proc, 10, "resources/list")["error"]["code"] == -32601
        send(proc, "{not json")
        assert reply(proc) == {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        send(proc, "")                                                                  # blank lines are skipped
        send(proc, {"jsonrpc": "1.0", "id": 11, "method": "ping"})
        assert reply(proc)["error"]["code"] == -32600
        send(proc, [{"jsonrpc": "2.0", "id": 12, "method": "ping"},
                    {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
                    {"jsonrpc": "2.0", "id": 13, "method": "tools/list"}])
        batch = reply(proc)
        assert [r["id"] for r in batch] == [12, 13] and len(batch[1]["result"]["tools"]) == len(NAMES)
        log = finish(proc, tmp_path)
    finally:
        stop(proc)
    assert "target FAKE ROBOT at 127.0.0.1:" in log and "python -m flexbench.go issue" in log
    calls = [json.loads(x) for x in (tmp_path / "rec" / "calls.jsonl").read_text().splitlines()]
    assert [c["tool"] for c in calls] == ["flex_status", "protocol_describe", "flex_upload", "flex_runs"]
    assert {c["session"] for c in calls} == {json.loads((tmp_path / "rec" / "session.json").read_text())["session"]}


def test_a_host_needs_the_operators_flag(tmp_path, capsys):
    assert mcp_server.main(["--host", "192.0.2.10", "--records", str(tmp_path / "rec"),
                            "--go-dir", str(tmp_path / "go")]) == 2
    assert "REFUSED" in capsys.readouterr().err and not (tmp_path / "rec").exists()
    with pytest.raises(SystemExit):
        mcp_server.main(["--fake", "--host", "127.0.0.1"])
    with FakeFlex(serial="FAKE-0007").serve() as fake:              # the operator's flag, on a loopback fake
        proc = start(tmp_path, "--host", fake.host, "--allow-host")
        try:
            rpc(proc, 1, "initialize", {"protocolVersion": "2024-11-05"})
            st, err = tool(proc, 2, "flex_status")
            assert not err and st["label"] == "FAKE ROBOT" and st["result"]["robot"]["robot_serial"] == "FAKE-0007"
            log = finish(proc, tmp_path)
        finally:
            stop(proc)
    assert f"target ROBOT at {fake.host} (--allow-host)" in log
    assert fake.requests and {r["method"] for r in fake.requests} == {"GET"}


@pytest.fixture
def server(tmp_path):
    tb = Toolbox(tmp_path / "rec", go_dir=tmp_path / "go", analyzer=lambda path, rtp: plan_analysis(path, rtp))
    yield Server(tb, out=io.StringIO(), log=io.StringIO())
    tb.close()


def call(server, mid, name, **args) -> tuple[dict, bool]:
    r = server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name,
                                                                                       "arguments": args}})
    return json.loads(r["result"]["content"][0]["text"]), r["result"]["isError"]


def test_messages_in_process(server):
    h = server.handle
    assert h({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}}
             )["result"]["protocolVersion"] == "2024-11-05"
    assert h({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}
             )["result"]["protocolVersion"] == PROTOCOL_VERSIONS[0]
    assert h({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None and server.initialized
    assert h({"jsonrpc": "2.0", "id": 3, "result": {}}) is None             # an answer, not a request
    assert h([]) == {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: empty batch"}}
    assert h([{"jsonrpc": "2.0", "method": "notifications/initialized"}]) is None
    assert h("ping")["error"]["code"] == -32600
    assert h({"jsonrpc": "2.0", "id": 4, "method": 7})["error"]["code"] == -32600
    assert h({"jsonrpc": "2.0", "id": 5, "method": "ping", "params": [1]})["error"]["code"] == -32602
    assert h({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {}})["error"]["code"] == -32602
    assert h({"jsonrpc": "2.0", "id": 0, "method": "ping"}) == {"jsonrpc": "2.0", "id": 0, "result": {}}


def test_stdout_is_only_replies(server, monkeypatch):
    monkeypatch.setattr(server.tb, "_t_protocols_list", lambda: print("a stray line") or {"protocols": []})
    server.serve(io.StringIO('{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": '
                             '{"name": "protocols_list", "arguments": {}}}\n\n  \n'))
    (line,) = server.out.getvalue().splitlines()
    assert json.loads(line)["result"]["isError"] is False and "a stray line" in server.log.getvalue()


def test_the_gated_path_over_mcp(server, tmp_path):
    for name in ("protocol_analyze", "twin_rehearse", "flex_upload"):
        args = {"protocol": "dye_96_p1000.py", **({"mode": "practice"} if name == "flex_upload" else {})}
        r, err = call(server, name, name, **args)
        assert not err, r
    runs, _ = call(server, 1, "flex_runs")
    lpc = next(r["id"] for r in runs["result"]["runs"] if r["labware_offsets"])
    args = {"protocol": "dye_96_p1000.py", "mode": "practice", "offsets_from_run": lpc}
    r, err = call(server, 2, "flex_start", **args)
    assert err and r["error"]["code"] == "no_token"
    go.issue(DYE, server.tb.host, "practice", "Di Hu", 30, tmp_path / "go", "every keyed step pairs with the twin")
    r, err = call(server, 3, "flex_start", **args)
    assert not err and r["result"]["playing"] and r["label"] == "FAKE ROBOT"
    for i in range(30):
        st, _ = call(server, 10 + i, "flex_status")
        if st["result"]["current_run"]["status"] == "succeeded":
            break
    rec, err = call(server, 4, "run_record_get")
    assert not err and rec["result"]["counts"] and rec["result"]["join_with_twin"]["ok"]
    r, err = call(server, 5, "flex_stop")
    assert err and r["error"]["code"] == "stop_refused"                     # it has ended; the robot says so


@pytest.mark.slow
def test_real_engine_over_the_pipe(tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    proc = start(tmp_path, "--fake", "--fake-port", str(port))
    try:
        rpc(proc, 1, "initialize", {"protocolVersion": "2025-03-26"})
        a, err = tool(proc, 2, "protocol_analyze", wait=300, protocol="dye_96_p1000.py")
        assert not err and a["result"]["stand_in"] is None
        for mid, name in ((3, "twin_rehearse"), (4, "flex_upload")):
            r, err = tool(proc, mid, name, wait=300, protocol="dye_96_p1000.py",
                          **({"mode": "practice"} if name == "flex_upload" else {}))
            assert not err, r
        assert go.main(["issue", "--protocol", str(DYE), "--host", f"127.0.0.1:{port}", "--mode", "practice",
                        "--operator", "Di Hu", "--minutes", "30", "--go-dir", str(tmp_path / "go")]) == 0
        runs, _ = tool(proc, 5, "flex_runs")
        lpc = next(r["id"] for r in runs["result"]["runs"] if r["labware_offsets"])
        r, err = tool(proc, 6, "flex_start", protocol="dye_96_p1000.py", mode="practice", offsets_from_run=lpc)
        assert not err and r["result"]["playing"]
        for i in range(30):
            st, _ = tool(proc, 10 + i, "flex_status")
            if st["result"]["current_run"]["status"] == "succeeded":
                break
        rec, err = tool(proc, 7, "run_record_get")
        assert not err and rec["result"]["join_with_twin"]["ok"] and rec["result"]["join_with_twin"]["pairs"] == 183
        finish(proc, tmp_path)
    finally:
        stop(proc)
