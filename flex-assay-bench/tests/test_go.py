"""Operator go tokens (flexbench.go): issued by the operator's CLI only, bound to 1 file, 1 robot and 1 mode, expiring,
used once. The robot is fakeflex.FakeFlex on 127.0.0.1."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import stat

import pytest

from flexbench import agent_tools, go
from flexbench.fakeflex import FakeFlex

ROOT = pathlib.Path(__file__).resolve().parent.parent
DYE = ROOT / "protocols" / "dye_96_p1000.py"
SHA = hashlib.sha256(DYE.read_bytes()).hexdigest()
T0 = 1768467600.0          # 2026-01-15 09:00 UTC


def issue(fake, go_dir, mode="practice", minutes=30.0, now=T0, criterion="every keyed step pairs with the twin"):
    return go.issue(DYE, fake.host, mode, "Di Hu", minutes, go_dir, criterion, now=now)


def test_issue_list_revoke(tmp_path, capsys):
    d = tmp_path / "go"
    fake = FakeFlex(serial="FAKE-0042")
    with fake.serve():
        rc = go.main(["issue", "--protocol", str(DYE), "--host", fake.host, "--mode", "practice", "--operator",
                      "Di Hu", "--minutes", "30", "--go-dir", str(d), "--pass-criterion", "every keyed step pairs"])
    assert rc == 0
    assert [(r["method"], r["path"]) for r in fake.requests] == [("GET", "/health")]     # only the serial is read
    (tok,) = go.tokens(d)
    out = capsys.readouterr().out
    assert tok["id"] in out and "PRACTICE run of dye_96_p1000.py" in out
    assert (tok["robot_serial"], tok["protocol_sha256"], tok["mode"], tok["operator"]) == \
        ("FAKE-0042", SHA, "practice", "Di Hu")
    assert tok["expires_ts"] - tok["issued_ts"] == 1800.0
    assert tok["pass_criterion"]["text"] == "every keyed step pairs"
    assert tok["pass_criterion"]["fixed_at"] == tok["issued_at"]
    assert stat.S_IMODE(os.stat(d / f"{tok['id']}.json").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
    assert go.main(["list", "--go-dir", str(d)]) == 0
    assert tok["id"] in capsys.readouterr().out
    assert go.main(["list", "--go-dir", str(d), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["active"][0]["id"] == tok["id"]
    assert go.main(["revoke", tok["id"], "--go-dir", str(d)]) == 0
    assert go.tokens(d) == [] and go.tokens(d, "revoked")[0]["revoked_at"]
    assert go.main(["revoke", tok["id"], "--go-dir", str(d)]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_issue_refusals(tmp_path, capsys):
    d = tmp_path / "go"
    fake = FakeFlex(serial="")
    with fake.serve():
        base = ["issue", "--protocol", str(DYE), "--host", fake.host, "--mode", "real", "--operator", "Di Hu",
                "--go-dir", str(d)]
        assert go.main(base) == 2                                   # no serial, no token
        assert "no serial" in capsys.readouterr().out
        fake.serial = "FAKE-0001"
        for bad in (["--minutes", "0"], ["--minutes", "481"]):
            assert go.main(base + bad) == 2
        assert go.main([*base[:2], str(tmp_path / "none.py"), *base[3:]]) == 2
        with pytest.raises(SystemExit):
            go.main([*base[:6], "rehearsal", *base[7:]])            # practice or real only
        with pytest.raises(go.GoError):
            go.issue(DYE, fake.host, "real", "  ", 30, d)
    assert go.tokens(d) == []
    assert go.main(base) == 2                                       # the fake is gone: no answer, no token
    assert "could not read the robot's serial" in capsys.readouterr().out


def test_select_spend_restore(tmp_path):
    d = tmp_path / "go"
    with FakeFlex().serve() as fake:
        tok = issue(fake, d)
    now = T0 + 60
    assert go.select(d, "0" * 64, "FAKE-0001", "practice", now)[1][0] == "token_wrong_protocol"
    assert go.select(d, SHA, "FAKE-0002", "practice", now)[1][0] == "token_wrong_robot"
    assert go.select(d, SHA, "FAKE-0001", "real", now)[1][0] == "token_wrong_mode"
    assert go.select(d, SHA, "FAKE-0001", "practice", T0 + 1801)[1][0] == "token_expired"
    got, why = go.select(d, SHA, "FAKE-0001", "practice", now)
    assert why is None and got["id"] == tok["id"]
    assert go.select(d, SHA, "FAKE-0001", "practice", now, tok["id"])[0]["id"] == tok["id"]
    assert go.consume(d, got, {"at": "test"}) is True
    assert go.consume(d, got, {"at": "test"}) is False              # once only
    assert go.select(d, SHA, "FAKE-0001", "practice", now)[1][0] == "token_used"
    assert go.select(d, SHA, "FAKE-0001", "practice", now, tok["id"])[1][0] == "token_used"
    go.restore(d, got)                                              # nothing was sent: it is valid again
    assert go.select(d, SHA, "FAKE-0001", "practice", now)[0]["id"] == tok["id"]
    assert "used" not in go.tokens(d)[0]
    go.consume(d, got, {"at": "test"})
    go.mark_used(d, tok["id"], {"run_id": "fake-run-001"})
    assert go.tokens(d, "used")[0]["used"] == {"at": "test", "run_id": "fake-run-001"}
    assert go.select(d, SHA, "FAKE-0001", "practice", now, "../escape")[1][0] == "no_token"
    assert go.select(tmp_path / "empty", SHA, "FAKE-0001", "practice", now)[1][0] == "no_token"


def test_revoked_token(tmp_path):
    d = tmp_path / "go"
    with FakeFlex().serve() as fake:
        tok = issue(fake, d)
    go.revoke(d, tok["id"], now=T0)
    assert go.select(d, SHA, "FAKE-0001", "practice", T0, tok["id"])[1][0] == "token_revoked"
    assert go.select(d, SHA, "FAKE-0001", "practice", T0)[1][0] == "no_token"


def test_no_tool_issues_a_token():
    names = [t[0] for t in agent_tools.TOOLS]
    assert not [n for n in names if "go" in n.split("_") or "token" in n or "issue" in n]
    src = pathlib.Path(agent_tools.__file__).read_text()
    assert "go.issue(" not in src and "go.revoke(" not in src


def test_as_a_flexbench_subcommand(tmp_path, capsys):
    """add_parser plugs 'go' into a subcommand parser the way flexbench's own CLI dispatches (a.fn(a))."""
    import argparse
    ap = argparse.ArgumentParser(prog="flexbench")
    go.add_parser(ap.add_subparsers(dest="cmd", required=True))
    a = ap.parse_args(["go", "list", "--go-dir", str(tmp_path / "go"), "--json"])
    assert a.fn(a) == 0 and json.loads(capsys.readouterr().out)["active"] == []


def test_revoke_during_a_start_attempt_sticks(tmp_path):
    """The operator revokes while a start attempt holds the token: if the attempt sends nothing, the token stays
    revoked instead of coming back."""
    fake = FakeFlex(serial="FAKE-0042")
    with fake.serve():
        t = issue(fake, tmp_path / "go")
    assert go.consume(tmp_path / "go", t, {"at": "now"})
    if True:
        r = go.revoke(tmp_path / "go", t["id"])
        assert "start attempt" in r["note"]
        go.restore(tmp_path / "go", t)
        assert go.load(tmp_path / "go", t["id"])[1] == "revoked" and not go.tokens(tmp_path / "go", "active")
