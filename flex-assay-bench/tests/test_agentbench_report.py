"""The agent benchmark's results page (flexbench.agentbench_report): every number carries its tier label, the
headroom is stated, model rows say not run, and the page makes no hardware claim."""
from __future__ import annotations

import json
import re

import pytest

from flexbench import agentbench_report as A
from flexbench import drivebench as D


@pytest.fixture
def out(tmp_path):
    rows = [D.run_task(D.card_by_id(cid), D.load_controller("expert"), tmp_path / "x" / cid)
            for cid in ("drive-dev-09", "drive-dev-10")]
    hidden = dict(D.summarize(rows, "expert", "hidden"))
    D.save_results({"expert": {"hidden": hidden}}, None, tmp_path)
    (tmp_path / "offline").mkdir()
    (tmp_path / "offline" / "results.json").write_text(json.dumps({
        "label": "SIMULATED BANK", "bank": {"dims": ["volume_ul", "seconds"]}, "scoring": "gap",
        "agents": [{"agent": "oracle", "draws": 0, "summary": 0.9, "pass": False, "drawn": [],
                    "dims": {"volume_ul": {"gap": 0.5, "upper95": 0.9}, "seconds": {"gap": 2.0, "upper95": 3.0}}}]}))
    (tmp_path / "rounds").mkdir()
    (tmp_path / "rounds" / "rehearsal.json").write_text(json.dumps({
        "label": "SIMULATED", "analysis": {"pairs": 20, "difference": {"mean": 0.02, "lo": 0.01, "hi": 0.03},
                                           "verdict": "SIMULATED rehearsal"},
        "baseline_pinned_before_round": {"tasks": {"uniform-dye-100": {
            "expert_predicted_reward": 0.7, "headroom": 0.3, "policy_predicted_reward": 0.73}}}}))
    return tmp_path


def test_page_labels_every_number(out):
    res = A.write(out)
    page = (out / "results.html").read_text()
    assert page.isascii() and chr(0x2014) not in page
    assert "background:#fff" in page and "font-weight:300" in page
    tables = re.findall(r"<table>(.*?)</table>", page, re.S)
    for row in re.findall(r"<tr>(.*?)</tr>", tables[0], re.S)[1:]:
        cells = re.findall(r"<td>(.*?)</td>", row, re.S)
        if cells[0] in D.MODELS:
            assert cells[2] == "not run" and cells[3] == "not run"
        else:
            assert all("SIMULATED" in c for c in cells[2:]), cells
    track_o = page.split("<h2>Track O")[1].split("<h2>Track H")[0]
    for row in re.findall(r"<tr>(.*?)</tr>", track_o, re.S)[1:]:
        cells = re.findall(r"<td>(.*?)</td>", row, re.S)
        assert all("SIMULATED BANK" in c for c in cells[1:-1]), cells
    assert "Hardware rounds run so far: none" in page
    assert res["tracks"]["D"]["models"]["claude-fable-5-2"]["status"] == "not run"


def test_headroom_is_stated(out):
    A.write(out)
    page = (out / "results.html").read_text()
    assert "Headroom:" in page and "required at least 0.2" in page


def test_no_hardware_claim(out):
    res = A.write(out)
    text = json.dumps(res)
    assert "no hardware result" in res["hardware"]
    assert "HARDWARE" not in text.replace("SIMULATED", "")
    card = json.loads((out / "hall_card.json").read_text())
    assert card["label"] == "SIMULATED"
    assert all(o["status"] in ("defined", "simulation") for o in card["operations"])     # never "hardware" here


def test_empty_out_folder(tmp_path):
    res = A.write(tmp_path)
    assert res["tracks"]["D"]["agents"] == {} and (tmp_path / "results.html").exists()
    assert all(v["status"] == "not run" for v in res["tracks"]["D"]["models"].values())


def test_cli(out, capsys):
    assert A.main([str(out)]) == 0
    assert "SIMULATED" in capsys.readouterr().out
