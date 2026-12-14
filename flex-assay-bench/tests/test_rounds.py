"""Track H of the agent benchmark (flexbench.rounds): the round sheet is fixed before the round (frozen arms by
sha256, the pinned expert baseline with headroom, a balanced plate order, an operator sign-off and a reader file per
plate), the paired statistics and the level 4 rule, and the SIMULATED dress rehearsal that never counts."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import pathlib
import re

import numpy as np
import pytest

from flexbench import envelope as V
from flexbench import lhmodel as M
from flexbench import lhpolicy as P
from flexbench import rounds as R

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    out = tmp_path_factory.mktemp("rounds")
    return out, R.sheet(out)


def test_sheet_freezes_both_arms(sheet):
    out, doc = sheet
    pol = doc["compare"]["policy"]
    assert pol["sha256"] == hashlib.sha256(P.TRAINED_PATH.read_bytes()).hexdigest()
    for key, entry in doc["protocols"].items():
        path = pathlib.Path(entry["file"]) if pathlib.Path(entry["file"]).is_absolute() else ROOT / entry["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], key
        task = M.Task.from_dict(doc["tasks"][key.split("/")[0]]["task"])
        lc = M.LiquidClass.from_dict(entry["liquid_class"])
        assert V.guard(lc, task)[1] == []                      # inside the action envelope
    for key, plan in doc["tasks"].items():
        a, b = (doc["protocols"][f"{key}/{arm}"]["liquid_class"] for arm in ("expert", "policy"))
        assert a != b
        assert a == M.EXPERT(M.Task.from_dict(plan["task"])).to_dict()


def test_owner_plate_is_the_dye_dilution(sheet):
    _, doc = sheet
    t = M.Task.from_dict(doc["tasks"]["owner-dye-plate"]["task"])
    assert (t.kind, t.liquid, t.volume_ul, t.fold, t.points) == ("dilution", "dye", 100.0, 2.0, 11)
    u = M.Task.from_dict(doc["tasks"]["uniform-dye-100"]["task"])
    assert (u.kind, u.volume_ul, u.plate) == ("uniform", 100.0, "plate96")


def test_baseline_is_pinned_with_headroom(sheet):
    _, doc = sheet
    pin = doc["baseline_pinned_before_round"]
    assert pin["label"] == "SIMULATED"
    for key, v in pin["tasks"].items():
        assert v["headroom"] == pytest.approx(1 - v["expert_predicted_reward"], abs=1e-4)
        assert v["headroom_ok"] and v["headroom"] >= R.HEADROOM
    assert doc["use"] == list(doc["tasks"])


def test_plate_order_is_balanced_and_complete(sheet):
    out, doc = sheet
    plates = doc["plates"]
    assert len(plates) == 2 * R.PAIRS_PER_SESSION * len(R.SESSIONS)
    pairs: dict = {}
    for p in plates:
        pairs.setdefault((p["session"], p["pair"]), []).append(p)
        assert p["operator_present"] is None and p["reward"] is None and p["reader_file"].endswith(".csv")
    assert len(pairs) == R.PAIRS_PER_SESSION * len(R.SESSIONS)
    for (s, pid), two in pairs.items():
        assert [x["slot_in_pair"] for x in two] == [1, 2]
        assert {x["arm"] for x in two} == {"policy", "expert"} and two[0]["task"] == two[1]["task"]
    for key in doc["use"]:
        firsts = [two[0]["arm"] for two in pairs.values() if two[0]["task"] == key]
        assert abs(firsts.count("policy") - firsts.count("expert")) <= 2
    assert len({p["reader_file"] for p in plates}) == len(plates)
    rows = list(csv.DictReader((out / "round_sheet.csv").open()))
    assert len(rows) == len(plates) and rows[0]["protocol_sha256"] == plates[0]["protocol_sha256"]


def test_sheet_carries_no_dates(sheet):
    out, _ = sheet
    text = (out / "round_sheet.json").read_text() + (out / "round_sheet.csv").read_text()
    assert not re.search(r"20\d\d-\d\d-\d\d", text)
    assert text.isascii()


def test_order_is_seeded():
    assert R.order(10, 5) == R.order(10, 5)
    o = R.order(10, 5)
    assert all(o[i] != o[i + 1] for i in range(0, 10, 2))


def filled(doc, diffs, sessions=("session 1", "session 2"), present=True):
    d = copy.deepcopy(doc)
    for p in d["plates"]:
        if p["session"] not in sessions:
            continue
        i = (int(p["pair"].split("-p")[1]) - 1) + (10 if p["session"] == "session 2" else 0)
        base = 0.6 + 0.01 * (i % 5)
        p["reward"] = base + (diffs[i % len(diffs)] if p["arm"] == "policy" else 0.0)
        p["operator_present"] = "yes" if present else None
    return d


def test_level_4_needs_20_pairs_2_sessions_a_week_apart_and_an_interval_above_0(sheet):
    _, doc = sheet
    rng = np.random.default_rng(0)
    up = list(0.05 + 0.01 * rng.normal(size=20))
    res = R.analyze(filled(doc, up), days_apart=7)
    assert res["level_4"] and res["pairs"] == 20 and res["difference"]["lo"] > 0
    assert res["label"].startswith("HARDWARE")
    assert not R.analyze(filled(doc, up), days_apart=3)["level_4"]
    one = R.analyze(filled(doc, up, sessions=("session 1",)), days_apart=7)
    assert not one["level_4"] and one["verdict"].startswith("not enough data")
    absent = R.analyze(filled(doc, up, present=False), days_apart=7)
    assert absent["pairs"] == 0 and not absent["level_4"]
    flat = list(0.01 * rng.normal(size=20))
    no = R.analyze(filled(doc, flat), days_apart=7)
    assert not no["level_4"] and no["verdict"].startswith("no level 4")


def test_rehearsal_is_simulated_and_never_counts(tmp_path):
    res = R.rehearse(tmp_path)
    an = res["analysis"]
    assert res["label"] == "SIMULATED" and an["label"] == "SIMULATED" and not an["level_4"]
    assert "never a hardware result" in an["verdict"] and "not a hardware result" in res["note"].lower()
    assert an["pairs"] == 20 and an["sessions"] == 2
    assert all(0.0 <= p["reward"] <= 1.0 for p in res["plates"])
    assert json.loads((tmp_path / "rehearsal.json").read_text())["schema"] == "flexbench.round_rehearsal/1"


def write_reader(path, signal, gain=1.0, blank=0.05):
    lines = ["Well,value"]
    for r in range(M.ROWS):
        for c in range(M.COLS):
            if np.isfinite(signal[r, c]):
                lines.append(f"{'ABCDEFGH'[r]}{c + 1},{blank + gain * (signal[r, c] - M.BLANK):.6f}")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("key", ["uniform-dye-100", "owner-dye-plate"])
def test_reward_from_a_reader_file(tmp_path, key):
    task = R.tasks()[key]
    plate = M.run_plate(task, M.EXPERT(task), M.Theta.prior(), seed=3)
    want = M.score(task, plate)["reward"]
    f = write_reader(tmp_path / "plate.csv", plate.signal, gain=1.2, blank=0.07)
    blank = ["--blank", "0.07"] if task.kind == "uniform" else []
    got = R.reward_from_reader(task, f, plate.seconds, plate.tips_used, gain=1.2,
                               blank=0.07 if task.kind == "uniform" else None)
    assert got["reward"] == pytest.approx(want, abs=2e-3) and got["label"].startswith("MEASURED")
    assert R.main(["score", str(f), "--task", key, "--seconds", str(plate.seconds), "--tips",
                   str(plate.tips_used), "--gain", "1.2"] + blank) == 0
