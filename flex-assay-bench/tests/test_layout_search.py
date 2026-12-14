"""Deck layout search (flexbench.layout_search): deterministic for a seed, inside the constraints, never slower
than the current layout, its time model adds up, and (slow) the maker's engine runs the best layouts with every
pipette position where the model puts it.
"""
from __future__ import annotations

import ast
import json
import pathlib

import numpy as np
import pytest

from flexbench import geometry as G
from flexbench import layout_search as LS

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEW = 6      # restarts in the fast tests (the default is LS.RESTARTS)


@pytest.fixture(scope="module")
def result():
    return LS.search(seed=7, restarts=FEW)


def _layouts(res):
    for name, r in res["per_protocol"].items():
        yield name, r["current"]["layout"]
        yield name, r["best"]["layout"]
        for f in r["few_changes"]:
            yield name, f["layout"]
    yield "shared", res["shared"]["best"]["layout"]
    for f in res["shared"]["few_changes"]:
        yield "shared", f["layout"]


def test_deterministic_for_a_seed(result):
    again = LS.search(seed=7, restarts=FEW)
    assert json.dumps(again, sort_keys=True) == json.dumps(result, sort_keys=True)


def test_respects_the_constraints(result):
    deck = G.ledger()
    staging = {s["slot"] for s in deck["slots"] if not s["pipette"]}
    assert staging == {"A4", "B4", "C4", "D4"}
    assert result["trash"] == "A3" and "A3" not in result["slots"] and not staging & set(result["slots"])
    assert len(result["slots"]) == 11
    for name, lay in _layouts(result):
        assert set(lay.values()) <= set(result["slots"]), (name, lay)
        assert len(set(lay.values())) == len(lay), (name, lay)      # one item per slot
    # the trash stays where every protocol puts it
    for name in result["protocols"]:
        assert LS.read_protocol(name)["trash"] == "A3"
    # user constraints on top
    r = LS.search(["ip1_96_p1000"], {"fixed": {"res12": "D2"}, "exclude": ["B1"]}, seed=1, restarts=FEW)
    best = r["per_protocol"]["ip1_96_p1000"]["best"]["layout"]
    assert best["res12"] == "D2" and "B1" not in best.values()
    with pytest.raises(ValueError):     # the trash slot is not open
        LS.search(["ip1_96_p1000"], {"fixed": {"res12": "A3"}}, restarts=0)
    with pytest.raises(ValueError):     # 10 deck items, 9 open slots
        LS.search(["ip1_96_p1000"], {"exclude": ["B1", "C3"]}, restarts=0)


def test_reach_uses_the_verified_travel_limits():
    v = G.values()
    corner = LS._corner_map()
    hx = v["home.left.x"]
    assert LS._reach_ok([(14.38, 74.24)], "C3", corner)
    assert not LS._reach_ok([(hx - corner["C3"][0] + 0.5, 10.0)], "C3", corner)


def test_never_slower_than_the_current_layout(result):
    for name, r in result["per_protocol"].items():
        cur = r["current"]["seconds"]["total"]
        assert r["best"]["seconds"]["total"] <= cur, name
        assert r["saved_seconds"] >= 0
        for f in r["few_changes"]:
            assert f["seconds"] <= cur + 1e-6
        assert r["best"]["seconds"]["total"] <= min(f["seconds"] for f in r["few_changes"]) + 1e-6
    sh = result["shared"]
    assert sh["best"]["seconds"]["total"] <= sh["current"]["seconds"]["total"]
    assert sh["best"]["seconds"]["total"] <= sh["own_layouts"]["seconds"]["total"]
    # the same guarantee for a protocol on its own with no restarts at all
    r = LS.search(["barr_96_p1000_day2"], seed=0, restarts=0)["per_protocol"]["barr_96_p1000_day2"]
    assert r["best"]["seconds"]["total"] <= r["current"]["seconds"]["total"]


def test_search_objective_is_the_timeline():
    """The quadratic-assignment cost the search minimises equals the step-by-step move-time total."""
    p = LS.read_protocol("ip1_96_p1000")
    slots = LS.candidate_slots([p])
    prob = LS._Problem([p], slots, None, p["layout"])
    rng = np.random.default_rng(0)
    for _ in range(3):
        A = rng.permutation(len(slots))[:len(prob.roles)]
        lay = prob.layout(A)
        tie = sum(1e-6 for r in prob.roles if lay[r] != p["layout"][r])
        assert float(prob.cost(A)[0]) - tie == pytest.approx(LS.robot_time(p, lay)["total"], abs=1e-3)


def test_model_positions_come_from_the_definitions():
    p = LS.read_protocol("ip1_96_p1000")
    _recs, stops = LS.walk(p)
    kinds = [s[0] for s in stops]
    assert kinds[0] == "pickUpTip" and kinds[-1] == "moveToAddressableAreaForDropTip"
    assert kinds.count("pickUpTip") == kinds.count("moveToAddressableAreaForDropTip")
    first = stops[0]
    assert first[1] == "t50#1" and first[2] == "A1" and first[3] == (14.38, 74.38, 99.0)
    drops = [s[3] for s in stops if s[0] == "moveToAddressableAreaForDropTip"]
    assert drops[0] == (412.25, 364, 40) and drops[1] == (359.25, 364, 40)      # right first, then left
    res = [s for s in stops if s[1] == "res12"]
    assert res and all(s[3][1] == 42.78 for s in res)                          # the reservoir: centre of the well


def test_robot_time_parts():
    t = LS.robot_time("ip1_96_p1000")
    assert set(t) == {"xy", "z", "plunger", "tips", "total"}
    assert t["total"] == pytest.approx(sum(t[k] for k in ("xy", "z", "plunger", "tips")), abs=0.01)
    assert 600 < t["total"] < 3600 and t["xy"] > 0


def test_a_mix_with_different_trash_slots_is_refused(tmp_path):
    src = (ROOT / "protocols" / "barr_96_p1000_day2.py").read_text()
    other = tmp_path / "barr_other_trash.py"
    other.write_text(src.replace('TRASH = "A3"', 'TRASH = "D3"'))
    with pytest.raises(ValueError):
        LS.search(["ip1_96_p1000", str(other)], restarts=0)


def test_swapped_copy_changes_only_the_slots(tmp_path):
    p = LS.read_protocol("camp_gs_96_p1000")
    lay = {"res12": "C3", "t1000#1": "D3"}
    out = LS.write_swapped(p, lay, tmp_path / "x.py")
    q = LS.read_protocol(out)
    assert q["layout"] == dict(p["layout"], **lay)
    assert q["ops"] == p["ops"] and q["flow"] == p["flow"] and q["pipette"] == p["pipette"]

    def rest(path):
        return [ast.dump(n) for n in ast.parse(pathlib.Path(path).read_text()).body
                if not (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("LABWARE", "TIPRACKS"))]
    assert rest(p["path"]) == rest(out)


def test_export_layout(tmp_path):
    res = LS.export_layout(tmp_path / "layout.json", seed=0, restarts=FEW, check=False)
    doc = json.loads((tmp_path / "layout.json").read_text())
    assert doc == res and doc["schema"] == LS.SCHEMA and doc["label"].startswith("SIMULATED")
    assert doc["engine_check"] == [] and doc["model"]["move"]
    assert (tmp_path / "layout.json").read_text().isascii()


def test_twin_data_layout_is_labelled_and_engine_checked():
    doc = json.loads((ROOT / "twin" / "data" / "layout.json").read_text())
    assert doc["schema"] == LS.SCHEMA and doc["label"].startswith("SIMULATED")
    assert doc["protocols"] == list(LS.DEFAULT_MIX)
    assert doc["engine_check"] and all(c["ok"] and c["errors"] == 0 for c in doc["engine_check"])
    for name, r in doc["per_protocol"].items():
        assert r["best"]["seconds"]["total"] <= r["current"]["seconds"]["total"]


@pytest.mark.slow
def test_best_layouts_run_in_the_makers_engine(result):
    """opentrons analyze on slot-swapped copies: no errors, same commands, every position as the model says."""
    for name, r in result["per_protocol"].items():
        c = LS.check_with_engine(name, r["best"]["layout"])
        assert c["ok"], c
        assert c["compared"] == c["model_stops"] > 100 and c["max_diff_mm"] == 0.0
    shared = result["shared"]["best"]["layout"]
    for name in result["protocols"]:
        p = LS.read_protocol(name)
        c = LS.check_with_engine(p, {r: shared[r] for r in p["roles"]})
        assert c["ok"], c
