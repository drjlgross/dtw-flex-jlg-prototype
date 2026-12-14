"""Twin export additions (flexbench.twin): the old fields stay as they were, mix events gain their height and
dispense events their push-out, the 2 cAMP 384-well twins export, and the material flow (reagents and tips in;
plates, tips, waste out) balances.
"""
from __future__ import annotations

import json
import pathlib
import shutil

import pytest

from flexbench import twin
from flexbench.design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "twin" / "data"
TWIN_KEYS = {"schema", "id", "title", "subtitle", "assay", "fmt", "protocol_file", "pipette", "main_plate",
             "deck", "liquids", "seconds", "events", "steps", "initial", "variants", "status"}
OLD_EVENT_KEYS = {"pick": {"t0", "t1", "type", "tips", "slot", "col", "group", "step"},
                  "aspi": {"t0", "t1", "type", "lw", "slot", "col", "off", "vol", "group", "z"},
                  "disp": {"t0", "t1", "type", "lw", "slot", "col", "off", "vol", "group", "z"},
                  "mix": {"t0", "t1", "type", "lw", "slot", "col", "off", "vol", "reps", "group"},
                  "drop": {"t0", "t1", "type", "slot", "group"},
                  "pause": {"t0", "t1", "type", "text", "offdeck_min", "step"}}


def _plan(tid):
    for t, assay, fmt, pip, extra, days, part, pfile in twin.TWINS:
        if t == tid:
            return build(Config(assay=assay, fmt=fmt, pipette=pip, **extra)), days, part, pfile
    raise KeyError(tid)


ADDED = {"mix": {"z"}, "disp": {"push_out"}}      # event fields added since the first export


def _strip(tw):
    """The export without the fields added since: z on mix events, push_out on dispense events."""
    out = dict(tw)
    out["events"] = [{k: v for k, v in e.items() if k not in ADDED.get(e["type"], ())} for e in tw["events"]]
    return out


@pytest.fixture(scope="module")
def fresh():
    out = {}
    for tid, *_ in twin.TWINS:
        plan, days, part, pfile = _plan(tid)
        out[tid] = twin.export(plan, tid, f"protocols/{pfile}", days=days, part=part)
    return out


def test_export_keeps_its_old_fields(fresh):
    """Every committed twin export is reproduced field for field; the only additions are the ADDED fields."""
    committed = sorted(p.stem for p in DATA.glob("*.json") if p.stem not in ("index", "flow", "geometry", "layout"))
    assert len(committed) >= 8
    for tid in committed:
        old = json.loads((DATA / f"{tid}.json").read_text())
        assert set(fresh[tid]) == TWIN_KEYS
        assert _strip(fresh[tid]) == _strip(old), tid
        for e in fresh[tid]["events"]:
            assert OLD_EVENT_KEYS[e["type"]] <= set(e), (tid, e)


def test_mix_events_carry_the_mix_height(fresh):
    plan, *_ = _plan("ip1_96")
    want = {}
    for op in plan["ops"]:
        if op["op"] == "group":
            want[op["id"]] = [tr["asp_z"] for tr in op["transfers"] for k in ("mix_before", "mix_after") if tr.get(k)]
    got = {}
    for e in fresh["ip1_96"]["events"]:
        if e["type"] == "mix":
            got.setdefault(e["group"], []).append(e["z"])
    assert got and got == {g: z for g, z in want.items() if z}
    for tid, tw in fresh.items():
        assert all("z" in e for e in tw["events"] if e["type"] == "mix"), tid


def test_dispense_events_carry_the_push_out(fresh):
    """Every replayed dispense carries the push-out its protocol sends, 0 included (no push-out into the liquid)."""
    for tid in fresh:
        plan, *_ = _plan(tid)
        want = {op["id"]: [tr["push_out"] for tr in op["transfers"]] for op in plan["ops"] if op["op"] == "group"}
        got: dict = {}
        for e in fresh[tid]["events"]:
            if e["type"] == "disp":
                got.setdefault(e["group"], []).append(e["push_out"])
        assert got == {g: p for g, p in want.items() if g in got}, tid


def test_the_384_well_camp_twins_export(fresh):
    for tid in ("camp_gs_384", "camp_gi_384"):
        tw = fresh[tid]
        assert set(tw) == TWIN_KEYS and tw["fmt"] == "384" and tw["pipette"] == "flex_8channel_50"
        assert (ROOT / tw["protocol_file"]).exists()
        assert tw["events"] and "Simulated" in tw["status"]


def test_material_flow_balances(fresh):
    for tid, tw in fresh.items():
        plan, _days, _part, pfile = _plan(tid)
        fl = twin.material_flow(tw, twin.protocol_loads(ROOT / "protocols" / pfile))
        n_wells = len(tw["initial"]) + sum(len(u) for _i, u in tw["variants"]["clean"]["wells"])
        assert fl["balance"]["in_uL"] == pytest.approx(fl["balance"]["out_uL"], abs=0.05 * n_wells + 0.1), tid
        tips_in = sum(t["count"] for t in fl["in"]["tips"])
        assert tips_in == fl["out"]["tips_to_trash"] == 8 * sum(e["type"] == "pick" for e in tw["events"]), tid
        assert sum(r["uL"] for r in fl["in"]["reagents"]) == pytest.approx(fl["balance"]["in_uL"], abs=0.5)
        out_total = (sum(p["uL"] for p in fl["out"]["plates"]) + sum(r["uL"] for r in fl["out"]["waste"])
                     + sum(r["uL"] for r in fl["out"]["leftover"]))
        assert out_total == pytest.approx(fl["balance"]["out_uL"], abs=0.5), tid
        assert all(r["name"] for r in fl["in"]["reagents"]), tid      # every load has its protocol name
    dye = twin.material_flow(fresh["dye_plate"], twin.protocol_loads(ROOT / "protocols" / "dye_96_p1000.py"))
    assert [w["where"] for w in dye["out"]["waste"]] == ["A12"] and dye["out"]["waste"][0]["uL"] > 0


def test_export_flow(tmp_path):
    for p in DATA.glob("*.json"):
        shutil.copy(p, tmp_path / p.name)
    doc = twin.export_flow(tmp_path)
    assert json.loads((tmp_path / "flow.json").read_text()) == doc
    assert doc["schema"] == "flexbench.flow/1" and doc["label"].startswith("SIMULATED")
    ids = {p.stem for p in DATA.glob("*.json")} - {"index", "flow", "geometry", "layout"}
    assert set(doc["flows"]) == ids
    assert (tmp_path / "flow.json").read_text().isascii()


def test_twin_data_flow_is_current(tmp_path):
    for p in DATA.glob("*.json"):
        shutil.copy(p, tmp_path / p.name)
    assert json.loads((DATA / "flow.json").read_text()) == twin.export_flow(tmp_path)


def test_assay_mixes_end_without_a_push_out(fresh):
    """The assay files mix with push_out 0 on every cycle; the dye files use the pipette's own mix."""
    for tid in fresh:
        mixes = [e for e in fresh[tid]["events"] if e["type"] == "mix"]
        if tid.startswith("dye"):
            assert all("push_out" not in e for e in mixes), tid
        else:
            assert mixes and all(e["push_out"] == 0.0 for e in mixes), tid
