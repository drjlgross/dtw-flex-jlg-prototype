"""Geometry ledger (flexbench.geometry): every verified value equals the maker's own file, read here
independently (JSON files re-read, Python constants imported from the maker's modules); every estimate says
why; the twin page carries the ledger's values.
"""
from __future__ import annotations

import importlib
import json
import pathlib
import re

import pytest

from flexbench import geometry as G

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAGE = ROOT / "twin" / "index.html"


def _walk(obj, path):
    for key in path:
        if isinstance(key, dict):
            (k, v), = key.items()
            obj = next(x for x in obj if x.get(k) == v)
        elif isinstance(obj, (list, tuple)):
            obj = obj[key]
        elif isinstance(obj, dict):
            if key in obj:
                obj = obj[key]
            else:   # enum-keyed dicts (OT3AxisKind.X) and APIVersion keys
                obj = next(v for k, v in obj.items() if getattr(k, "name", None) == key or str(k) == str(key))
        else:
            obj = getattr(obj, key)
    return obj


def _maker_value(ref):
    rel, path = ref
    f = G.SITE / rel
    if isinstance(path, dict):
        text = re.sub(r"\s+", " ", f.read_text())
        assert re.sub(r"\s+", " ", path["text"]) in text, (rel, path)
        return path.get("value", float(re.search(r"-?\d+(?:\.\d+)?", path["text"]).group()))
    if rel.endswith(".json"):
        return _walk(json.loads(f.read_text()), path)
    name = rel[:-3].replace("/", ".")
    mod = importlib.import_module(name[:-len(".__init__")] if name.endswith(".__init__") else name)
    return _walk(mod, path)


def _eval(expr, vals):
    return eval(expr, {"__builtins__": {}}, dict(zip("abcdefgh", vals)))     # formulas are + - * / only


@pytest.fixture(scope="module")
def ledger():
    return G.build()


def test_every_row_is_verified_or_estimated_with_a_source(ledger):
    rows = ledger["rows"]
    assert len(rows) == len({r["id"] for r in rows}) >= 250
    for r in rows:
        assert r["status"] in ("verified", "estimated"), r["id"]
        assert r["source"] and r["version"], r["id"]
        if r["status"] == "estimated":
            assert len(r["why"]) > 20, r["id"]
        else:
            assert r.get("refs") or r.get("url") or r.get("expr") in ("labware_version", "ordering"), r["id"]
    c = ledger["counts"]
    assert c["verified"] + c["estimated"] == c["rows"] == len(rows)
    assert c["estimated"] >= 10 and c["verified"] > 10 * c["estimated"]
    assert "SIMULATED" not in ledger["label"] and "No dimension here was measured" in ledger["label"]


def test_file_rows_equal_the_maker_files(ledger):
    """Every verified row with file references: the maker's file (or module) gives the same value."""
    n = 0
    for r in ledger["rows"]:
        if not r.get("refs"):
            continue
        vals = [_maker_value(ref) for ref in r["refs"]]
        want = vals[0] if r["expr"] == "a" else _eval(r["expr"], vals)
        if isinstance(want, (int, float)) and not isinstance(want, bool):
            assert r["value"] == pytest.approx(want, abs=1e-6), (r["id"], vals)
        else:
            assert r["value"] == want, r["id"]
        n += 1
    assert n >= 280


def test_versions_are_what_the_maker_loads_at_the_protocols_api_level(ledger):
    from opentrons.protocol_api.core.engine import _default_labware_versions as dlv
    from opentrons.protocol_api.core.engine import overlap_versions as ov
    from opentrons.protocols.api_support.types import APIVersion
    from opentrons_shared_data.pipette import pipette_load_name_conversions as pnc
    from opentrons_shared_data.pipette.types import PIPETTE_API_NAMES_MAP
    assert ledger["api_levels"] == ["2.20"]
    api = APIVersion(2, 20)
    for ln, info in ledger["labware"].items():
        assert info["version"] == dlv.get_standard_labware_default_version(api, ln), ln
        assert (G.SITE / info["file"]).exists()
    assert ledger["labware"]["nest_12_reservoir_15ml"]["version"] == 1      # not v3: apiLevel 2.20 loads v1
    assert ledger["overlap_version"] == {"2.20": ov.overlap_for_api_version(api)} == {"2.20": "v3"}
    for name, p in ledger["pipettes"].items():
        mv = pnc.convert_pipette_name(PIPETTE_API_NAMES_MAP[name].value)
        assert p["model"].endswith(f"v{mv.pipette_version.major}.{mv.pipette_version.minor}")
    for r in ledger["rows"]:
        if r.get("expr") == "ordering":
            ln = r["id"].split(".")[1]
            d = G.labware_def(ln, ledger["labware"][ln]["version"])
            assert r["value"] == f"{len(d['ordering'][0])} x {len(d['ordering'])}"


def test_numbers_the_engine_reports(ledger):
    """Values the maker's engine prints in its analysis of these protocols (opentrons analyze)."""
    v = G.values()
    assert v["lw.opentrons_flex_96_filtertiprack_50ul.effective.p1000"] == pytest.approx(48.62)
    assert v["lw.opentrons_flex_96_filtertiprack_200ul.effective.p1000"] == pytest.approx(48.98)
    assert v["lw.opentrons_flex_96_filtertiprack_1000ul.effective.p1000"] == pytest.approx(85.93)
    assert v["lw.opentrons_flex_96_filtertiprack_50ul.effective.p50"] == pytest.approx(48.62)
    assert (v["trash.spot_right_x"], v["trash.spot_left_x"], v["trash.center_y"], v["trash.area_z"]) == (412.25, 359.25, 364, 40)
    assert (v["home.left.x"], v["home.left.y"], v["home.left.z"]) == pytest.approx((455.7, 417.3, 250.0))
    assert (v["slot.pitch_x"], v["slot.pitch_y"], v["slot.box_x"], v["slot.box_y"]) == (164, 107, 128, 86)
    assert v["lw.nest_12_reservoir_15ml.center_multi"] == "centerMultichannelOnWells"
    assert (v["pip.p1000.plunger_bottom"], v["pip.p1000.plunger_drop"], v["pip.p1000.press_mm"]) == (71.5, 91.5, 13)


def test_slots_and_articulation(ledger):
    slots = {s["slot"]: s for s in ledger["slots"]}
    assert len(slots) == 16
    assert [s for s, x in slots.items() if not x["pipette"]] == ["A4", "B4", "C4", "D4"]
    assert slots["A4"]["x"] == 492 and slots["A4"]["z"] == 14.5 and slots["D1"]["x"] == slots["D1"]["y"] == 0
    parts = " ".join(a["part"] for a in ledger["articulation"])
    for word in ("Gantry X", "Gantry Y", "Z_L", "Plunger", "pickup press", "eject", "Gripper jaws", "Z_G", "Front door"):
        assert word in parts
    for a in ledger["articulation"]:
        assert a["status"] and a["range"] and a["ids"]
        assert all(i in G.values() for i in a["ids"])


def test_export_geometry(tmp_path, ledger):
    out = G.export_geometry(tmp_path / "geometry.json")
    doc = json.loads((tmp_path / "geometry.json").read_text())
    assert doc == out == ledger
    assert (tmp_path / "geometry.json").read_text().isascii()


def test_twin_data_geometry_is_current(ledger):
    """twin/data/geometry.json is the ledger for the protocols as they are now (re-export it when they change)."""
    doc = json.loads((ROOT / "twin" / "data" / "geometry.json").read_text())
    assert {r["id"]: r["value"] for r in doc["rows"]} == {r["id"]: r["value"] for r in ledger["rows"]}


def test_page_values_equal_the_ledger():
    html = PAGE.read_text()
    page = G.page_values(html)
    v = G.values()
    assert len(page) >= 60
    for k, x in page.items():
        assert k in v, k
        assert x == v[k], (k, x, v[k])


def test_sync_page_keeps_the_page_and_adds_the_labware_rows(tmp_path):
    """sync_page leaves a current page as it is, and rebuilds the labware rows from the ledger-kinds block."""
    html = PAGE.read_text()
    page = tmp_path / "index.html"
    page.write_text(html)
    assert G.sync_page(page) == [] and page.read_text() == html
    vals = G.page_values(html)
    lw = [k for k in vals if k.startswith("lw.")]
    assert lw == G.page_labware_ids(html, G.values()) and len(lw) >= 100
    body = json.dumps({k: x for k, x in vals.items() if not k.startswith("lw.")}, separators=(",", ":"))
    page.write_text(G.PAGE_BLOCK.sub(lambda m: m.group(1) + body + m.group(3), html, count=1))
    assert G.sync_page(page) == lw and page.read_text() == html


def test_page_draws_from_the_ledger_not_old_constants():
    html = PAGE.read_text()
    flat = re.sub(r"\s+", "", html)
    for stale in ("TIPLEN={", "RACK_TOP+2", "ps.x+35", "PlaneGeometry(158,97)", "FOOT={w:127.76", "h:41.4", "z0:42.74",
                  "sqx:8.35", "bot:2.9", "bot:0.9,", "-35,330", "rbox(50,300,95"):
        assert stale not in flat, stale
    assert "geometry.json" in html and "layout.json" in html and "flow.json" in html
    assert html.isascii()


def test_page_labware_kinds_are_the_protocols_load_names(ledger):
    """The page's kind -> load name table (its ledger-kinds block) matches every protocol's LABWARE and TIPRACKS."""
    m = re.search(r'<script type="application/json" id="ledger-kinds">(.*?)</script>', PAGE.read_text(), re.S)
    kinds = json.loads(m.group(1))
    v = G.values()
    n = 0
    for p in ledger["protocols"].values():
        for role, ln, _slot in p["labware"] + p["racks"]:
            assert kinds[role] == ln, (role, ln)
            assert f"lw.{ln}.x" in v
            n += 1
    assert n >= 40
