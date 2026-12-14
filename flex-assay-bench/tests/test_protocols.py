"""Protocol files: the App runs the same steps the simulator ran.

Fast tests render without opentrons_simulate. The slow tests run
opentrons_simulate (about 5 s per file) on the dye protocols.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess

import pytest

from flexbench import labware as L
from flexbench import protocols
from flexbench.design import Config, build
from flexbench.ingest import GROUP_RE
from flexbench.render_flex import API_LEVEL, _ops_for_robot, render

DYE_FILES = {"plate": "dye_96_p1000.py", "deep_well": "dye_96_p1000_deepwell.py"}


def _const(text: str, name: str):
    """A JSON constant from the rendered protocol (NAME = ... up to the next top-level name)."""
    if name == "OPS":
        return json.loads(re.search(r'^OPS = json\.loads\(r"""(.*)"""\)$', text, re.M).group(1))
    m = re.search(rf"^{name} = (.*?)(?=^[A-Z_]+ = |^def |\Z)", text, re.M | re.S)
    return json.loads(m.group(1))


def _without_status(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("Status: "))


def test_dye_protocol_renders_as_valid_ascii_python(any_dye_plan, tmp_path):
    name = DYE_FILES[any_dye_plan["config"]["dye_layout"]]
    res = protocols.write_protocol(any_dye_plan, tmp_path / name, ot_sim=False)
    text = (tmp_path / name).read_text()
    assert text.isascii()
    compile(text, name, "exec")
    assert res["ot_ok"] is None and res["ot_sim"] == "skipped"
    assert res["blocking"] == [] and res["warnings"] == []
    assert res["seconds"] == any_dye_plan["robot_seconds_nominal"]
    assert "Status: NOT yet checked with opentrons_simulate; NOT yet run on a robot." in text
    assert f'requirements = {{"robotType": "Flex", "apiLevel": "{API_LEVEL}"}}' in text
    assert 'PIPETTE = "flex_8channel_1000"' in text and "LOW_VOLUME_PIPETTE = False" in text


def test_dye_protocol_carries_the_plans_strokes(any_dye_plan):
    text = render(any_dye_plan)
    ops = _const(text, "OPS")
    assert ops == _ops_for_robot(any_dye_plan, None)
    plan_ops = any_dye_plan["ops"]
    assert [(o["id"], o["step"]) for o in ops] == [(o["id"], o["step"]) for o in plan_ops]
    for o, p in zip(ops, plan_ops):
        if p["op"] != "group":
            assert o == {"op": "pause", "id": p["id"], "step": p["step"], "text": p["text"]}
            continue
        assert o["tips"] == p["tips"]
        assert len(o["transfers"]) == len(p["transfers"])
        for t, q in zip(o["transfers"], p["transfers"]):
            for k in ("vol", "asp_z", "disp_z", "flow", "mix_before", "mix_after", "push_out"):
                assert t[k] == q[k], (p["id"], k)
            for s in ("src", "dst"):
                assert t[s] == {"lw": q[s]["lw"], "well": L.target_well(q[s]["lw"], q[s]["col"], q[s]["off"])}


def test_dye_protocol_deck_and_loads_match_the_plan(any_dye_plan):
    text = render(any_dye_plan)
    labware = _const(text, "LABWARE")
    deck = any_dye_plan["deck"]
    assert labware["res12"][:2] == [L.LABWARE["res12"]["load_name"], deck["reservoir"]]
    assert labware["plate96"][:2] == [L.LABWARE["plate96"]["load_name"], deck["read"]]
    if "dilution" in deck:
        assert labware["deep96"][:2] == [L.LABWARE["deep96"]["load_name"], deck["dilution"]]
    else:
        assert "deep96" not in labware
    tipracks = _const(text, "TIPRACKS")
    assert tipracks == [[r["tips"], r["load_name"], r["slot"]] for r in any_dye_plan["tip_racks"]]
    liquids = _const(text, "LIQUIDS")
    assert {w: v for lw, w, _, v in liquids if lw == "res12"} == any_dye_plan["reservoir_load_uL"]
    for w in any_dye_plan["reservoir_empty"]:
        assert f"#   res12 {w}: leave EMPTY (waste)" in text
    assert _const(text, "FLOW") == L.FLOW
    assert f'TRASH = "{L.TRASH_SLOT}"' in text


def test_protocol_comments_are_what_ingest_splits_on(any_dye_plan):
    """The executor prints "gNNN step: note" before each group; ingest keys its timing on that."""
    text = render(any_dye_plan)
    assert 'ctx.comment("%s %s: %s" % (op["id"], op["step"], op.get("note", "")))' in text
    for op in _const(text, "OPS"):
        if op["op"] == "group":
            m = GROUP_RE.match("%s %s: %s" % (op["id"], op["step"], op.get("note", "")))
            assert m and m.groups() == (op["id"], op["step"])


@pytest.mark.parametrize("layout", sorted(DYE_FILES))
def test_committed_dye_protocol_matches_the_current_plan(root, layout):
    """protocols/ is what runs on the robot: it must be what the current plan renders."""
    path = root / "protocols" / DYE_FILES[layout]
    if not path.exists():
        pytest.skip(f"{path.name} not rendered yet")
    plan = build(Config(assay="dye", dye_layout=layout))
    assert _without_status(path.read_text()) == _without_status(render(plan)), (
        f"protocols/{path.name} is stale: run python -m flexbench render-all")


def test_every_protocol_renders_without_blocking_checks(tmp_path):
    res = protocols.render_all(tmp_path, ot_sim=False)
    assert [pathlib.Path(r["file"]).name for r in res] == [
        f"{a}_{f}_{p}{'_' + part if part else ''}.py" for a, f, p, _, part, _ in protocols.SPECS]
    for r in res:
        text = pathlib.Path(r["file"]).read_text()
        assert text.isascii(), r["file"]
        compile(text, r["file"], "exec")
        assert r["blocking"] == [], (r["file"], r["blocking"])
        assert r["seconds"] > 0
    parts = {pathlib.Path(r["file"]).name: r["part"] for r in res}
    assert parts["barr_96_p1000_day1.py"] == "day 1" and parts["barr_96_p1000_day2.py"] == "day 2"


def test_two_day_protocol_files_split_the_ops_by_day():
    plan = build(Config(assay="barr"))
    day1, day2 = _ops_for_robot(plan, [1]), _ops_for_robot(plan, [2])
    assert {o["id"] for o in day1} | {o["id"] for o in day2} == {o["id"] for o in plan["ops"]}
    assert not {o["id"] for o in day1} & {o["id"] for o in day2}
    assert [o["step"] for o in day1] == ["add_cells", "plate_cells", "plate_cells"]


# ----------------------------------------------------------------------------- opentrons_simulate

def _need_simulator():
    if not protocols._simulator():
        pytest.skip("opentrons_simulate not installed")


@pytest.mark.slow
@pytest.mark.parametrize("layout", sorted(DYE_FILES))
def test_opentrons_simulate_passes_the_dye_protocol(tmp_path, layout):
    _need_simulator()
    plan = build(Config(assay="dye", dye_layout=layout))
    path = tmp_path / DYE_FILES[layout]
    res = protocols.write_protocol(plan, path, ot_sim=True)
    assert res["ot_ok"] is True, res["ot_sim"]
    assert res["ot_sim"].startswith("passed")
    assert f"Status: opentrons_simulate passed (opentrons {protocols.ot_version()}); NOT yet run on a robot." \
        in path.read_text()


@pytest.mark.slow
def test_opentrons_simulate_prints_one_group_comment_per_plan_group(dye_plan, tmp_path):
    """The comments the robot logs are the ones ingest splits on, in plan order."""
    _need_simulator()
    path = tmp_path / "dye_96_p1000.py"
    protocols.write_protocol(dye_plan, path, ot_sim=False)
    r = subprocess.run([protocols._simulator(), str(path)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    groups = [GROUP_RE.match(ln).groups() for ln in r.stdout.splitlines() if GROUP_RE.match(ln)]
    assert groups == [(op["id"], op["step"]) for op in dye_plan["ops"] if op["op"] == "group"]
    n_asp = sum(1 for ln in r.stdout.splitlines() if ln.startswith("Aspirating"))
    assert n_asp == sum(len(op["transfers"]) for op in dye_plan["ops"] if op["op"] == "group")
    assert "Pausing robot operation" in r.stdout
