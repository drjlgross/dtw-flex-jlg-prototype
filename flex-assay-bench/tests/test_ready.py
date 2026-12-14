"""The 8 assay protocols, ready for a real Flex: what the plan and the protocol file tell the robot and the operator.

Each test replays the plans with the maker's well geometry: the innerLabwareGeometry in the opentrons 10.1.0
definitions, through the opentrons package's own height math (the versions apiLevel 2.20 loads carry none, so the
first later version with the same well stands in). The dye protocols stay byte for byte what they were.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import pathlib
import re

import pytest

from flexbench import labware as L
from flexbench import protocols
from flexbench.design import Config, build
from flexbench.render_flex import render
from flexbench.sim import Sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
ASSAYS = [s for s in protocols.SPECS if s[0] != "dye"]
NAMES = [protocols.file_name(a, f, p, part) for a, f, p, _, part, _ in ASSAYS]
DEFS = {"res12": ("nest_12_reservoir_15ml", 3), "deep96": ("nest_96_wellplate_2ml_deep", 3),
        "pcr96": ("nest_96_wellplate_100ul_pcr_full_skirt", 3), "plate96": ("corning_96_wellplate_360ul_flat", 3),
        "plate96s": ("corning_96_wellplate_360ul_flat", 3), "plate384": ("corning_384_wellplate_112ul_flat", 4)}
PLATES = ("plate96", "plate384")
OVER_TIP_MM, ABOVE_MM = 0.5, 0.8
# the dye files and plans as they were before this work (sha256)
DYE_FILES = {"dye_96_p1000.py": "508b26f0fe6a5b549e5dab477f172ed5e6dbfab0c0c3dc6e5ed16a5174d2c830",
             "dye_96_p1000_deepwell.py": "76cd2d62076fae0d25edc25a8691b4bf215a49208ec6bf7985579797723e279c"}
DYE_PLANS = {"plate": "09ce24d648d3bcad6cc385f43009854d309f68d115651f8f36c8048c113f649d",
             "deep_well": "962f6e6ca918b1a9a88cf8cee977b97abbdb7f9e78213c27e15f53825f2e9e50"}
# the assay plans the diagnosis benchmark's cases come from (legacy=True)
LEGACY_PLANS = {("ip1", "96", "p1000"): "978e46196aa0f91beffd0018899c1a64fdaaa0e7ae2d71de957e93f275932c00",
                ("ip1", "384", "p50"): "758fe22550c7a92fcefd877332b2f0f49d24be54c7a676f935416fba642037a5",
                ("camp_gs", "96", "p1000"): "1062d117f12da03e22c8586ebcba626c35144a7c963c0aa24aa20fb113d05725",
                ("camp_gs", "384", "p50"): "3501f3e1b513d66648033394ef4965ffe3ef836764848e9b4453f12538e56ef0",
                ("camp_gi", "96", "p1000"): "661c882c2502a9f52fa1c2b7c4f90382a8f4117f96f675b88163fbf4d6034ecd",
                ("camp_gi", "384", "p50"): "dec5a8179129ec2aa383eff25395a6f9dbfccfd6d0ca80af4513ed37b17df1d6",
                ("barr", "96", "p1000"): "aa16c6922852958fdb1e1b55766fcc1f19299c395b2192c77152b21e1fb7ff60"}


# ----------------------------------------------------------------------------- geometry (the opentrons package's)

@functools.lru_cache(maxsize=None)
def _geometry(lw: str):
    import opentrons_shared_data
    from opentrons_shared_data.labware.labware_definition import InnerWellGeometry
    name, version = DEFS[lw]
    path = pathlib.Path(opentrons_shared_data.__file__).parent / "data/labware/definitions/2" / name / f"{version}.json"
    d = json.loads(path.read_text())
    return InnerWellGeometry.model_validate(d["innerLabwareGeometry"][d["wells"]["A1"]["geometryDefinitionId"]])


def height(lw: str, ul: float) -> float:
    from opentrons.protocol_engine.state.inner_well_math_utils import find_height_inner_well_geometry
    return float(find_height_inner_well_geometry(max(0.0, ul), _geometry(lw)))


def volume(lw: str, mm: float) -> float:
    from opentrons.protocol_engine.state.inner_well_math_utils import find_volume_inner_well_geometry
    return float(find_volume_inner_well_geometry(max(0.0, mm), _geometry(lw)))


# ----------------------------------------------------------------------------- plans, files, parameters

@functools.lru_cache(maxsize=None)
def plan_of(assay: str, fmt: str, pip: str, **kw) -> dict:
    return build(Config(assay=assay, fmt=fmt, pipette=pip, **kw))


def files():
    """(file name, plan, days) for each assay protocol file."""
    for (assay, fmt, pip, days, part, _), name in zip(ASSAYS, NAMES):
        yield name, plan_of(assay, fmt, pip), days


@functools.lru_cache(maxsize=None)
def text_of(name: str) -> str:
    _, plan, days = next(f for f in files() if f[0] == name)
    part = name.rsplit("_", 1)[-1][:-3]
    return render(plan, days=days, title_suffix=f"(day {part[3:]})" if part.startswith("day") else "")


def header(text: str) -> str:
    return text.split("\nimport json\n", 1)[0]


class _Params:
    def __init__(self):
        self.got = {}

    def _add(self, **kw):
        self.got[kw["variable_name"]] = kw

    add_str = add_bool = add_float = add_int = _add


@functools.lru_cache(maxsize=None)
def params(name: str) -> dict:
    ns: dict = {}
    exec(compile(text_of(name), name, "exec"), ns)       # defines constants and functions only
    p = _Params()
    ns["add_parameters"](p)
    return p.got


def max_lift(name: str) -> float:
    p = params(name).get("lift_mm")
    if p is None:
        return 0.0
    return max(c["value"] for c in p["choices"]) if p.get("choices") else float(p["maximum"])


def plan_lift(plan: dict) -> float:
    return max(max_lift(n) for n, p, _ in files() if p is plan)


def replay(plan: dict):
    """Every mix, draw and dispense in order with the volume it leaves: per trough for the 12-well reservoir (the 8
    channels draw on one trough at once), per well for plates (the A-row well stands for its column)."""
    vol: dict = {("res12", w): r["load_uL"] for w, r in plan["reservoir"].items()}
    if plan["source_load_uL"]:
        vol[("pcr96", "A1")] = min(plan["source_load_uL"].values())
    if plan.get("standards_load_uL"):
        vol[("deep96", "A12")] = plan["standards_load_uL"]
    for op in plan["ops"]:
        if op["op"] != "group":
            continue
        for i, tr in enumerate(op["transfers"]):
            s = (tr["src"]["lw"], L.target_well(tr["src"]["lw"], tr["src"]["col"], tr["src"]["off"]))
            d = (tr["dst"]["lw"], L.target_well(tr["dst"]["lw"], tr["dst"]["col"], tr["dst"]["off"]))
            ns, nd = (8 if s[0] == "res12" else 1), (8 if d[0] == "res12" else 1)
            if tr.get("mix_before"):
                yield "mix", op, tr, s, vol.get(s, 0.0) - tr["mix_before"][1] * ns
            vol[s] = vol.get(s, 0.0) - tr["vol"] * ns
            yield "draw", op, tr, s, vol[s]
            before = vol.get(d, 0.0)
            vol[d] = before + tr["vol"] * nd
            yield "dispense", op, tr, d, (before, vol[d], i < len(op["transfers"]) - 1)
            if tr.get("mix_after"):
                yield "mix", op, tr, d, vol[d] - tr["mix_after"][1] * nd


def assay_plans():
    seen = []
    for _, plan, _ in files():
        if not any(plan is p for p in seen):
            seen.append(plan)
    return seen


def pauses(plan: dict) -> list[tuple[int, dict]]:
    return [(i, op) for i, op in enumerate(plan["ops"]) if op["op"] == "pause"]


def touches(op: dict, lws=PLATES) -> bool:
    return op["op"] == "group" and any(tr[s]["lw"] in lws for tr in op["transfers"] for s in ("src", "dst"))


# ----------------------------------------------------------------------------- 1. pauses name every off-deck step

@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_pauses_name_every_off_deck_step(plan):
    """a pause that seals or lids the assay plate before the robot
    works in it again says to take the seal or lid off; a plate taken off B2 goes back in B2 with A1 at the back left;
    the last pause says how to cover the plate, how long, where, to read and to resume."""
    ops = plan["ops"]
    for i, op in pauses(plan):
        t = op["text"].lower()
        later = [o for o in ops[i + 1:] if o.get("day", 1) == op.get("day", 1)]
        if any(touches(o) for o in later) and re.search(r"\bseal\b|\bseal it\b|lid on|its lid", t):
            assert "remove the seal" in t or "lid off" in t, op["text"]
        if "off b2" in t and any(touches(o) for o in later):
            assert "back in b2" in t and "a1 at the back left" in t, op["text"]
    last = ops[-1]
    assert last["op"] == "pause" and last["step"] == "detect"
    t = last["text"].lower()
    cover = {"ip1": "lid", "camp_gs": "seal", "camp_gi": "seal", "barr": "lid"}[plan["assay"]]
    assert cover in t and ({"lid": "seal", "seal": "lid"}[cover] not in t), last["text"]
    assert "room temperature" in t and "read" in t and "resume" in t and "60 min" in t
    if plan["fmt"] == "96" and plan["assay"] != "barr":
        assert "standards plate" in t, last["text"]
    if plan["assay"] == "camp_gi":
        fsk = next(op for _, op in pauses(plan) if op["step"] == "forskolin")["text"].lower()
        assert "remove the seal" in fsk and "back in b2" in fsk and "30 min at 37 c" in fsk


def test_barr_cell_plate_comes_to_the_deck_at_a_pause():
    """on day 2 the cell plate comes from the incubator only after the dilutions,
    at a pause right before the first agonist stroke."""
    plan = plan_of("barr", "96", "p1000")
    day2 = [op for op in plan["ops"] if op.get("day") == 2]
    first = next(i for i, op in enumerate(day2) if touches(op))
    assert day2[first - 1]["op"] == "pause", [op["step"] for op in day2[:first + 1]]
    t = day2[first - 1]["text"].lower()
    assert "incubator" in t and "lid off" in t and "back in b2" not in t and "in b2" in t and "a1 at the back left" in t
    assert all(op["step"] in ("compound_prep", "diluent", "serial_dilution") for op in day2[:first - 1])


# ----------------------------------------------------------------------------- 2. labels carry contents

@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_reagent_labels_carry_contents(plan):
    """IBMX on every cAMP buffer that needs it; the diluent's DMSO percent and
    recipe; the Gi forskolin trough's strength."""
    res = {w: r["contents"] for w, r in plan["reservoir"].items()}
    pct = plan["dilution"]["dmso_working_pct"]
    assert f"{pct:g}% DMSO" in res["A2"], res["A2"]
    assert re.search(r"\d+(\.\d+)? uL DMSO \+ \d+(\.\d+)? uL", plan["reservoir"]["A2"].get("recipe", "")), plan["reservoir"]["A2"]
    if plan["assay"].startswith("camp"):
        for w in ("A1", "A2", "A3") + (("A7",) if plan["assay"] == "camp_gi" else ()):
            assert "IBMX 0.5 mM" in res[w], (w, res[w])
    if plan["assay"] == "camp_gi":
        assert "forskolin 10X" in res["A7"] and "final" in res["A7"], res["A7"]


def test_gi_forskolin_strength_comes_from_the_config():
    """Config.fsk_final_uM reaches the A7 label (10X working solution, in the IBMX buffer); unset, it is an open
    operator input that the plan and its warning name."""
    set_ = plan_of("camp_gi", "96", "p1000", fsk_final_uM=1.0)
    a7 = set_["reservoir"]["A7"]
    assert "forskolin 10X = 10 uM (1 uM final)" in a7["contents"] and "IBMX 0.5 mM" in a7["contents"]
    assert "2 mM" in a7["recipe"] and "just before use" in a7["recipe"]
    assert all(c["ok"] for c in set_["checks"] if c["level"] == "fail" or c["name"].startswith("forskolin"))
    dmso = next(c for c in set_["checks"] if c["name"] == "DMSO at or under 1 percent")
    assert "forskolin 0.05%" in dmso["detail"] and "IBMX 0.1%" in dmso["detail"]
    high = plan_of("camp_gi", "96", "p1000", fsk_final_uM=10.0)       # 5% DMSO in A7: 0.5% more in the well
    assert not next(c for c in high["checks"] if c["name"] == "DMSO at or under 1 percent")["ok"]
    unset = plan_of("camp_gi", "96", "p1000")
    assert "final: operator input" in unset["reservoir"]["A7"]["contents"]
    warn = next(c for c in unset["checks"] if c["name"] == "forskolin final concentration set")
    assert not warn["ok"] and warn["level"] == "warn" and "fsk_final_uM" in warn["detail"]
    assert any(x["name"] == "forskolin final (uM)" and x["value"] is None for x in unset["ready"]["operator_inputs"])


# ----------------------------------------------------------------------------- 3 and 4. lift, dead volume, mixes

@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_no_draw_takes_air_at_the_largest_raise_heights(plan):
    """at the largest Raise heights
    the files allow, every last draw and the lowest point of every mix keep 0.5 mm of liquid over the tip."""
    lift = plan_lift(plan)
    short = []
    for kind, op, tr, (lw, w), left in (e for e in replay(plan) if e[0] in ("mix", "draw")):
        over = height(lw, left) - (tr["asp_z"] + lift)
        if over < OVER_TIP_MM - 1e-6:
            short.append(f"{op['id']} {op['step']} {kind} {lw} {w}: {left:.1f} uL left, {over:+.2f} mm over the tip")
    assert not short, f"Raise heights {lift:g} mm: " + "; ".join(short[:6])


@pytest.mark.parametrize("name", NAMES)
def test_files_state_the_raise_heights_the_loads_cover(name):
    """The header says how far Raise heights may go; the parameter offers no more (0 mm: no parameter)."""
    x = max_lift(name)
    assert f"loads cover Raise heights up to {x:g} mm" in header(text_of(name)), header(text_of(name))[-900:]
    p = params(name).get("lift_mm")
    if x:
        assert [c["value"] for c in p["choices"]] == [i * 0.5 for i in range(int(round(x / 0.5)) + 1)]
    else:
        assert p is None


@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_cells_are_added_at_a_pause_and_kept_in_suspension(plan):
    """a pause right before the first cell stroke says to add the cells to A3
    now; the trough is resuspended before at least every second stroke."""
    step = "plate_cells" if plan["assay"] == "barr" else "cells"
    i = next(i for i, op in enumerate(plan["ops"]) if op["op"] == "group" and op["step"] == step)
    prev = plan["ops"][i - 1]
    assert prev["op"] == "pause" and "A3" in prev["text"] and "now" in prev["text"].lower(), prev
    for op in (op for op in plan["ops"] if op["op"] == "group" and op["step"] == step):
        gaps = [j for j, tr in enumerate(op["transfers"]) if not tr.get("mix_before")]
        assert all(j - 1 not in gaps for j in gaps), (op["id"], gaps)


def test_384_prep_mix_turns_the_well_over():
    """the top working solution, which every dose comes from, is mixed with at least 3 times its volume."""
    for plan in assay_plans():
        tr = next(tr for op in plan["ops"] if op["op"] == "group" and op["step"] == "compound_prep"
                  for tr in op["transfers"] if tr.get("mix_after"))
        n, v = tr["mix_after"]
        assert n * v >= 3 * plan["dilution"]["prep_volume_uL"] - 1e-6, (plan["assay"], plan["fmt"], tr["mix_after"])


# ----------------------------------------------------------------------------- 5 and 6. heights and push-out

@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_shared_tips_stay_above_the_liquid(plan):
    """a tip that goes back to a shared source ends each dispense into a
    filled well at least 0.8 mm above the liquid it leaves, by the maker's geometry (tapered wells and 384 too)."""
    low = []
    for _, op, tr, (lw, w), (before, after, returns) in (e for e in replay(plan) if e[0] == "dispense"):
        if returns and before > 0 and lw != "res12" and tr["disp_z"] < height(lw, after) + ABOVE_MM - 1e-6:
            low.append(f"{op['id']} {op['step']} {lw} {w}: tip {tr['disp_z']} mm, liquid {height(lw, after):.2f} mm")
    assert not low, "; ".join(low[:6])


@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_push_out_only_above_the_liquid(plan):
    """push-out only where the tip ends above the liquid it leaves."""
    under = []
    for _, op, tr, (lw, w), (before, after, _) in (e for e in replay(plan) if e[0] == "dispense"):
        if tr["push_out"] and lw != "res12" and tr["disp_z"] <= height(lw, after):
            under.append(f"{op['id']} {op['step']} {lw} {w}: push-out {tr['push_out']} with the tip "
                         f"{height(lw, after) - tr['disp_z']:.2f} mm under")
    assert not under, "; ".join(under[:6])


@pytest.mark.parametrize("name", NAMES)
def test_mixes_set_their_own_push_out(name):
    """apiLevel 2.20's pip.mix sends the pipette's default push-out on its last dispense (final_push_out needs 2.24):
    the files write each mix as aspirate and dispense pairs with push-out 0 in the liquid, and say so."""
    text = text_of(name)
    assert "pip.mix(" not in text
    assert "push_out=0.0" in text and "final_push_out needs apiLevel 2.24" in header(text)


# ----------------------------------------------------------------------------- 7. detection reagents

@pytest.mark.parametrize("plan", [p for p in assay_plans() if p["assay"] != "barr"], ids=lambda p: p["assay"] + p["fmt"])
def test_detection_reagents_are_loaded_during_the_last_incubation(plan):
    """The detection troughs and the standards are loaded while the plate is in its last 37 C incubation, so no
    pause of their own stretches the stimulation; the trough recipes give the manual's storage facts (and the
    cryptate filter note where the manual has it)."""
    ops = plan["ops"]
    first = next(i for i, op in enumerate(ops) if op["op"] == "group" and op["step"] == "detection")
    last37 = max(i for i, op in pauses(plan) if op["step"] in ("stimulate", "forskolin"))
    assert not [op for i, op in pauses(plan) if last37 < i < first]
    text = ops[last37]["text"]
    assert ops[last37]["fill"] == ["A4", "A5", "A6"] and "standards" in text.lower() and "{" not in text, text
    assert all("2-8 C" in plan["reservoir"][w]["recipe"] for w in ("A4", "A5"))
    if plan["assay"] in ("ip1", "camp_gs"):
        assert "filter" in text.lower()


def test_standards_go_in_after_the_incubations():
    """Nothing runs between the last compound stroke and the stimulation pause, so the clock starts
    together; the standards go in after the 37 C steps, right before detection."""
    for plan in assay_plans():
        steps = [op["step"] for op in plan["ops"]]
        last = max(i for i, s in enumerate(steps) if s == "compound")
        assert steps[last + 1] == "stimulate", steps
        if plan["assay"] != "barr":
            assert min(i for i, s in enumerate(steps) if s == "standards") > steps.index("stimulate")


# ----------------------------------------------------------------------------- 8, 9. stand-ins, skip pauses

@pytest.mark.parametrize("name", NAMES)
def test_stand_ins_are_flagged_where_the_operator_reads(name):
    """each stand-in plate is flagged in the header; the HTRF 96 files say
    the assay plate is full area, off the manual's 96 format, so cell density depends on it; the 384 files say cells
    need a measured low-volume plate definition first and keep water runs possible."""
    h = header(text_of(name))
    _, plan, days = next(f for f in files() if f[0] == name)
    roles = {tr[s]["lw"] for op in plan["ops"] if op["op"] == "group" and (days is None or op["day"] in days)
             for tr in op["transfers"] for s in ("src", "dst")}
    for role in roles & {"deep96", "plate96", "plate384", "plate96s"}:
        ln = re.escape(L.LABWARE[role]["load_name"])
        assert re.search(rf"STAND-IN[^\n]*\({ln}\)|\({ln}\)[^\n]*STAND-IN", h), (role, h[:1500])
    if plan["fmt"] == "96" and plan["assay"] != "barr":
        ln = re.escape(L.LABWARE["plate96"]["load_name"])
        line = re.search(rf"STAND-IN \({ln}\):[^\n]*", h).group(0)
        assert "full area" in line and ("half-area" in line or "low volume" in line) and "cell density" in line, line
    if plan["fmt"] == "384":
        assert "WATER RUNS ONLY" in h and "measured definition" in h
        chk = next(c for c in plan["checks"] if c["name"] == "384 low-volume plate: measured definition for cells")
        assert not chk["ok"] and chk["level"] == "warn"


@pytest.mark.parametrize("name", NAMES)
def test_no_skip_pauses_on_cell_protocols(name):
    """a cell protocol offers no switch that skips its incubations."""
    assert "dry_run" not in params(name)
    assert "Skip pauses: not offered" in header(text_of(name))


# ----------------------------------------------------------------------------- 10. smaller items

def test_two_day_files_carry_their_own_time_and_tip_racks():
    """each day file prints its own robot time and loads only the racks
    that day uses; day 2 starts every rack at column 1."""
    plan = plan_of("barr", "96", "p1000")
    for day in (1, 2):
        text = text_of(f"barr_96_p1000_day{day}.py")
        secs = Sim(plan, seed=0, nominal=True, infinite=True).run(days=[day]).robot_seconds()
        assert f"Robot time estimate (timing model, untested): {secs / 60:.1f} min of motion" in text
        racks = json.loads(re.search(r"^TIPRACKS = (.*)$", text, re.M).group(1))
        used = {}
        for op in plan["ops"]:
            if op["op"] == "group" and op["day"] == day:
                used[op["tips"]] = used.get(op["tips"], 0) + 1
        for t, n in used.items():
            assert sum(r[0] == t for r in racks) == math.ceil((n + 1) / 12), (day, t, n, racks)
        assert {r[0] for r in racks} == set(used)


@pytest.mark.parametrize("plan", assay_plans(), ids=lambda p: f"{p['assay']}_{p['fmt']}")
def test_every_tip_type_keeps_a_spare_column(plan):
    """a failed pick-up has a spare column to go to."""
    for t, n in plan["tip_columns"].items():
        assert 12 * sum(r["tips"] == t for r in plan["tip_racks"]) > n, (t, n, plan["tip_racks"])


@pytest.mark.parametrize("plan", [p for p in assay_plans() if p["assay"] != "barr"], ids=lambda p: p["assay"] + p["fmt"])
def test_standards_recipe_makes_the_load(plan):
    """the plan prints the manual's standard dilution scaled so each standard makes the planned load."""
    rec = plan["standards_recipe"]
    assert rec and min(rec["yield_uL"].values()) >= plan["standards_load_uL"], rec
    assert rec["lines"] and all(re.search(r"\d", ln) for ln in rec["lines"])


@pytest.mark.parametrize("plan", [p for p in assay_plans() if p["assay"] != "barr"], ids=lambda p: p["assay"] + p["fmt"])
def test_cell_density_is_an_operator_input_in_the_plan(plan):
    """cells per well is the operator's (the manuals: optimize); the plan records it and the A3 label and
    the cells pause carry it."""
    assert "cells_per_well" in plan["config"]
    assert any(x["name"] == "cells per well" for x in plan["ready"]["operator_inputs"])
    assert "cells per well" in plan["reservoir"]["A3"]["contents"]
    dense = plan_of(plan["assay"], plan["fmt"], plan["pipette"], cells_per_well=10000.0)
    v = dense["volumes_uL"]["cells"]
    assert f"10000 cells per well ({round(10000 / v * 1000)} cells per mL)" in dense["reservoir"]["A3"]["contents"]


@pytest.mark.parametrize("plan", [p for p in assay_plans() if p["pipette"] == "p50"], ids=lambda p: p["assay"])
def test_low_volume_strokes_are_flagged(plan):
    """strokes under 5 uL on the 50 uL pipette (low-volume mode, wider accuracy spec) are a warning; the 1 uL
    forskolin gets fresh tips for each set of wells."""
    small = sorted({tr["vol"] for op in plan["ops"] if op["op"] == "group" for tr in op["transfers"] if tr["vol"] < 5})
    chk = next(c for c in plan["checks"] if c["name"] == "no stroke near the pipette minimum")
    assert not chk["ok"] and all(f"{v:g}" in chk["detail"] for v in small)
    for op in (op for op in plan["ops"] if op["op"] == "group" and op["step"] == "forskolin"):
        assert len(op["transfers"]) == 1, op["id"]


# ----------------------------------------------------------------------------- committed files and run cards

def _without_status(text: str) -> str:
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("Status: "))


@pytest.mark.parametrize("name", NAMES)
def test_committed_assay_protocols_match_the_current_plans(name):
    """protocols/ is what runs on the robot: each assay file is what its current plan renders."""
    assert _without_status((ROOT / "protocols" / name).read_text()) == _without_status(text_of(name)), (
        f"protocols/{name} is stale: run python -m flexbench render-all")


def test_run_cards_are_current_and_cover_every_assay_file():
    """bench/run_cards.html: one card per assay file, built from the current plans and the manifest; each card gives
    the loads with the Raise heights they cover, every pause of its days in plan order and the open inputs."""
    from flexbench import runcard
    manifest = {pathlib.Path(r["file"]).name: r for r in json.loads((ROOT / "protocols" / "manifest.json").read_text())}
    page = runcard.page(runcard.assay_files(), manifest)
    assert (ROOT / "bench" / "run_cards.html").read_text() == page, (
        "bench/run_cards.html is stale: run python -m flexbench.runcard")
    assert page.isascii()
    cards = page.split("<section class=\"card\"")[1:]
    assert len(cards) == len(NAMES)
    for (name, plan, days), card in zip(files(), cards):
        assert f"protocols/{name}" in card and "NOT yet run on a robot" in card
        assert f"the loads cover Raise heights up to {plan['ready']['lift_max_mm']:g} mm" in card
        steps = [op["step"].replace("_", "-") for _, op in pauses(plan) if days is None or op["day"] in days]
        assert re.findall(r"<li><b>([a-z-]+)</b> <span class=\"m\">\(", card) == steps, name
        for w, r in plan["reservoir"].items():
            if days is None or f"of day {days[0]}" in r["when"]:
                assert re.search(rf"<td>RES {w}</td><td>[^<]*</td><td class=\"n\">{r['load_uL']:g}</td>", card), (name, w)
        assert all(x["name"] in card for x in plan["ready"]["operator_inputs"])
        assert ("WATER RUNS ONLY" in card) == (plan["fmt"] == "384")


# ----------------------------------------------------------------------------- dye files, legacy plans, geometry

def test_dye_protocols_and_plans_are_unchanged():
    for name, sha in DYE_FILES.items():
        assert hashlib.sha256((ROOT / "protocols" / name).read_bytes()).hexdigest() == sha, name
    for layout, sha in DYE_PLANS.items():
        s = json.dumps(build(Config(assay="dye", dye_layout=layout)), sort_keys=True, default=str)
        assert hashlib.sha256(s.encode("utf-8")).hexdigest() == sha, layout


@pytest.mark.parametrize("key", sorted(LEGACY_PLANS))
def test_legacy_switch_rebuilds_the_earlier_plans(key):
    """Config(legacy=True) builds the assay plans exactly as before (the diagnosis benchmark's cases)."""
    a, f, p = key
    s = json.dumps(build(Config(assay=a, fmt=f, pipette=p, legacy=True)), sort_keys=True, default=str)
    assert hashlib.sha256(s.encode("utf-8")).hexdigest() == LEGACY_PLANS[key]


def test_inner_geometry_matches_the_opentrons_math():
    import opentrons_shared_data
    for lw, (name, version) in DEFS.items():
        d = json.loads((pathlib.Path(opentrons_shared_data.__file__).parent / "data/labware/definitions/2" / name
                        / f"{version}.json").read_text())
        assert L.WELL_SHAPE[lw][0] == version
        top = max(s["topHeight"] for s in d["innerLabwareGeometry"][d["wells"]["A1"]["geometryDefinitionId"]]["sections"])
        for mm in (0.1, 0.2, 0.5, 1.0, 1.5, 1.67, 2.0, 2.05, 2.5, 3.0, 5.0, 9.89, top / 2, top):
            mm = min(mm, top)
            assert L.inner_volume_ul(lw, mm) == pytest.approx(volume(lw, mm), rel=1e-6, abs=1e-6), (lw, mm)
            assert L.inner_height_mm(lw, volume(lw, mm)) == pytest.approx(mm, abs=1e-4), (lw, mm)
    assert [round(L.inner_volume_ul("res12", 1.5 + i / 2)) for i in range(3)] == [412, 658, 938]


@pytest.mark.slow
def test_every_assay_protocol_passes_opentrons_simulate(tmp_path):
    if not protocols._simulator():
        pytest.skip("opentrons_simulate not installed")
    res = protocols.render_all(tmp_path, specs=ASSAYS)
    assert [r["ot_ok"] for r in res] == [True] * len(ASSAYS), [r["ot_sim"] for r in res if not r["ot_ok"]]


def test_every_recipe_that_combines_liquids_ends_with_a_mix():
    """On the run cards, each recipe or standards line that puts 2 liquids together says to mix."""
    from flexbench import runcard
    combines = re.compile(r"\bdilute|\b\d+ (?:volumes?|parts?)\b.*\+")
    checked = 0
    for name, plan, _days in runcard.assay_files():
        lines = [(w, v["recipe"]) for w, v in plan["reservoir"].items() if v.get("recipe")]
        lines += [("standards", ln) for ln in (plan.get("standards_recipe") or {}).get("lines", [])]
        for where, text in lines:
            if text.startswith("Load "):
                continue            # moving made standards onto the plate, not combining
            if len(re.findall(r"\d+(?:\.\d+)? ?(?:uL|mL)\b", text)) >= 2 or combines.search(text):
                checked += 1
                assert "mix" in text.lower(), (name, where, text)
    assert checked >= 16
