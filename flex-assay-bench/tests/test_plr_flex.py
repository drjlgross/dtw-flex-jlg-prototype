"""PyLabRobot runner: the recorded call sequence is what the plan implies, and a real
run refuses unless it has everything it needs.

Nothing here imports PyLabRobot or reaches a robot. Real-run paths either stop before
the import or get a fake PyLabRobot (FakePLR below). PyLabRobot's own simulation is not
used: the sparse clone of commit 7570815 does not import (pylabrobot.config, .io and
.lib are not checked out, and the blobless clone would fetch them from GitHub), and the
new Flex driver has no chatterbox backend. Set FLEXBENCH_PLR_SRC to a PyLabRobot
checkout to compare the fake's method signatures with PyLabRobot's source instead.
"""
from __future__ import annotations

import ast
import asyncio
import glob
import importlib.util
import inspect
import json
import os
import pathlib
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from flexbench import labware as L
from flexbench import plr_flex as P
from flexbench.design import Config, build

PLANS = {"dye_plate": {"assay": "dye", "dye_layout": "plate"},
         "dye_deep_well": {"assay": "dye", "dye_layout": "deep_well"},
         "ip1_96": {"assay": "ip1", "fmt": "96", "pipette": "p1000"}}
# groups, transfers, mix_after, mix_before, pauses: the plans this runner was checked against, by dry run. ip1_96 with
# the bench rules: cells resuspended before every 2nd stroke; an add-cells pause; the detection reagents loaded during
# the last incubation's pause, so no pause of its own before detection (the fake walks every plan below)
SHAPE = {"dye_plate": (12, 24, 11, 0, 1), "dye_deep_well": (14, 34, 11, 0, 1), "ip1_96": (30, 82, 10, 6, 3)}
NO_ROBOT = "192.0.2.1"   # TEST-NET-1 (RFC 5737): reserved for documentation, never a robot
PLR_SRC = pathlib.Path(os.environ.get("FLEXBENCH_PLR_SRC", "/nonexistent"))
HEAD_METHODS = ("pick_up_tips", "drop_tips", "discard_tips", "aspirate", "aspirate_container", "dispense",
                "dispense_container", "mix", "configure_for_volume", "get_mounted_tips", "has_tip_on_hardware")


def plan_for(key: str) -> dict:
    return build(Config(**PLANS[key]))


def groups(plan: dict) -> list:
    return [op for op in plan["ops"] if op["op"] == "group"]


def no_import(*_a, **_k):
    raise AssertionError("PyLabRobot must not be imported on this path")


# ----------------------------------------------------------------------------- counts

def test_plan_shapes_this_runner_was_checked_against():
    for key, shape in SHAPE.items():
        plan = plan_for(key)
        trs = [tr for op in groups(plan) for tr in op["transfers"]]
        got = (len(groups(plan)), len(trs), sum(bool(t["mix_after"]) for t in trs),
               sum(bool(t["mix_before"]) for t in trs), len(plan["ops"]) - len(groups(plan)))
        assert got == shape, key


@pytest.mark.parametrize("mode", ["practice", "real"])
@pytest.mark.parametrize("key", list(PLANS))
def test_call_counts_are_what_the_plan_implies(key, mode):
    plan = plan_for(key)
    gs = groups(plan)
    trs = [tr for op in gs for tr in op["transfers"]]
    calls = P.dry_run(plan, mode)
    c = Counter(call.name for call in calls)
    assert c["pick_up_tips"] == len(gs)
    assert c["aspirate"] + c["aspirate_container"] == len(trs)
    assert c["aspirate_container"] == sum(t["src"]["lw"] == "res12" for t in trs)
    assert c["dispense"] + c["dispense_container"] == len(trs)
    assert c["dispense_container"] == sum(t["dst"]["lw"] == "res12" for t in trs)
    assert c["mix"] == sum(bool(t["mix_after"]) for t in trs)
    assert sum("pre_mix" in call.args for call in calls) == sum(bool(t["mix_before"]) for t in trs)
    kept, other = ("drop_tips", "discard_tips") if mode == "practice" else ("discard_tips", "drop_tips")
    assert c[kept] == len(gs) and c[other] == 0
    assert c["add_comment"] == len(plan["ops"])
    assert c["wait_for_enter"] == len(plan["ops"]) - len(gs)
    assert c["configure_for_volume"] == 0          # p1000 plans
    assert P.call_counts(calls) == P.plan_counts(plan, mode)


# ----------------------------------------------------------------------------- wells and volumes

def _expected_liquid_calls(plan: dict, op: dict) -> list:
    """(name, resource, wells, volume, args) the plan implies for one group, built here
    from the plan alone (labware.well_name is the plan's own nozzle-to-well rule)."""
    out = []
    for tr in op["transfers"]:
        fl = L.FLOW[tr["flow"] or op["tips"]]
        ends = {}
        for end, verb, z, rate in (("src", "aspirate", tr["asp_z"], fl["aspirate"]),
                                   ("dst", "dispense", tr["disp_z"], fl["dispense"])):
            loc = tr[end]
            if loc["lw"] == "res12":
                name, wells = verb + "_container", (f"A{loc['col']}",)
            else:
                name = verb
                wells = tuple(L.well_name(loc["lw"], ch, loc["col"], loc["off"]) for ch in range(8))
            args = {"flow_rate": rate, "liquid_height": z}
            if end == "src" and tr["mix_before"]:
                reps, vol = tr["mix_before"]
                args["pre_mix"] = P.FakeMix(volume=float(vol), repetitions=int(reps), flow_rate=fl["aspirate"])
            ends[end] = (P.resource_name(plan, loc["lw"]), wells)
            out.append((name, *ends[end], tr["vol"], args))
        if tr["mix_after"]:
            reps, vol = tr["mix_after"]
            out.append(("mix", *ends["dst"], float(vol),
                        {"repetitions": int(reps), "liquid_height": tr["asp_z"],
                         "aspirate_flow_rate": fl["aspirate"], "dispense_flow_rate": fl["dispense"]}))
    return out


def _liquid(calls: list, op_id: str) -> list:
    return [(c.name, c.target, c.wells, c.volume, c.args) for c in calls
            if c.op == op_id and c.name in ("aspirate", "aspirate_container", "dispense", "dispense_container", "mix")]


@pytest.mark.parametrize("key", list(PLANS))
def test_first_and_last_groups_hit_the_plan_wells_and_volumes(key):
    plan = plan_for(key)
    calls = P.dry_run(plan, "real")
    gs = groups(plan)
    for op in (gs[0], gs[-1]):
        assert _liquid(calls, op["id"]) == _expected_liquid_calls(plan, op), op["id"]
        k = sum(1 for g in gs[:gs.index(op)] if g["tips"] == op["tips"])   # earlier columns of this tip type
        racks = [r for r in plan["tip_racks"] if r["tips"] == op["tips"]]
        pick = [c for c in calls if c.op == op["id"] and c.name == "pick_up_tips"]
        assert [(p.target, p.slot, p.args["column"]) for p in pick] == \
            [(f"tips_{op['tips']}_{racks[k // 12]['slot']}", racks[k // 12]["slot"], k % 12)]
        drop = [c for c in calls if c.op == op["id"] and c.name == "discard_tips"]
        assert [(d.target, d.slot) for d in drop] == [("trash", plan["deck"]["trash"])]


def test_dye_plate_first_and_last_groups_literally():
    """The dye plan, written out: water into every column, then the last dilution step."""
    calls = P.dry_run(plan_for("dye_plate"), "real")
    col = lambda c: tuple(f"{r}{c}" for r in "ABCDEFGH")   # noqa: E731
    g1 = _liquid(calls, "g001")
    assert [x[:4] for x in g1[0::2]] == [("aspirate_container", "reservoir", ("A1",), 100.0)] * 12
    assert [x[:4] for x in g1[1::2]] == [("dispense", "read_plate", col(c), 100.0) for c in range(1, 13)]
    assert all(x[4] == {"flow_rate": 80.0, "liquid_height": 1.0} for x in g1[0::2])
    assert all(x[4] == {"flow_rate": 120.0, "liquid_height": 1.0} for x in g1[1::2])
    assert _liquid(calls, "g012") == [
        ("aspirate", "read_plate", col(2), 100.0, {"flow_rate": 80.0, "liquid_height": 1.0}),
        ("dispense", "read_plate", col(1), 100.0, {"flow_rate": 120.0, "liquid_height": 1.85}),
        ("mix", "read_plate", col(1), 120.0, {"repetitions": 5, "liquid_height": 1.0,
                                              "aspirate_flow_rate": 80.0, "dispense_flow_rate": 120.0}),
        ("aspirate", "read_plate", col(1), 100.0, {"flow_rate": 80.0, "liquid_height": 1.0}),
        ("dispense_container", "reservoir", ("A12",), 100.0, {"flow_rate": 120.0, "liquid_height": 10.0}),
    ]
    g12 = [c for c in calls if c.op == "g012"]
    assert (g12[1].name, g12[1].target, g12[1].args) == ("pick_up_tips", "tips_t200_A1", {"column": 11})
    assert (g12[-1].name, g12[-1].target) == ("discard_tips", "trash")
    assert [c.line() for c in calls if c.op == "p013"][-1].startswith("(this computer) wait for Enter: Take the READ plate off the deck")


def test_every_aspirate_is_1_mm_off_the_bottom_in_both_dye_plans():
    for key in ("dye_plate", "dye_deep_well"):
        draws = [c for c in P.dry_run(plan_for(key)) if c.name in ("aspirate", "aspirate_container")]
        assert draws and all(c.args["liquid_height"] == 1.0 for c in draws), key


def test_practice_puts_each_column_back_where_it_came_from():
    calls = P.dry_run(plan_for("dye_deep_well"), "practice")
    picks = [(c.target, c.args["column"]) for c in calls if c.name == "pick_up_tips"]
    drops = [(c.target, c.args["column"]) for c in calls if c.name == "drop_tips"]
    assert picks == drops
    assert picks == [("tips_t200_A1", i) for i in range(12)] + [("tips_t200_A2", 0), ("tips_t200_A2", 1)]


def test_ip1_cell_troughs_mix_before_with_one_flow_rate():
    plan = plan_for("ip1_96")
    calls = P.dry_run(plan)
    pre = [c for c in calls if "pre_mix" in c.args]
    mixes = [tr["mix_before"] for op in groups(plan) for tr in op["transfers"] if tr["mix_before"]]
    assert len(pre) == len(mixes) == 6
    for c, (reps, vol) in zip(pre, mixes):
        assert c.name == "aspirate_container" and c.target == "reservoir"
        assert c.args["pre_mix"] == P.FakeMix(volume=vol, repetitions=reps, flow_rate=L.FLOW["cells"]["aspirate"])
        assert L.FLOW["cells"]["aspirate"] == L.FLOW["cells"]["dispense"]   # so one PyLabRobot rate loses nothing


# ----------------------------------------------------------------------------- the fake keeps PyLabRobot's books

def _bench_and_head(key="dye_plate"):
    plan = plan_for(key)
    bench = P.fake_bench(plan)
    P.seed_volumes(plan, bench)
    return plan, bench, P.FakeHead(P.Recorder(), 1000.0)


def test_fake_refuses_what_pylabrobot_refuses():
    plan, bench, head = _bench_and_head()
    plate, res, rack = bench.labware["plate96"], bench.labware["res12"], bench.racks["t200"][0]

    async def go():
        with pytest.raises(P.FakeError, match="no tips"):
            await head.aspirate(plate.column(0), 10.0)
        await head.pick_up_tips(rack.column(0))
        with pytest.raises(P.FakeError, match="draws"):                 # the read plate starts empty
            await head.aspirate(plate.column(0), 10.0)
        with pytest.raises(P.FakeError, match="single nozzle"):         # a trough well is not a column
            await head.aspirate(res.get_item("A1"), 10.0)
        await head.aspirate_container(res.get_item("A1"), 100.0)
        assert res.get_item("A1").tracker.volume == plan["reservoir_load_uL"]["A1"] - 800.0
        await head.dispense(plate.column(0), 50.0)
        with pytest.raises(P.FakeError, match="empty tips"):            # 50 uL still in each tip
            await head.mix(plate.column(0), 20.0, 2)
        await head.dispense(plate.column(0), 50.0)
        with pytest.raises(P.FakeError, match="exceeds"):
            await head.mix(plate.column(0), 250.0, 2)
        await head.discard_tips(bench.trash)
        with pytest.raises(P.FakeError, match="has no tips"):
            await head.pick_up_tips(rack.column(0))

    asyncio.run(go())


def test_every_plan_walks_through_the_fake_without_a_refusal():
    for spec in [{"assay": "dye", "dye_layout": "plate"}, {"assay": "dye", "dye_layout": "deep_well"},
                 *({"assay": a, "fmt": f, "pipette": p} for a, f, p in [
                     ("ip1", "96", "p1000"), ("ip1", "384", "p50"), ("camp_gs", "96", "p1000"),
                     ("camp_gs", "384", "p50"), ("camp_gi", "96", "p1000"), ("camp_gi", "384", "p50"),
                     ("barr", "96", "p1000")])]:
        plan = build(Config(**spec))
        for mode in ("practice", "real"):
            calls = P.dry_run(plan, mode)
            assert P.call_counts(calls) == P.plan_counts(plan, mode), (spec, mode)
        if spec.get("pipette") == "p50":
            first = [c for c in calls if c.name in ("configure_for_volume", "pick_up_tips")][:2]
            assert [c.name for c in first] == ["configure_for_volume", "pick_up_tips"], spec


# ----------------------------------------------------------------------------- labware and push-out

def test_labware_mapping_and_what_is_missing():
    assert {v["load_name"] for v in L.LABWARE.values()} <= set(P.PLR_LABWARE)
    mapped = {k: v["factory"] for k, v in P.PLR_LABWARE.items() if v["factory"]}
    assert mapped == {"corning_96_wellplate_360ul_flat": "cor_96_wellplate_360uL_Fb",
                      "nest_12_reservoir_15ml": "nest_12_troughplate_15000uL_Vb"}
    assert P.missing_labware(plan_for("dye_plate")) == []
    assert P.missing_labware(plan_for("dye_deep_well")) == [("deep96", "nest_96_wellplate_2ml_deep")]
    assert sorted(P.missing_labware(plan_for("ip1_96"))) == [
        ("deep96", "nest_96_wellplate_2ml_deep"), ("pcr96", "nest_96_wellplate_100ul_pcr_full_skirt")]
    assert P.preflight(plan_for("dye_plate")) == []
    (msg,) = P.preflight(plan_for("dye_deep_well"))
    assert "nest_96_wellplate_2ml_deep" in msg and "C2" in msg


def test_push_out_left_to_the_robot_equals_the_plan_for_both_dye_runs():
    for key in ("dye_plate", "dye_deep_well"):
        plan = plan_for(key)
        assert P.push_out_gaps(plan) == [], key
        assert "equals the plan" in P.push_out_line(plan)
    ip1 = plan_for("ip1_96")
    gaps = P.push_out_gaps(ip1)
    tips_of = {op["id"]: op["tips"] for op in groups(ip1)}
    assert gaps and all(g["robot_uL"] == P.ROBOT_PUSH_OUT_UL["p1000"][tips_of[g["op"]]] for g in gaps)
    assert all(g["plan_uL"] != g["robot_uL"] for g in gaps)


def test_robot_push_out_table_matches_opentrons_shared_data():
    import opentrons_shared_data
    root = pathlib.Path(opentrons_shared_data.__file__).parent / "data/pipette/definitions/2/liquid/eight_channel"
    where = {"p1000": "p1000/default", "p50": "p50/default", "p50 low-volume": "p50/lowVolumeDefault"}
    for key, sub in where.items():
        files = sorted(glob.glob(str(root / sub / "3_*.json")))   # generation 3: the Flex pipettes
        assert files, sub
        for f in files:
            tips = json.loads(pathlib.Path(f).read_text())["supportedTips"]
            for t, ul in P.ROBOT_PUSH_OUT_UL[key].items():
                assert tips[t]["defaultPushOutVolume"] == ul, (f, t)


# ----------------------------------------------------------------------------- the command line

@pytest.mark.parametrize("flags,missing", [
    ([], "--host, --mode, --go"),
    (["--mode", "practice", "--go"], "--host"),
    (["--host", NO_ROBOT, "--go"], "--mode"),
    (["--host", NO_ROBOT, "--mode", "real"], "--go"),
    (["--host", NO_ROBOT, "--mode", "practice"], "--go"),
])
def test_real_run_refuses_without_host_mode_and_go(monkeypatch, capsys, flags, missing):
    monkeypatch.setattr(P, "_import_plr", no_import)
    assert P.main(["--assay", "dye", *flags]) == 2
    assert f"refusing a real run without {missing}" in capsys.readouterr().err


def test_dry_run_and_go_together_refuse(monkeypatch, capsys):
    monkeypatch.setattr(P, "_import_plr", no_import)
    assert P.main(["--assay", "dye", "--dry-run", "--go"]) == 2
    assert "--dry-run and --go" in capsys.readouterr().err


def test_real_run_names_missing_labware_before_importing_pylabrobot(monkeypatch, capsys):
    monkeypatch.setattr(P, "_import_plr", no_import)
    assert P.main(["--assay", "dye", "--layout", "deep_well", "--host", NO_ROBOT, "--mode", "real", "--go"]) == 2
    err = capsys.readouterr().err
    assert "refusing the REAL run" in err and "nest_96_wellplate_2ml_deep" in err


def test_real_run_refuses_when_pylabrobot_is_not_importable(monkeypatch, capsys):
    def missing():
        raise ImportError("No module named 'pylabrobot'")
    monkeypatch.setattr(P, "_import_plr", missing)
    assert P.main(["--assay", "dye", "--host", NO_ROBOT, "--mode", "practice", "--go"]) == 2
    err = capsys.readouterr().err
    assert "refusing the PRACTICE run: PyLabRobot is not importable" in err and P.PLR_COMMIT in err


@pytest.mark.skipif(importlib.util.find_spec("pylabrobot") is not None, reason="PyLabRobot is installed here")
def test_without_pylabrobot_the_real_import_fails_before_any_network(capsys):
    assert P.main(["--assay", "dye", "--host", NO_ROBOT, "--mode", "real", "--go"]) == 2
    assert "PyLabRobot is not importable" in capsys.readouterr().err


def test_dry_run_prints_the_call_sequence(capsys):
    assert P.main(["--assay", "dye", "--dry-run"]) == 0
    out = capsys.readouterr().out
    first = out.splitlines()[0]
    assert first.startswith("DRY RUN of a REAL run") and "UNTESTED ON HARDWARE" in first
    assert "  head.pick_up_tips(tips_t200_A1.column(0))" in out
    assert "  head.aspirate_container(reservoir[A1], 100, flow_rate=80, liquid_height=1)" in out
    assert "  head.mix(read_plate[A1..H1], 120, repetitions=5, liquid_height=1, " in out
    assert "  head.dispense_container(reservoir[A12], 100, flow_rate=120, liquid_height=10)" in out
    assert "real run: no blocking problem found offline" in out
    assert "MISMATCH" not in out and "pick_up_tips 12/12" in out


# ----------------------------------------------------------------------------- a real run against a fake PyLabRobot

@dataclass
class Info:   # the fields of pylabrobot.opentrons.InstrumentInfo
    mount: str
    instrument_type: str
    name: str
    model: str
    channels: int | None = None
    minimum_volume: float | None = None
    maximum_volume: float | None = None


P1000 = Info("left", "pipette", "p1000_multi_flex", "p1000_multi_v3.5", 8, 5.0, 1000.0)


class FakeDeck:
    """The parts of pylabrobot.resources.opentrons.FlexDeck the runner uses."""

    def __init__(self, name: str = "flex_deck"):
        self.slots: dict = {}

    def assign_child_at_slot(self, resource, slot: str) -> None:
        if slot in self.slots:
            raise ValueError(f"Slot {slot} is already occupied by '{self.slots[slot].name}'.")
        self.slots[slot] = resource
        resource.slot = slot

    def get_slot(self, resource):
        return next((s for s, r in self.slots.items() if r is resource), None)

    def get_trash_area(self):
        for r in self.slots.values():
            if isinstance(r, P.FakeTrash):
                return r
        raise ValueError("No trash area configured on this deck.")


class FailingHead(P.FakeHead):
    """Fails on its first plate aspirate (in the dye plate plan: g003, the first dilution step)."""

    async def aspirate(self, *a, **k):
        raise RuntimeError("simulated robot error")


def fake_plr(trash_slot="A3", instruments=(P1000,), head_cls=P.FakeHead, setup_fails=False):
    """Stand-ins for the PyLabRobot names the runner imports. No network anywhere."""
    robots = []
    tip_of = {v["load_name"]: k for k, v in L.TIPS.items()}

    class Robot(P.FakeFlex):
        def __init__(self, host=None, port=31950, deck=None, io=None, command_timeout=30.0,
                     command_poll_interval=0.05, *, serial_port=None):
            self.rec = P.Recorder()
            super().__init__(self.rec)
            self.host, self.deck, self.events = host, deck, []
            self.software_version = self.robot_model = None
            self.left_pipette = self.right_pipette = None
            robots.append(self)

        async def connect(self):
            self.events.append("connect")
            self.software_version, self.robot_model = "8.0.0", "OT-3 Standard"
            if trash_slot:
                self.deck.assign_child_at_slot(P.FakeTrash(), trash_slot)

        async def get_instruments(self):
            self.events.append("get_instruments")
            return tuple(instruments)

        async def setup(self, skip_home=False):
            self.events.append("setup")
            if setup_fails:
                raise RuntimeError("homing failed")
            for i in instruments:
                if i.channels == 8:
                    setattr(self, f"{i.mount}_pipette", head_cls(self.rec, i.maximum_volume))

        async def stop(self):       # PyLabRobot's stop: mounted tips to the trash, home, release
            self.events.append("stop")
            for head in (self.left_pipette, self.right_pipette):
                if head is not None and any(t is not None for t in head.get_mounted_tips()):
                    await head.discard_tips(self.deck.get_trash_area())

        async def disconnect(self):
            self.events.append("disconnect")

    return SimpleNamespace(
        Flex=Robot, FlexHead8=P.FakeHead, FlexDeck=FakeDeck, Mix=P.FakeMix, robots=robots,
        load_ot_tip_rack=lambda ot_name, plr_resource_name, with_tips=True, force_download=False:
            P.FakeRack(plr_resource_name, tip_of[ot_name]),
        set_tip_tracking=lambda enabled: None, set_volume_tracking=lambda enabled: None,
        cor_96_wellplate_360uL_Fb=lambda name, with_lid=False: P.FakePlate(name, "plate96"),
        nest_12_troughplate_15000uL_Vb=lambda name: P.FakePlate(name, "res12"))


def real_run(plan, mode, plr, answers=(), mount=None):
    replies, prompts, said = list(answers), [], []

    def ask(prompt):
        prompts.append(prompt)
        return replies.pop(0) if replies else ""

    rc = asyncio.run(P.run_on_flex(plan, host=NO_ROBOT, mode=mode, mount=mount, plr=plr, ask=ask,
                                   say=said.append))
    return rc, plr.robots[-1], prompts, said


def _sig(calls):
    return [(c.op, c.name, c.target, c.slot, c.wells, c.volume, c.args) for c in calls if c.name != "wait_for_enter"]


@pytest.mark.parametrize("mode", ["practice", "real"])
def test_real_run_drives_the_same_calls_as_the_dry_run(mode):
    plan = plan_for("dye_plate")
    rc, robot, prompts, said = real_run(plan, mode, fake_plr())
    assert rc == 0
    assert said[0].startswith(f"{mode.upper()} run") and "UNTESTED ON HARDWARE" in said[0]
    assert robot.host == NO_ROBOT
    assert robot.events == ["connect", "get_instruments", "setup", "stop"]
    assert _sig(robot.rec.calls) == _sig(P.dry_run(plan, mode))
    assert len(prompts) == 1 and "Press Enter" in prompts[0]     # the one plan pause
    assert said[-1].startswith(f"{mode.upper()} run finished: 12 tip columns")


@pytest.mark.parametrize("trash_slot,why", [("B3", "trash bin is in B3"), (None, "no trash bin"),
                                            ("A1", "already occupied")])
def test_real_run_refuses_a_trash_bin_not_where_the_plan_puts_it(trash_slot, why):
    rc, robot, _, said = real_run(plan_for("dye_plate"), "real", fake_plr(trash_slot=trash_slot))
    assert rc == 2 and robot.events[-1] == "disconnect" and "setup" not in robot.events
    assert any(why in s for s in said)


def test_real_run_refuses_without_the_plan_pipette():
    p50 = Info("left", "pipette", "p50_multi_flex", "p50_multi_v3.5", 8, 1.0, 50.0)
    rc, robot, _, said = real_run(plan_for("dye_plate"), "real", fake_plr(instruments=(p50,)))
    assert rc == 2 and "setup" not in robot.events
    assert any("need one 8-channel 1000 uL pipette" in s for s in said)
    two = (P1000, Info("right", "pipette", "p1000_multi_flex", "p1000_multi_v3.5", 8, 5.0, 1000.0))
    rc, robot, _, said = real_run(plan_for("dye_plate"), "real", fake_plr(instruments=two))
    assert rc == 2 and any("--mount" in s for s in said)
    rc, robot, _, _ = real_run(plan_for("dye_plate"), "real", fake_plr(instruments=two), mount="right")
    assert rc == 0 and robot.right_pipette is not None


def test_practice_error_returns_tips_only_on_the_operator_word():
    plan = plan_for("dye_plate")
    rc, robot, prompts, said = real_run(plan, "practice", fake_plr(head_cls=FailingHead), answers=["return"])
    assert rc == 1 and any(s.startswith("STOPPED at g003") for s in said)
    assert "Type return" in prompts[0] and "column 3 of tips_t200_A1" in prompts[0]
    last = robot.rec.calls[-1]
    assert (last.name, last.target, last.args) == ("drop_tips", "tips_t200_A1", {"column": 2})
    assert robot.events[-2:] == ["stop", "disconnect"]


@pytest.mark.parametrize("mode", ["practice", "real"])
def test_error_without_the_operator_word_moves_nothing(mode):
    rc, robot, prompts, said = real_run(plan_for("dye_plate"), mode, fake_plr(head_cls=FailingHead))
    assert rc == 1 and len(prompts) == 1
    assert robot.rec.calls[-1].name == "pick_up_tips"      # nothing after the failed aspirate
    assert "stop" not in robot.events and robot.events[-1] == "disconnect"
    assert any("without moving" in s for s in said)


def test_real_error_discards_tips_on_the_operator_word():
    rc, robot, prompts, _ = real_run(plan_for("dye_plate"), "real", fake_plr(head_cls=FailingHead),
                                     answers=["discard"])
    assert rc == 1 and "Type discard" in prompts[0]
    assert robot.rec.calls[-1].name == "discard_tips" and robot.events[-2:] == ["stop", "disconnect"]


class CancelledHead(P.FakeHead):
    """Ctrl-C under asyncio.run cancels the main task: the next await raises CancelledError."""

    async def aspirate(self, *a, **k):
        asyncio.current_task().cancel()
        await asyncio.sleep(0)


def test_ctrl_c_mid_run_reaches_the_recovery_prompt_and_moves_nothing_unasked():
    rc, robot, prompts, said = real_run(plan_for("dye_plate"), "practice", fake_plr(head_cls=CancelledHead))
    assert rc == 1 and any(s.startswith("STOPPED at g003: CancelledError") for s in said)
    assert len(prompts) == 1 and "Type return" in prompts[0]
    assert robot.rec.calls[-1].name == "pick_up_tips" and robot.events[-1] == "disconnect"


def test_typing_stop_at_a_pause_ends_the_run_without_moving():
    rc, robot, prompts, said = real_run(plan_for("dye_plate"), "practice", fake_plr(), answers=["stop"])
    assert rc == 1 and len(prompts) == 1
    assert any("stopped by the operator at p013" in s for s in said)
    assert "stop" not in robot.events and robot.events[-1] == "disconnect"


def test_setup_failure_says_no_tips_were_picked_up_and_moves_nothing_more():
    rc, robot, prompts, said = real_run(plan_for("dye_plate"), "real", fake_plr(setup_fails=True))
    assert rc == 1 and prompts == [] and any(s.startswith("STOPPED at setup: RuntimeError: homing failed") for s in said)
    assert any(s.startswith("Setup did not finish, so this runner picked up no tips") for s in said)
    assert robot.events == ["connect", "get_instruments", "setup", "disconnect"]


class SensorlessHead(P.FakeHead):
    """Its tip sensor gives no reading, and the first pickup fails before any tip is on the books."""

    async def has_tip_on_hardware(self):
        return None

    async def pick_up_tips(self, *a, **k):
        raise RuntimeError("simulated pickup error")


def test_an_unread_tip_sensor_is_said_not_taken_as_no_tips():
    rc, robot, prompts, said = real_run(plan_for("dye_plate"), "real", fake_plr(head_cls=SensorlessHead))
    assert rc == 1 and prompts == []
    assert any("No tips on the pipette by PyLabRobot's count (the robot's tip sensor gave no reading)" in s
               for s in said)
    assert "stop" not in robot.events and robot.events[-1] == "disconnect"


@pytest.mark.parametrize("key,mode,host,why", [
    ("dye_deep_well", "real", NO_ROBOT, "no PyLabRobot definition at 7570815 for nest_96_wellplate_2ml_deep"),
    ("dye_plate", "REAL", NO_ROBOT, "the mode must be practice or real, not 'REAL'"),
    ("dye_plate", "real", f"{NO_ROBOT}:31950", "the host has a port"),
    ("dye_plate", "practice", f"http://{NO_ROBOT}", "the host is a URL"),
])
def test_run_on_flex_makes_the_offline_checks_itself(key, mode, host, why):
    # a caller from Python, not the command line: the same refusals, before any robot object exists
    plr, said = fake_plr(), []
    rc = asyncio.run(P.run_on_flex(plan_for(key), host=host, mode=mode, plr=plr, ask=no_import, say=said.append))
    assert rc == 2 and plr.robots == []
    assert any(s.startswith("refusing, nothing moved") and why in s for s in said)


def test_run_on_flex_refuses_a_plan_that_fails_a_blocking_check():
    plan = plan_for("dye_plate")
    plan["checks"] = list(plan.get("checks", [])) + [
        {"name": "well volumes", "ok": False, "level": "fail", "detail": "read_plate A1 holds 400 uL"}]
    plr, said = fake_plr(), []
    rc = asyncio.run(P.run_on_flex(plan, host=NO_ROBOT, mode="real", plr=plr, ask=no_import, say=said.append))
    assert rc == 2 and plr.robots == []
    assert any("blocking plan check failed: well volumes: read_plate A1 holds 400 uL" in s for s in said)


@pytest.mark.parametrize("host", [f"{NO_ROBOT}:31950", "2001:db8::1", f"http://{NO_ROBOT}", f"{NO_ROBOT}/",
                                  "[2001:db8::1]:31950", f" {NO_ROBOT}"])
def test_command_line_refuses_a_host_pylabrobot_cannot_use(monkeypatch, capsys, host):
    monkeypatch.setattr(P, "_import_plr", no_import)
    assert P.main(["--assay", "dye", "--host", host, "--mode", "real", "--go"]) == 2
    assert f"refusing: --host {host!r}: the host" in capsys.readouterr().err


def test_command_line_takes_a_bracketed_ipv6_host(monkeypatch, capsys):
    def missing():
        raise ImportError("No module named 'pylabrobot'")
    monkeypatch.setattr(P, "_import_plr", missing)   # past the host check, the next refusal is the import
    assert P.main(["--assay", "dye", "--host", "[2001:db8::1]", "--mode", "real", "--go"]) == 2
    err = capsys.readouterr().err
    assert "PyLabRobot is not importable" in err and "--host" not in err


# ----------------------------------------------------------------------------- house rules

def test_module_and_tests_are_ascii():
    for path in (pathlib.Path(P.__file__), pathlib.Path(__file__)):
        bad = [i for i, ch in enumerate(path.read_text(encoding="utf-8")) if ord(ch) > 127]
        assert not bad, f"{path.name}: non-ASCII at {bad[:5]}"
    assert "UNTESTED ON HARDWARE" in P.__doc__


# ----------------------------------------------------------------------------- against PyLabRobot's source

needs_plr_src = pytest.mark.skipif(
    not (PLR_SRC / "pylabrobot/opentrons/flex/flex_head.py").is_file(),
    reason="set FLEXBENCH_PLR_SRC to a PyLabRobot checkout (commit 7570815) to compare with its source")


def _tree(rel: str) -> ast.Module:
    return ast.parse((PLR_SRC / rel).read_text(encoding="utf-8"))


def _class_defs(tree: ast.Module, *names: str) -> dict:
    """Methods of the named classes; later classes override earlier ones (FlexHead8 over _FlexHead)."""
    out = {}
    for name in names:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        out.update({f.name: f for f in cls.body if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))})
    return out


def _ast_sig(f) -> tuple:
    a = f.args
    pos = [x.arg for x in a.posonlyargs + a.args]
    return (pos, [ast.literal_eval(d) for d in a.defaults], [x.arg for x in a.kwonlyargs],
            [None if d is None else ast.literal_eval(d) for d in a.kw_defaults],
            isinstance(f, ast.AsyncFunctionDef))


def _py_sig(fn) -> tuple:
    ps = list(inspect.signature(fn).parameters.values())
    pos = [p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    kw = [p for p in ps if p.kind == p.KEYWORD_ONLY]
    return ([p.name for p in pos], [p.default for p in pos if p.default is not p.empty], [p.name for p in kw],
            [None if p.default is p.empty else p.default for p in kw], inspect.iscoroutinefunction(fn))


@needs_plr_src
def test_fake_head_has_flexhead8_signatures():
    plr = _class_defs(_tree("pylabrobot/opentrons/flex/flex_head.py"), "_FlexHead", "FlexHead8")
    for name in HEAD_METHODS:
        assert _py_sig(getattr(P.FakeHead, name)) == _ast_sig(plr[name]), name


@needs_plr_src
def test_flex_lifecycle_and_imports_exist_in_pylabrobot():
    flex = _class_defs(_tree("pylabrobot/opentrons/flex/flex.py"), "Flex")
    for name in ("connect", "setup", "stop", "disconnect", "add_comment", "get_instruments"):
        assert isinstance(flex[name], ast.AsyncFunctionDef), name
    for name in ("software_version", "left_pipette", "right_pipette"):
        assert any(isinstance(d, ast.Name) and d.id == "property" for d in flex[name].decorator_list), name
    init = _ast_sig(flex["__init__"])
    assert init[0][:4] == ["self", "host", "port", "deck"]
    assert _py_sig(fake_plr().Flex.__init__)[0] == init[0] and _py_sig(fake_plr().Flex.__init__)[2] == init[2]

    exported = ast.literal_eval(next(n.value for n in _tree("pylabrobot/opentrons/__init__.py").body
                                     if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "__all__"))
    assert {"Flex", "FlexHead8"} <= set(exported)
    res_ot = (PLR_SRC / "pylabrobot/resources/opentrons/__init__.py").read_text()
    assert "from .flex_deck import FlexDeck" in res_ot and "from .load import load_ot_tip_rack" in res_ot
    res = (PLR_SRC / "pylabrobot/resources/__init__.py").read_text()
    assert all(s in res for s in ("set_tip_tracking", "set_volume_tracking", "from .nest import *",
                                  "from .corning import *"))
    assert "from pylabrobot.lib.liquid_handling.mix import Mix" in \
        (PLR_SRC / "pylabrobot/opentrons/flex/flex_head.py").read_text()

    factories = {f.name: f for rel in ("pylabrobot/resources/nest/plates.py", "pylabrobot/resources/corning/plates.py")
                 for f in _tree(rel).body if isinstance(f, ast.FunctionDef)}
    for spec in P.PLR_LABWARE.values():
        if spec["factory"]:
            assert _ast_sig(factories[spec["factory"]])[0][0] == "name", spec["factory"]
    load = {f.name: f for f in _tree("pylabrobot/resources/opentrons/load.py").body if isinstance(f, ast.FunctionDef)}
    assert _ast_sig(load["load_ot_tip_rack"])[0][:2] == ["ot_name", "plr_resource_name"]
    names = next(ast.literal_eval(n.value) for n in _tree("pylabrobot/opentrons/labware_tests.py").body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TIP_RACK_NAMES")
    assert {t["load_name"] for t in L.TIPS.values()} <= set(names)
    wire = _tree("pylabrobot/opentrons/flex/flex_wire.py")
    slots = next(n.value for n in wire.body if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "MOVABLE_TRASH_SLOTS")
    assert set(ast.literal_eval(slots.args[0])) == set(P.PLR_TRASH_SLOTS)
