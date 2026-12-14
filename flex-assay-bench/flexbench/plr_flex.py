"""Run a plan on an Opentrons Flex through PyLabRobot. UNTESTED ON HARDWARE.

The `plan["ops"]` list that render_flex.py turns into an Opentrons App protocol
is walked here with PyLabRobot's own Flex driver instead: `Flex` over the
robot's HTTP API, the 8-channel head `FlexHead8` and a `FlexDeck` of PyLabRobot
labware models. Written from the PyLabRobot source at commit 7570815 (main,
5 Dec 2026, version 1.0.0b1) and untested on hardware: it has never driven a
robot, and PyLabRobot was not importable where it was written, so only the
recording fake below has run it.

    python -m flexbench.plr_flex --assay dye --dry-run
        walks the plan with a recording fake (PyLabRobot's method and argument
        names, no PyLabRobot import, no robot) and prints the call sequence.
    python -m flexbench.plr_flex --assay dye --host <robot IP> --mode practice --go
        a real run. PRACTICE puts each tip column back in the rack column it
        came from (water only); REAL drops tips in the trash. Both run the same
        steps and hold at each plan pause until Enter is pressed here.

How the plan maps onto PyLabRobot
- Labware: plan labware -> Opentrons load name (labware.LABWARE) -> PyLabRobot
  factory (PLR_LABWARE), placed at the slots in plan["deck"]. Tip racks are the
  Opentrons definitions, loaded with `load_ot_tip_rack`. A labware with no
  PyLabRobot definition at that commit makes a real run refuse before
  PyLabRobot is imported, and the message names it.
- Heights: PyLabRobot's `liquid_height` is mm above the cavity floor, the same
  reference as the App's `well.bottom(z)`. Aspirates use the plan's asp_z
  (1.0 mm), dispenses its disp_z and mixes asp_z, as the App protocol does.
- Flow rates: `flow_rate=` in uL/s on every aspirate and dispense (labware.FLOW).
- Push-out: FlexHead8.dispense has no push-out argument, so the robot applies
  its own default for the pipette and tip (ROBOT_PUSH_OUT_UL). For both dye
  plans that is 5 uL, the plan's own value on every stroke; push_out_gaps()
  lists the strokes where they differ (the plan gives 0.5 to 5 uL; the robot
  gives 7 uL on the p1000 with 50 uL tips, 20 uL with 1000 uL tips, and 2 uL
  on the p50, 7 uL in its low-volume mode).
- mix_after: `head.mix(wells, volume, repetitions, liquid_height=asp_z,
  aspirate_flow_rate=..., dispense_flow_rate=...)` after the dispense: zero
  push-out between strokes and the robot default on the last, as the App's mix.
- mix_before (cell troughs only): `pre_mix=Mix(volume, repetitions, flow_rate)`
  on the aspirate, at the aspirate height. PyLabRobot mixes with one flow rate
  for both strokes (the plan's aspirate rate; every current mix_before uses the
  "cells" rates, 40 uL/s both ways) and zero push-out on every mixing stroke,
  where the App's mix pushes out the robot default on its last stroke.
- Troughs: a 12-well reservoir column is one cavity; `aspirate_container` and
  `dispense_container` centre the 8 nozzles in it, as the App does.
- Tips: one full column per group, `rack.column(c)`, from column 1 of each rack
  onward in plan["tip_racks"] order, as the App protocol takes them. A p50 gets
  `configure_for_volume` (the group's smallest volume, at most 5 uL) before the
  pickup, as the App protocol does; below 5 uL that is its low-volume mode.
- Tracking: tip and volume tracking are on, as in PyLabRobot's own example,
  seeded with the plan's loads, so PyLabRobot refuses a draw from a well it
  believes is too empty. The dry run's fake keeps the same books.

Not the same as the App protocol
- No Labware Position Check: PyLabRobot moves to coordinates from its own
  labware models, so no LPC offsets apply. At 1.0 mm off the bottom a
  calibration or model error lands on the plate. Practice with water first.
- PyLabRobot's Corning 96 model is cat. 3603; its A1 centre and well bottom are
  within 0.1 mm of the Opentrons definition, which lists other catalog numbers.
- `load_ot_tip_rack` downloads each tip-rack JSON from GitHub on first use and
  caches it in /tmp, so the first real run needs internet access.
- PyLabRobot lifts to its travel height after every operation, so a run is
  slower than the timing model says.
- Pauses are held on this computer (Enter), not on the robot. To end the run at
  a pause, type stop and Enter; Ctrl-C there takes effect only after Enter.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace

from . import labware as L
from .design import Config, build
from .render_flex import ROLE_SLOT

PLR_COMMIT = "7570815"    # PyLabRobot main, 5 Dec 2026
PLR_VERSION = "1.0.0b1"

# Opentrons load name -> PyLabRobot model at PLR_COMMIT. "factory" None = no definition.
# Positions compared with the opentrons 10.1.0 definitions (A1 centre x, y and well bottom z, mm).
PLR_LABWARE = {
    "corning_96_wellplate_360ul_flat": {
        "factory": "cor_96_wellplate_360uL_Fb", "well_max_ul": 360.0,
        "note": "PyLabRobot models Corning 3603 (the Opentrons definition lists 3917 and others "
                "but not 3603); A1 x 14.30 vs 14.37, y 74.20 vs 74.24, bottom 3.53 vs 3.55 mm"},
    "nest_12_reservoir_15ml": {
        "factory": "nest_12_troughplate_15000uL_Vb", "well_max_ul": 15676.1,
        "note": "same product, NEST 360102; trough centre x 14.38, y 42.74 and bottom 4.55 mm "
                "in both"},
    "nest_96_wellplate_2ml_deep": {
        "factory": None,
        "note": "PyLabRobot's NEST_96_wellplate_2200uL_Ub is NEST 503062 (2.2 mL U-bottom), not the "
                "NEST 503001 2 mL plate the Opentrons definition describes, so it is not substituted"},
    "nest_96_wellplate_100ul_pcr_full_skirt": {"factory": None, "note": ""},
    "corning_384_wellplate_112ul_flat": {"factory": None, "note": ""},
}
PLR_TIP_LOADER = "load_ot_tip_rack"   # every Flex tip rack, by its Opentrons load name

# PyLabRobot reads the trash position from the robot's deck configuration and only
# accepts a movable bin in these cutouts (flex_wire.MOVABLE_TRASH_SLOTS).
PLR_TRASH_SLOTS = ("A1", "B1", "C1", "D1", "A3", "B3", "C3", "D3")

# Push-out (uL) the robot applies when a dispense names none, which is every PyLabRobot
# dispense: opentrons_shared_data 10.1.0, eight-channel pipettes, generation 3 models.
ROBOT_PUSH_OUT_UL = {
    "p1000": {"t50": 7.0, "t200": 5.0, "t1000": 20.0},
    "p50": {"t50": 2.0},
    "p50 low-volume": {"t50": 7.0},
}

RESOURCE_NAME = {"res12": "reservoir", "deep96": "dilution_plate", "pcr96": "source_plate",
                 "plate96": "assay_plate", "plate384": "assay_plate", "plate96s": "standards_plate"}
MODE_TEXT = {"practice": "PRACTICE run (water only; each tip column goes back to its own rack column)",
             "real": "REAL run (tips go to the trash)"}


class FakeError(RuntimeError):
    """Something PyLabRobot would refuse: no tip, too little liquid, an overfull well."""


class RunRefused(RuntimeError):
    """A check before any motion failed."""


class RunStopped(RuntimeError):
    """The operator typed stop at a pause."""


# ----------------------------------------------------------------------------- plan helpers

def groups(plan: dict) -> list[dict]:
    return [op for op in plan["ops"] if op["op"] == "group"]


def deck_role(plan: dict, lw: str) -> str:
    return "read" if plan["assay"] == "dye" and lw == "plate96" else ROLE_SLOT[lw]


def slot_for(plan: dict, lw: str) -> str:
    role = deck_role(plan, lw)
    if role not in plan["deck"]:
        raise ValueError(f"plan['deck'] has no slot for {lw} (role {role!r})")
    return plan["deck"][role]


def resource_name(plan: dict, lw: str) -> str:
    return "read_plate" if deck_role(plan, lw) == "read" else RESOURCE_NAME[lw]


def rack_name(rack: dict, i: int) -> str:
    return f"tips_{rack['tips']}_{rack['slot'] or i}"


def labware_keys(plan: dict) -> list[str]:
    """Plan labware the steps touch, in slot order."""
    keys = {tr[s]["lw"] for op in groups(plan) for tr in op["transfers"] for s in ("src", "dst")}
    return sorted(keys, key=lambda lw: (slot_for(plan, lw), lw))


def missing_labware(plan: dict) -> list[tuple[str, str]]:
    """(plan labware, Opentrons load name) for labware PyLabRobot has no definition of."""
    out = []
    for lw in labware_keys(plan):
        load = L.LABWARE[lw]["load_name"]
        if not PLR_LABWARE.get(load, {}).get("factory"):
            out.append((lw, load))
    return out


def tip_schedule(plan: dict) -> dict:
    """Group id -> (tip type, rack index, column from 0): column 1 of each rack onward."""
    used, out = Counter(), {}
    for op in groups(plan):
        k = used[op["tips"]]
        out[op["id"]] = (op["tips"], k // 12, k % 12)
        used[op["tips"]] += 1
    return out


def configured_volume(plan: dict, op: dict) -> float | None:
    """Volume the p50 is configured for before this group's pickup (None for the p1000)."""
    if plan["pipette"] != "p50":
        return None
    return min(min(tr["vol"] for tr in op["transfers"]), 5.0)


def robot_push_out(pipette: str, tips: str, low_volume: bool = False) -> float | None:
    return ROBOT_PUSH_OUT_UL.get(pipette + (" low-volume" if low_volume else ""), {}).get(tips)


def push_out_gaps(plan: dict) -> list[dict]:
    """Strokes where the robot's default push-out (what PyLabRobot leaves) is not the plan's."""
    out = []
    for op in groups(plan):
        want = configured_volume(plan, op)
        robot = robot_push_out(plan["pipette"], op["tips"], want is not None and want < 5.0)
        for i, tr in enumerate(op["transfers"]):
            if robot is None or abs(robot - tr["push_out"]) > 1e-9:
                out.append({"op": op["id"], "i": i, "vol": tr["vol"], "plan_uL": tr["push_out"],
                            "robot_uL": robot})
    return out


def preflight(plan: dict) -> list[str]:
    """Reasons a real run must not start (empty = none). Needs no PyLabRobot."""
    out = [f"blocking plan check failed: {c['name']}: {c['detail']}" for c in plan.get("checks", [])
           if not c["ok"] and c.get("level", "fail") == "fail"]
    for lw, load in missing_labware(plan):
        note = PLR_LABWARE.get(load, {"note": "not in PLR_LABWARE"})["note"]
        out.append(f"no PyLabRobot definition at {PLR_COMMIT} for {load} "
                   f"({resource_name(plan, lw)}, slot {slot_for(plan, lw)})" + (f": {note}" if note else ""))
    trough_mix = sorted({op["id"] for op in groups(plan) for tr in op["transfers"]
                         if tr["mix_after"] and tr["dst"]["lw"] == "res12"})
    if trough_mix:
        out.append("FlexHead8.mix takes plate wells, not a trough: mix_after into the reservoir in "
                   + ", ".join(trough_mix))
    trash = plan["deck"]["trash"]
    if trash not in PLR_TRASH_SLOTS:
        out.append(f"trash slot {trash} is not one PyLabRobot accepts ({', '.join(PLR_TRASH_SLOTS)})")
    taken = [slot_for(plan, lw) for lw in labware_keys(plan)] + [r["slot"] for r in plan["tip_racks"]]
    if trash in taken:
        out.append(f"the trash slot {trash} also holds labware")
    if any(not r["slot"] for r in plan["tip_racks"]):
        out.append("a tip rack has no deck slot")
    return out


async def offline_problems(plan: dict, mode: str) -> list[str]:
    """preflight, then the recording fake's walk of the plan: every reason a real run must not
    start that shows without a robot (empty = none)."""
    problems = preflight(plan)
    if not problems:
        try:
            await dry_walk(plan, mode)
        except (FakeError, RunRefused) as e:
            problems.append(f"the dry run stops where PyLabRobot would refuse: {e}")
    return problems


def host_problem(host: str | None) -> str | None:
    """Why PyLabRobot's Flex(host=...) cannot use this host (None when it can): PyLabRobot builds
    http://<host>:31950 itself, so the host carries no scheme, path or port, and IPv6 needs brackets."""
    if not host or any(ch.isspace() for ch in host):
        return "the host is empty or has spaces in it"
    if "://" in host or "/" in host:
        return "the host is a URL: give the robot's IP address or hostname alone"
    if (host.startswith("[") and not host.endswith("]")) or (not host.startswith("[") and ":" in host):
        return ("the host has a port, or is an IPv6 address without [brackets]: give the IP address or "
                "hostname alone (PyLabRobot adds port 31950)")
    return None


def plan_counts(plan: dict, mode: str) -> dict:
    """Calls the plan implies: per group one pickup and one drop, per transfer one aspirate and
    one dispense, one mix per mix_after, one pre_mix per mix_before, one comment per op."""
    gs = groups(plan)
    trs = [tr for op in gs for tr in op["transfers"]]
    return {"pick_up_tips": len(gs), "aspirate": len(trs), "dispense": len(trs),
            "mix": sum(1 for tr in trs if tr["mix_after"]),
            "pre_mix": sum(1 for tr in trs if tr["mix_before"]),
            "drop_tips": len(gs) if mode == "practice" else 0,
            "discard_tips": len(gs) if mode == "real" else 0,
            "add_comment": len(plan["ops"]), "wait_for_enter": len(plan["ops"]) - len(gs)}


# ----------------------------------------------------------------------------- the executor

@dataclass
class Bench:
    """The executor's deck: plan labware -> resource, tip type -> racks, and the trash."""
    labware: dict
    racks: dict
    trash: object = None


def _column_wells(bench: Bench, loc: dict) -> list:
    """The 8 wells the nozzles reach at loc, rearmost first (plate.column(c) on a 96 plate)."""
    plate = bench.labware[loc["lw"]]
    return [plate.get_item(L.well_name(loc["lw"], ch, loc["col"], loc["off"])) for ch in range(8)]


def _trough(bench: Bench, loc: dict):
    return bench.labware["res12"].get_item(L.target_well("res12", loc["col"], loc["off"]))


async def _transfer(head, bench: Bench, op: dict, tr: dict, mix_cls) -> None:
    fl = L.FLOW[tr["flow"] or op["tips"]]
    pre = None
    if tr["mix_before"]:
        reps, vol = tr["mix_before"]
        pre = mix_cls(volume=float(vol), repetitions=int(reps), flow_rate=fl["aspirate"])
    if tr["src"]["lw"] == "res12":
        await head.aspirate_container(_trough(bench, tr["src"]), tr["vol"], flow_rate=fl["aspirate"],
                                      liquid_height=tr["asp_z"], pre_mix=pre)
    else:
        await head.aspirate(_column_wells(bench, tr["src"]), tr["vol"], flow_rate=fl["aspirate"],
                            liquid_height=tr["asp_z"], pre_mix=pre)
    if tr["dst"]["lw"] == "res12":
        if tr["mix_after"]:
            raise ValueError(f"{op['id']}: FlexHead8.mix cannot mix in a trough")
        await head.dispense_container(_trough(bench, tr["dst"]), tr["vol"], flow_rate=fl["dispense"],
                                      liquid_height=tr["disp_z"])
        return
    wells = _column_wells(bench, tr["dst"])
    await head.dispense(wells, tr["vol"], flow_rate=fl["dispense"], liquid_height=tr["disp_z"])
    if tr["mix_after"]:
        reps, vol = tr["mix_after"]
        await head.mix(wells, float(vol), int(reps), liquid_height=tr["asp_z"],
                       aspirate_flow_rate=fl["aspirate"], dispense_flow_rate=fl["dispense"])


async def run_plan(plan: dict, flex, head, bench: Bench, *, mode: str, mix_cls, wait,
                   state: dict | None = None, say=None) -> int:
    """Walk plan["ops"] with PyLabRobot-shaped objects (PyLabRobot's own or the fake).

    Group: comment "gNNN step: note" (the App protocol's format, which ingest splits
    the run log by), configure_for_volume on a p50, pick up one tip column, the
    transfers, then the tips back to that rack column (practice) or into the trash
    (real). Pause: comment, then `await wait(op)`. Returns the groups run.
    """
    if mode not in MODE_TEXT:
        raise ValueError(f"mode must be practice or real, got {mode!r}")
    state = {} if state is None else state
    tips = tip_schedule(plan)
    configured = None
    n = 0
    for op in plan["ops"]:
        state["op"] = op["id"]
        if op["op"] == "pause":
            await flex.add_comment(f"{op['id']} {op['step']}: pause: {op['text']}")
            await wait(op)
            continue
        note = f"{op['id']} {op['step']}: {op.get('note', '')}"
        if say:
            say(note)
        await flex.add_comment(note)
        want = configured_volume(plan, op)
        if want is not None and want != configured:
            await head.configure_for_volume(want)
            configured = want
        t, r, c = tips[op["id"]]
        if r >= len(bench.racks.get(t, [])):
            raise RunRefused(f"{op['id']}: no {t} tip rack left on the deck")
        rack = bench.racks[t][r]
        await head.pick_up_tips(rack.column(c))
        state["tips"] = (rack, c)
        for tr in op["transfers"]:
            await _transfer(head, bench, op, tr, mix_cls)
        if mode == "practice":
            await head.drop_tips(rack, column=c)
        else:
            await head.discard_tips(bench.trash)
        state.pop("tips", None)
        n += 1
    return n


def seed_volumes(plan: dict, bench: Bench) -> None:
    """Starting volumes the operator loads (the plan's loads, dead volume included)."""
    for w, v in plan.get("reservoir_load_uL", {}).items():
        bench.labware["res12"].get_item(w).tracker.set_volume(v)
    for w, v in plan.get("source_load_uL", {}).items():
        bench.labware["pcr96"].get_item(w).tracker.set_volume(v)
    if plan.get("standards_load_uL") and "deep96" in bench.labware:
        for r in range(8):
            bench.labware["deep96"].get_item(f"{L.ROWS[r]}12").tracker.set_volume(plan["standards_load_uL"])


# ----------------------------------------------------------------------------- recording fake

@dataclass
class Call:
    """One recorded call. `name` is the PyLabRobot method; wait_for_enter is this runner's pause."""
    op: str
    name: str
    target: str = ""
    slot: str = ""
    wells: tuple = ()
    volume: float | None = None
    args: dict = field(default_factory=dict)

    def line(self) -> str:
        if self.name == "add_comment":
            return f"flex.add_comment({self.args['message']!r})"
        if self.name == "wait_for_enter":
            return f"(this computer) wait for Enter: {self.args['text']}"
        if self.name == "pick_up_tips":
            return f"head.pick_up_tips({self.target}.column({self.args['column']}))"
        what = self.target
        if self.wells:
            what += f"[{self.wells[0]}]" if len(self.wells) == 1 else f"[{self.wells[0]}..{self.wells[-1]}]"
        parts = [what] if what else []
        if self.volume is not None:
            parts.append(f"{self.volume:g}")
        parts += [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v!r}" for k, v in self.args.items()]
        return f"head.{self.name}({', '.join(parts)})"


class Recorder:
    """The call list the fake Flex and head share; `op` tags calls with the plan op."""

    def __init__(self):
        self.calls: list[Call] = []
        self.op = ""

    def add(self, name: str, **kw) -> None:
        self.calls.append(Call(self.op, name, **kw))


@dataclass(frozen=True)
class FakeMix:
    """Stands in for pylabrobot.lib.liquid_handling.mix.Mix."""
    volume: float
    repetitions: int
    flow_rate: float

    def __repr__(self) -> str:
        return f"Mix(volume={self.volume:g}, repetitions={self.repetitions}, flow_rate={self.flow_rate:g})"


class FakeTracker:
    """PyLabRobot VolumeTracker checks: never draw more than is there, never overfill (1e-6 uL slack)."""

    def __init__(self, thing: str, max_volume: float):
        self.thing, self.max_volume, self.volume = thing, max_volume, 0.0

    def set_volume(self, volume: float) -> None:
        self.volume = float(volume)

    def get_used_volume(self) -> float:
        return self.volume

    def check_remove(self, volume: float) -> None:
        if volume - self.volume > 1e-6:
            raise FakeError(f"{self.thing}: draws {volume:g} uL but holds {self.volume:g} uL")

    def check_add(self, volume: float) -> None:
        if volume - (self.max_volume - self.volume) > 1e-6:
            raise FakeError(f"{self.thing}: {self.volume + volume:g} uL is over its {self.max_volume:g} uL")


class FakeWell:
    def __init__(self, parent: "FakePlate", name: str, max_volume: float, size_y: float):
        self.parent, self.name, self.size_y = parent, name, size_y
        self.tracker = FakeTracker(f"{parent.name}[{name}]", max_volume)


class FakePlate:
    """A plate or reservoir: `get_item("A1")` and `column(c)` from 0, as PyLabRobot."""

    def __init__(self, name: str, lw: str, slot: str = ""):
        g = L.LABWARE[lw]
        self.name, self.lw, self.slot = name, lw, slot
        self.num_items_y, self.num_items_x = g["rows"], g["cols"]
        cap = PLR_LABWARE.get(g["load_name"], {}).get("well_max_ul") or g["max_ul"]
        size_y = 71.2 if lw == "res12" else 8.2
        self._wells = {f"{L.ROWS[r]}{c + 1}": FakeWell(self, f"{L.ROWS[r]}{c + 1}", cap, size_y)
                       for c in range(g["cols"]) for r in range(g["rows"])}

    def get_item(self, name: str) -> FakeWell:
        return self._wells[name]

    def column(self, c: int) -> list:
        return [self._wells[f"{L.ROWS[r]}{c + 1}"] for r in range(self.num_items_y)]


@dataclass(frozen=True)
class FakeTipSpot:
    rack: "FakeRack"
    column: int
    row: int


class FakeRack:
    """A full Flex tip rack; `column(c)` gives the 8 tip spots of column c (from 0)."""

    def __init__(self, name: str, tips: str, slot: str = ""):
        self.name, self.tips, self.slot = name, tips, slot
        self.max_volume = L.TIPS[tips]["max_ul"]
        self.full = [True] * 12

    def column(self, c: int) -> list:
        return [FakeTipSpot(self, c, r) for r in range(8)]


class FakeTrash:
    def __init__(self, slot: str = "", name: str = "trash"):
        self.name, self.slot = name, slot


def _totals(trackers: list, volume: float) -> dict:
    """A tracker repeated once per nozzle (a trough) gives up its volume once per nozzle."""
    out: dict = {}
    for t in trackers:
        out[t] = out.get(t, 0.0) + volume
    return out


class FakeHead:
    """Records FlexHead8 calls (same names, arguments and defaults) and keeps PyLabRobot's
    books: tips per rack column, liquid per well and in the tips."""
    channels = 8

    def __init__(self, rec: Recorder, max_volume: float):
        self._rec, self.max_volume = rec, max_volume
        self._tip = None        # (rack, column) of the mounted column
        self._tip_ul = 0.0      # liquid in each tip

    def _need_tips(self) -> None:
        if self._tip is None:
            raise FakeError("no tips on the pipette")

    def _capacity(self) -> float:
        return min(self._tip[0].max_volume, self.max_volume)

    @staticmethod
    def _plain(**kw) -> None:
        used = [k for k, v in kw.items() if v is not None]
        if used:
            raise NotImplementedError(f"the fake does not model {', '.join(used)}")

    @staticmethod
    def _nozzle_column(wells) -> list:
        if not isinstance(wells, (list, tuple)):
            raise FakeError("FlexHead8 on one Well drives a single nozzle; a trough needs the *_container call")
        wells = list(wells)
        plate = wells[0].parent if wells else None
        if len(wells) != 8 or any(w.parent is not plate for w in wells):
            raise FakeError("an 8-channel column op needs the 8 wells under the nozzles, one plate")
        cols = {w.name[1:] for w in wells}
        rows = [L.ROWS.index(w.name[0]) for w in wells]
        steps = {b - a for a, b in zip(rows, rows[1:])}
        if len(cols) != 1 or len(steps) != 1 or steps.pop() not in (1, 2):
            raise FakeError(f"wells {[w.name for w in wells]} are not under the 8 nozzles")
        return wells

    def _check_mix(self, volume: float, trackers: list) -> None:
        if self._tip_ul + volume - self._capacity() > 1e-6:
            raise FakeError("Mix volume exceeds pipette or tip capacity")
        for t, v in _totals(trackers, volume).items():
            t.check_remove(v)

    def _draw(self, trackers: list, volume: float) -> None:
        totals = _totals(trackers, volume)
        for t, v in totals.items():
            t.check_remove(v)
        if self._tip_ul + volume - self._capacity() > 1e-6:
            raise FakeError(f"the tips would hold {self._tip_ul + volume:g} uL, over {self._capacity():g} uL")
        for t, v in totals.items():
            t.volume -= v
        self._tip_ul += volume

    def _expel(self, trackers: list, volume: float) -> None:
        if volume - self._tip_ul > 1e-6:
            raise FakeError(f"the tips hold {self._tip_ul:g} uL, cannot dispense {volume:g} uL")
        totals = _totals(trackers, volume)
        for t, v in totals.items():
            t.check_add(v)
        for t, v in totals.items():
            t.volume += v
        self._tip_ul -= volume

    def get_mounted_tips(self) -> list:
        return [None] * 8 if self._tip is None else [self._tip] * 8

    async def has_tip_on_hardware(self) -> bool | None:
        return self._tip is not None

    async def configure_for_volume(self, volume: float) -> None:
        if self._tip is not None:
            raise FakeError("the robot refuses a volume-mode change while a tip is attached")
        self._rec.add("configure_for_volume", volume=volume)

    async def pick_up_tips(self, target, *, column=None, use_channels=None, offset=None,
                           primary_nozzle=None) -> None:
        self._plain(use_channels=use_channels, offset=offset, primary_nozzle=primary_nozzle)
        spots = target.column(column) if column is not None else list(target)
        if len(spots) != 8 or len({(id(s.rack), s.column) for s in spots}) != 1:
            raise NotImplementedError("the fake picks up one full rack column")
        rack, c = spots[0].rack, spots[0].column
        if self._tip is not None:
            raise FakeError("tips are already on the pipette")
        if not rack.full[c]:
            raise FakeError(f"{rack.name} column {c} has no tips")
        rack.full[c] = False
        self._tip, self._tip_ul = (rack, c), 0.0
        self._rec.add("pick_up_tips", target=rack.name, slot=rack.slot, args={"column": c})

    async def drop_tips(self, target, column=None) -> None:
        if isinstance(target, FakeTrash):
            await self.discard_tips(target)
            return
        if column is None:
            raise ValueError("column is required when dropping tips to a TipRack.")
        self._need_tips()
        if target.full[column]:
            raise FakeError(f"{target.name} column {column} still holds tips")
        target.full[column] = True
        self._tip, self._tip_ul = None, 0.0
        self._rec.add("drop_tips", target=target.name, slot=target.slot, args={"column": column})

    async def discard_tips(self, trash) -> None:
        self._need_tips()
        self._tip, self._tip_ul = None, 0.0
        self._rec.add("discard_tips", target=trash.name, slot=trash.slot)

    async def aspirate(self, target, volume, *, column=None, use_channels=None, flow_rate=None,
                       offset=None, liquid_height=None, pre_mix=None) -> None:
        self._plain(column=column, use_channels=use_channels, offset=offset)
        wells = self._nozzle_column(target)
        self._need_tips()
        trackers = [w.tracker for w in wells]
        if pre_mix is not None:
            self._check_mix(pre_mix.volume, trackers)
        self._draw(trackers, volume)
        self._record("aspirate", wells, volume, flow_rate=flow_rate, liquid_height=liquid_height,
                     pre_mix=pre_mix)

    async def aspirate_container(self, container, volume, flow_rate=None, offset=None,
                                 liquid_height=None, pre_mix=None) -> None:
        self._plain(offset=offset)
        self._need_tips()
        self._fits(container)
        if pre_mix is not None:
            self._check_mix(pre_mix.volume, [container.tracker] * 8)
        self._draw([container.tracker] * 8, volume)
        self._record("aspirate_container", [container], volume, flow_rate=flow_rate,
                     liquid_height=liquid_height, pre_mix=pre_mix)

    async def dispense(self, target, volume, *, column=None, use_channels=None, flow_rate=None,
                       offset=None, liquid_height=None, post_mix=None) -> None:
        self._plain(column=column, use_channels=use_channels, offset=offset, post_mix=post_mix)
        wells = self._nozzle_column(target)
        self._need_tips()
        self._expel([w.tracker for w in wells], volume)
        self._record("dispense", wells, volume, flow_rate=flow_rate, liquid_height=liquid_height)

    async def dispense_container(self, container, volume, flow_rate=None, offset=None,
                                 liquid_height=None, post_mix=None) -> None:
        self._plain(offset=offset, post_mix=post_mix)
        self._need_tips()
        self._fits(container)
        self._expel([container.tracker] * 8, volume)
        self._record("dispense_container", [container], volume, flow_rate=flow_rate,
                     liquid_height=liquid_height)

    async def mix(self, target, volume, repetitions=1, *, column=None, use_channels=None,
                  liquid_height=None, offset=None, aspirate_flow_rate=None, dispense_flow_rate=None,
                  final_push_out=None) -> None:
        self._plain(column=column, use_channels=use_channels, offset=offset, final_push_out=final_push_out)
        if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        if not volume > 0:
            raise ValueError("volume must be finite and positive")
        self._need_tips()
        if self._tip_ul > 0:
            raise FakeError("Mixing requires empty tips")
        wells = self._nozzle_column(target)
        self._check_mix(volume, [w.tracker for w in wells])
        self._record("mix", wells, volume, repetitions=repetitions, liquid_height=liquid_height,
                     aspirate_flow_rate=aspirate_flow_rate, dispense_flow_rate=dispense_flow_rate)

    @staticmethod
    def _fits(container) -> None:
        if container.size_y < 63.0:   # PyLabRobot's 8-nozzle span check
            raise FakeError(f"the 8 nozzles (63 mm) do not fit in {container.parent.name}[{container.name}]")

    def _record(self, name: str, wells: list, volume: float, **kw) -> None:
        plate = wells[0].parent
        args = {k: v for k, v in kw.items() if v is not None}
        self._rec.add(name, target=plate.name, slot=plate.slot, wells=tuple(w.name for w in wells),
                      volume=volume, args=args)


class FakeFlex:
    """Records Flex.add_comment; the comment's first word (the op id) tags the calls after it."""

    def __init__(self, rec: Recorder):
        self._rec = rec

    async def add_comment(self, message: str) -> None:
        self._rec.op = message.split(" ", 1)[0]
        self._rec.add("add_comment", args={"message": message})


def fake_bench(plan: dict) -> Bench:
    labware = {lw: FakePlate(resource_name(plan, lw), lw, slot_for(plan, lw)) for lw in labware_keys(plan)}
    racks: dict = {}
    for i, r in enumerate(plan["tip_racks"]):
        racks.setdefault(r["tips"], []).append(FakeRack(rack_name(r, i), r["tips"], r["slot"] or ""))
    return Bench(labware, racks, FakeTrash(plan["deck"]["trash"]))


async def dry_walk(plan: dict, mode: str = "real") -> list[Call]:
    """dry_run for code already inside an event loop."""
    rec = Recorder()
    bench = fake_bench(plan)
    seed_volumes(plan, bench)
    head = FakeHead(rec, L.PIPETTES[plan["pipette"]]["max_ul"])

    async def wait(op: dict) -> None:
        rec.add("wait_for_enter", args={"text": op["text"]})

    await run_plan(plan, FakeFlex(rec), head, bench, mode=mode, mix_cls=FakeMix, wait=wait)
    return rec.calls


def dry_run(plan: dict, mode: str = "real") -> list[Call]:
    """Walk the plan with the recording fake. What PyLabRobot would refuse raises FakeError."""
    return asyncio.run(dry_walk(plan, mode))


def call_counts(calls: list[Call]) -> dict:
    c = Counter(call.name for call in calls)
    return {"pick_up_tips": c["pick_up_tips"], "aspirate": c["aspirate"] + c["aspirate_container"],
            "dispense": c["dispense"] + c["dispense_container"], "mix": c["mix"],
            "pre_mix": sum(1 for call in calls if "pre_mix" in call.args),
            "drop_tips": c["drop_tips"], "discard_tips": c["discard_tips"],
            "add_comment": c["add_comment"], "wait_for_enter": c["wait_for_enter"]}


# ----------------------------------------------------------------------------- real run

def _import_plr() -> SimpleNamespace:
    """Import PyLabRobot; only a real run does. Raises ImportError when it is missing."""
    from pylabrobot.lib.liquid_handling.mix import Mix
    from pylabrobot.opentrons import Flex, FlexHead8
    from pylabrobot.resources import (cor_96_wellplate_360uL_Fb, nest_12_troughplate_15000uL_Vb,
                                      set_tip_tracking, set_volume_tracking)
    from pylabrobot.resources.opentrons import FlexDeck, load_ot_tip_rack
    return SimpleNamespace(Flex=Flex, FlexHead8=FlexHead8, FlexDeck=FlexDeck, Mix=Mix,
                           load_ot_tip_rack=load_ot_tip_rack, set_tip_tracking=set_tip_tracking,
                           set_volume_tracking=set_volume_tracking,
                           cor_96_wellplate_360uL_Fb=cor_96_wellplate_360uL_Fb,
                           nest_12_troughplate_15000uL_Vb=nest_12_troughplate_15000uL_Vb)


def plr_bench(plan: dict, plr) -> tuple[Bench, object]:
    """A FlexDeck with the plan's labware and tip racks at the plan's slots."""
    gone = missing_labware(plan)
    if gone:
        raise RunRefused("no PyLabRobot definition for " + ", ".join(load for _, load in gone))
    deck = plr.FlexDeck()
    labware = {}
    for lw in labware_keys(plan):
        factory = getattr(plr, PLR_LABWARE[L.LABWARE[lw]["load_name"]]["factory"])
        labware[lw] = factory(name=resource_name(plan, lw))
        deck.assign_child_at_slot(labware[lw], slot_for(plan, lw))
    racks: dict = {}
    for i, r in enumerate(plan["tip_racks"]):
        rack = plr.load_ot_tip_rack(ot_name=r["load_name"], plr_resource_name=rack_name(r, i))
        deck.assign_child_at_slot(rack, r["slot"])
        racks.setdefault(r["tips"], []).append(rack)
    return Bench(labware, racks), deck


def _robot_trash(plan: dict, flex):
    """The trash PyLabRobot placed at connect, from the robot's deck configuration."""
    want = plan["deck"]["trash"]
    try:
        trash = flex.deck.get_trash_area()
    except ValueError:
        raise RunRefused(f"the robot's deck configuration has no trash bin; the plan wants it in {want}")
    slot = flex.deck.get_slot(trash)
    if slot != want:
        raise RunRefused(f"the robot's trash bin is in {slot}; the plan wants it in {want}")
    return trash


def _pick_mount(plan: dict, instruments, mount: str | None = None) -> str:
    """The mount of the one 8-channel pipette the plan needs, read before anything moves."""
    want = L.PIPETTES[plan["pipette"]]["max_ul"]
    pips = [i for i in instruments if i.instrument_type == "pipette"]
    fits = [i.mount for i in pips if i.channels == 8 and i.maximum_volume is not None
            and abs(i.maximum_volume - want) < 1e-6 and (mount is None or i.mount == mount)]
    if len(fits) != 1:
        seen = ", ".join(f"{i.mount}: {i.name}, {i.channels} channels, {i.maximum_volume or 0:g} uL"
                         for i in pips) or "no pipettes"
        need = f"one 8-channel {want:g} uL pipette" + (f" on the {mount} mount" if mount else "")
        raise RunRefused(f"need {need}; the robot reports {seen}" + ("; pass --mount" if len(fits) > 1 else ""))
    return fits[0]


def _hold(ask, say):
    async def wait(op: dict) -> None:
        mins = f", {op['minutes']:g} min" if op.get("minutes") else ""
        say(f"PAUSE {op['id']} ({op['step']}{mins}): {op['text']}")
        if ask("Press Enter to go on, or type stop and Enter to end the run here: ").strip().lower() == "stop":
            raise RunStopped(f"stopped by the operator at {op['id']}")
    return wait


def _handled(e: BaseException) -> None:
    """Ctrl-C reaches the run as CancelledError; once it is handled here, clear the request
    so the clean-up commands' own timeouts still work."""
    task = asyncio.current_task()
    if isinstance(e, asyncio.CancelledError) and task is not None and hasattr(task, "uncancel"):
        task.uncancel()


async def _disconnect(flex, say) -> None:
    try:
        await flex.disconnect()
    except BaseException as e:   # noqa: BLE001 (report, never mask the first error)
        say(f"disconnect failed: {type(e).__name__}: {e}")


async def _recover(flex, head, mode: str, state: dict, ask, say) -> None:
    """After an error or a stop: say what is on the pipette; move only on the operator's word."""
    try:
        if head is None:
            say("Setup did not finish, so this runner picked up no tips. Releasing the robot without moving it.")
            return
        sensed = True if any(t is not None for t in head.get_mounted_tips()) else await head.has_tip_on_hardware()
        if not sensed:
            unsure = " by PyLabRobot's count (the robot's tip sensor gave no reading)" if sensed is None else ""
            say(f"No tips on the pipette{unsure}. Releasing the robot without moving it.")
            return
        src = state.get("tips")
        where = f"column {src[1] + 1} of {src[0].name}" if src else "an unknown rack column"
        if mode == "practice" and src:
            word, action = "return", f"put them back in {where}"
        elif mode == "real":
            word, action = "discard", "drop them in the trash and home (PyLabRobot's stop)"
        else:
            say(f"Tips from {where} are on the pipette: take them off with the touchscreen or by hand.")
            return
        try:
            reply = ask(f"Tips from {where} are on the pipette. Type {word} and press Enter to {action} "
                        "(the robot moves); press Enter alone to release the robot without moving: ")
        except BaseException:   # noqa: BLE001 (Ctrl-C or end of input: do not move)
            reply = ""
        if reply.strip().lower() != word:
            say("Releasing the robot without moving it; the tips stay on.")
            return
        if word == "return":
            await head.drop_tips(src[0], column=src[1])
        await flex.stop()
    except BaseException as e:   # noqa: BLE001
        say(f"recovery stopped: {type(e).__name__}: {e}")
    finally:
        await _disconnect(flex, say)


async def run_on_flex(plan: dict, *, host: str, mode: str, mount: str | None = None, plr=None,
                      ask=input, say=print) -> int:
    """A real run, UNTESTED ON HARDWARE. 0 = done, 1 = stopped or failed, 2 = refused unmoved.
    Makes the command line's offline checks again, so a caller from Python gets them too."""
    if mode not in MODE_TEXT:
        say(f"refusing, nothing moved: the mode must be practice or real, not {mode!r}")
        return 2
    say(banner(plan, mode, host))
    problems = await offline_problems(plan, mode)
    why = host_problem(host)
    if why:
        problems.insert(0, why)
    if problems:
        say("refusing, nothing moved: " + "; ".join(problems))
        return 2
    plr = plr or _import_plr()
    try:
        bench, deck = plr_bench(plan, plr)   # tip-rack JSON may be fetched from GitHub here
    except Exception as e:   # noqa: BLE001 (no robot contact yet)
        say(f"refusing, nothing moved: could not build the PyLabRobot deck: {type(e).__name__}: {e}")
        return 2
    plr.set_tip_tracking(True)
    plr.set_volume_tracking(True)
    seed_volumes(plan, bench)
    flex = plr.Flex(host=host, deck=deck)
    try:
        await flex.connect()   # health and deck configuration; no run, no motion
        say(f"connected to {host}: robot software {flex.software_version}, model {flex.robot_model}")
        bench.trash = _robot_trash(plan, flex)
        side = _pick_mount(plan, await flex.get_instruments(), mount)
    except BaseException as e:   # noqa: BLE001 (nothing has moved yet)
        _handled(e)
        say(f"refusing, nothing moved: {type(e).__name__}: {e}")
        await _disconnect(flex, say)
        return 2
    say(f"{mode.upper()} run starting on the {side} 8-channel: homing first.")
    head, state = None, {}
    try:
        await flex.setup()     # creates a run, homes, composes the heads
        head = flex.left_pipette if side == "left" else flex.right_pipette
        if not isinstance(head, plr.FlexHead8):
            raise RunRefused(f"no 8-channel head on the {side} mount after setup: {head!r}")
        n = await run_plan(plan, flex, head, bench, mode=mode, mix_cls=plr.Mix, wait=_hold(ask, say),
                           state=state, say=say)
        await flex.stop()      # tips are already off; homes and releases the robot
    except BaseException as e:   # noqa: BLE001 (Ctrl-C arrives here as CancelledError)
        _handled(e)
        say(f"STOPPED at {state.get('op', 'setup')}: {type(e).__name__}: {e}")
        await _recover(flex, head, mode, state, ask, say)
        return 1
    say(f"{mode.upper()} run finished: {n} tip columns. Robot homed and released.")
    return 0


# ----------------------------------------------------------------------------- text

def plan_title(plan: dict) -> str:
    pip = f"{plan['pipette']} ({L.PIPETTES[plan['pipette']]['load_name']})"
    if plan["assay"] == "dye":
        return f"dyed-water serial dilution, {plan['config'].get('dye_layout')} layout, {pip}"
    return f"{plan['assay']} {plan['fmt']}-well, {pip}"


def deck_lines(plan: dict) -> list[str]:
    rows = [(r["slot"] or "-", rack_name(r, i), f"{r['load_name']} via {PLR_TIP_LOADER}")
            for i, r in enumerate(plan["tip_racks"])]
    for lw in labware_keys(plan):
        load = L.LABWARE[lw]["load_name"]
        f = PLR_LABWARE.get(load, {}).get("factory")
        rows.append((slot_for(plan, lw), resource_name(plan, lw),
                     f"{load} as {f}" if f else f"{load}: NO PyLabRobot definition"))
    rows.append((plan["deck"]["trash"], "trash", "trash bin (PyLabRobot takes its slot from the robot)"))
    return [f"  {s:<3} {n:<16} {d}" for s, n, d in sorted(rows)]


def load_lines(plan: dict) -> list[str]:
    out = [f"  reservoir {w}: {r['contents']}, {r['load_uL']:g} uL" for w, r in plan.get("reservoir", {}).items()]
    out += [f"  reservoir {w}: leave EMPTY (waste)" for w in plan.get("reservoir_empty", [])]
    if plan.get("source_load_uL"):
        out.append("  source plate: " + ", ".join(f"{w} {v:g} uL" for w, v in plan["source_load_uL"].items()))
    if plan.get("standards_load_uL"):
        out.append(f"  dilution plate column 12: standards, {plan['standards_load_uL']:g} uL per well")
    return out


def tip_rack_line(plan: dict) -> str:
    """Whether load_ot_tip_rack will download (it caches each definition as /tmp/<load name>.json)."""
    todo = sorted({r["load_name"] for r in plan["tip_racks"]
                   if not os.path.exists(f"/tmp/{r['load_name']}.json")})
    if not todo:
        return "tip-rack definitions: already in PyLabRobot's /tmp cache"
    return (f"tip-rack definitions: PyLabRobot downloads {', '.join(todo)} from GitHub on first use "
            "(needs internet), then keeps them in /tmp")


def push_out_line(plan: dict) -> str:
    gaps = push_out_gaps(plan)
    total = sum(len(op["transfers"]) for op in groups(plan))
    if not gaps:
        return f"push-out: PyLabRobot sends none; the robot default equals the plan on all {total} strokes"
    pairs = Counter((g["plan_uL"], -1.0 if g["robot_uL"] is None else g["robot_uL"]) for g in gaps)
    shown = ", ".join(f"{k} x plan {p:g} -> robot {'unknown' if r < 0 else format(r, 'g')} uL"
                      for (p, r), k in sorted(pairs.items()))
    return (f"push-out: PyLabRobot sends none, so the robot default applies; it differs from the plan "
            f"on {len(gaps)} of {total} strokes: {shown}")


def banner(plan: dict, mode: str, host: str) -> str:
    gs = groups(plan)
    pauses = len(plan["ops"]) - len(gs)
    tips = Counter(op["tips"] for op in gs)
    return "\n".join([
        f"{MODE_TEXT[mode]}. UNTESTED ON HARDWARE.",
        f"robot: Opentrons Flex at {host}, driven by PyLabRobot {PLR_COMMIT} ({PLR_VERSION}) over its HTTP API; "
        "this runner is untested on hardware.",
        "No Labware Position Check: positions come from PyLabRobot's labware models, with no LPC offsets.",
        f"plan: {plan_title(plan)}; {len(gs)} tip columns, "
        f"{sum(len(op['transfers']) for op in gs)} transfers, {pauses} pause{'' if pauses == 1 else 's'} "
        "held until Enter.",
        "deck:", *deck_lines(plan),
        "load before starting:", *load_lines(plan),
        *(["  PRACTICE: water in place of every liquid above, same volumes."] if mode == "practice" else []),
        "tips: full racks; " + ", ".join(f"{n} columns of {t}" for t, n in tips.items())
        + ", from column 1 of each rack.",
        tip_rack_line(plan),
        push_out_line(plan),
    ])


def _print_dry_run(plan: dict, mode: str) -> int:
    print(f"DRY RUN of a {MODE_TEXT[mode]}: recording fake, no PyLabRobot import, no robot. "
          "UNTESTED ON HARDWARE.")
    print(f"plan: {plan_title(plan)}")
    print(f"PyLabRobot {PLR_COMMIT} ({PLR_VERSION}) deck:")
    print("\n".join(deck_lines(plan)))
    print("load before starting:")
    print("\n".join(load_lines(plan)))
    print(tip_rack_line(plan))
    print(push_out_line(plan))
    problems = preflight(plan)
    print("real run: " + ("would refuse: " + "; ".join(problems) if problems else "no blocking problem found offline"))
    try:
        calls = dry_run(plan, mode)
    except (FakeError, RunRefused) as e:
        print(f"the dry run stops where PyLabRobot would refuse: {e}")
        return 1
    print()
    for c in calls:
        print(("" if c.name in ("add_comment", "wait_for_enter") else "  ") + c.line())
    got, want = call_counts(calls), plan_counts(plan, mode)
    print()
    print("counts (recorded / plan): " + ", ".join(
        f"{k} {got[k]}/{want[k]}" + ("" if got[k] == want[k] else " MISMATCH") for k in want))
    return 0 if got == want else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.plr_flex",
                                 description="Run a flexbench plan on an Opentrons Flex through "
                                             "PyLabRobot. UNTESTED ON HARDWARE.")
    ap.add_argument("--assay", required=True, choices=["dye", "ip1", "camp_gs", "camp_gi", "barr"])
    ap.add_argument("--layout", choices=["plate", "deep_well"], default="plate",
                    help="dye run: dilute in the read plate itself, or in a deep-well plate then stamp")
    ap.add_argument("--fmt", choices=["96", "384"], default="96")
    ap.add_argument("--pipette", choices=["p1000", "p50"], default="p1000")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the PyLabRobot call sequence from a recording fake; no robot")
    ap.add_argument("--host", help="real run: the robot's IP address or hostname")
    ap.add_argument("--mode", choices=["practice", "real"],
                    help="practice: tips back to their rack column (water only); real: tips to the trash")
    ap.add_argument("--go", action="store_true", help="real run: required to start it")
    ap.add_argument("--mount", choices=["left", "right"], help="real run: the 8-channel's mount if there are two")
    a = ap.parse_args(argv)
    plan = build(Config(assay=a.assay, fmt=a.fmt, pipette=a.pipette, dye_layout=a.layout))
    if a.dry_run:
        if a.go:
            print("refusing: --dry-run and --go together; a dry run never drives a robot", file=sys.stderr)
            return 2
        return _print_dry_run(plan, a.mode or "real")
    missing = [flag for flag, v in (("--host", a.host), ("--mode", a.mode), ("--go", a.go)) if not v]
    if missing:
        print(f"refusing a real run without {', '.join(missing)} "
              "(--dry-run prints the call sequence without a robot)", file=sys.stderr)
        return 2
    why = host_problem(a.host)
    if why:
        print(f"refusing: --host {a.host!r}: {why}", file=sys.stderr)
        return 2
    problems = asyncio.run(offline_problems(plan, a.mode))
    if problems:
        print(f"refusing the {a.mode.upper()} run:", file=sys.stderr)
        print("\n".join("  " + p for p in problems), file=sys.stderr)
        return 2
    try:
        plr = _import_plr()
    except ImportError as e:
        print(f"refusing the {a.mode.upper()} run: PyLabRobot is not importable here ({e}). It needs "
              f"PyLabRobot at commit {PLR_COMMIT} with its opentrons extra.", file=sys.stderr)
        return 2
    return asyncio.run(run_on_flex(plan, host=a.host, mode=a.mode, mount=a.mount, plr=plr))


if __name__ == "__main__":
    sys.exit(main())
