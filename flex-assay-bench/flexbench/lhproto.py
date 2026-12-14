"""Write a Flex protocol that performs a liquid-handling task with exactly one liquid class.

render(task, lc) returns the source of a Python protocol (apiLevel 2.20, flex_8channel_1000) whose strokes
are lhmodel.plan_strokes(task, lc): the same list the twin simulates. Every parameter is explicit per
stroke: aspirate and dispense heights (well.bottom(z)), flow rates, push-out, pre-wet cycles, delay, air
gap, touch tip and mixing (as explicit aspirate/dispense pairs with push-out 0, because pipette.mix at
2.20 pushes out on its final dispense). Nothing inherits a liquid class.

A liquid class outside the action envelope is refused (envelope.guard must leave it unchanged), so a
protocol file always lies inside my limits. The file is for me to check and run with water
or dye; nothing here talks to a robot.
"""
from __future__ import annotations

import json
import pathlib

from . import envelope
from . import labware as L
from . import lhmodel as M

API_LEVEL = "2.20"
PIPETTE = M.PIPETTE
SLOTS = {"plate96": L.DECK["assay"], "deep96": L.DECK["dilution"], "res12": L.DECK["reservoir"]}
LABELS = {"plate96": "96-well plate (read)", "deep96": "deep-well plate (read)", "res12": "12-well reservoir"}
COLORS = ["#4A90D9", "#7FB77E", "#E8A33D", "#C0504D", "#8064A2", "#4BACC6"]
ROLE_TEXT = {"fill": "the liquid to dispense, with its tracer", "base": "water for the base fill",
             "diluent": "diluent", "stock": "dye stock (top of the dilution)"}

EXECUTOR = r'''

def add_parameters(parameters):
    parameters.add_str(variable_name="mount", display_name="Pipette mount",
                       description="Mount holding the 8-channel 1000 uL pipette",
                       choices=[{"display_name": "Left", "value": "left"},
                                {"display_name": "Right", "value": "right"}],
                       default="left")


def run(ctx):
    racks = [ctx.load_labware(load_name, slot) for load_name, slot in TIPRACKS]
    tip_cols = [col[0] for rack in racks for col in rack.columns()]
    pip = ctx.load_instrument(PIPETTE, ctx.params.mount, tip_racks=racks)
    lw = {role: ctx.load_labware(load_name, slot, label=label) for role, (load_name, slot, label) in LABWARE.items()}
    ctx.load_trash_bin(TRASH)
    for i, (well, name, vol) in enumerate(LIQUIDS):
        liq = ctx.define_liquid(name=name, description=name, display_color=COLORS[i % len(COLORS)])
        lw["res12"][well].load_liquid(liquid=liq, volume=vol)
    used = 0
    for s in STROKES:
        lc = s["lc"]
        src = lw[s["src"]["lw"]][s["src"]["well"]]
        dst = lw[s["dst"]["lw"]][s["dst"]["well"]]
        if s["new_tips"]:
            pip.pick_up_tip(tip_cols[used])
            used += 1
        pip.flow_rate.aspirate = lc["asp_flow_ul_s"]
        pip.flow_rate.dispense = lc["disp_flow_ul_s"]
        a_loc = src.bottom(lc["asp_z_mm"])
        if s["mix_before"]:
            for _ in range(s["mix_before"][0]):
                pip.aspirate(s["mix_before"][1], a_loc)
                pip.dispense(s["mix_before"][1], a_loc, push_out=0)
        for _ in range(lc["prewet_cycles"]):
            pip.aspirate(s["vol"], a_loc)
            pip.dispense(s["vol"], a_loc, push_out=0)
        pip.aspirate(s["vol"], a_loc)
        if lc["delay_s"] > 0:
            ctx.delay(seconds=lc["delay_s"])
        if lc["air_gap_ul"] > 0:
            pip.air_gap(lc["air_gap_ul"])
        pip.dispense(s["vol"] + lc["air_gap_ul"], dst.bottom(lc["disp_z_mm"]), push_out=s["push_out_ul"])
        if lc["touch_tip"]:
            pip.touch_tip(dst, radius=1.0, v_offset=-1.0, speed=60.0)
        if s["mix_after"]:
            m_loc = dst.bottom(lc["asp_z_mm"])
            for _ in range(s["mix_after"][0]):
                pip.aspirate(s["mix_after"][1], m_loc)
                pip.dispense(s["mix_after"][1], m_loc, push_out=0)
        if s["drop_after"]:
            pip.drop_tip()
'''


def _strokes_for_robot(plan: dict) -> list[dict]:
    out = []
    for s in plan["strokes"]:
        t = {k: s[k] for k in ("step", "vol", "new_tips", "drop_after", "push_out_ul", "mix_before", "mix_after")}
        t["lc"] = dict(s["lc"])
        t["lc"]["prewet_cycles"] = int(t["lc"]["prewet_cycles"])
        t["src"] = {"lw": s["src"]["lw"], "well": f"A{s['src']['col']}"}
        t["dst"] = {"lw": s["dst"]["lw"], "well": f"A{s['dst']['col']}"}
        out.append(t)
    return out


def guard_all(task: M.Task, lc: M.LiquidClass, steps: dict | None = None) -> list[dict]:
    """Envelope violations of the class and of every per-step override (empty: all inside)."""
    viol = [dict(v, step="all") for v in envelope.check(lc, task)]
    for name, slc in (steps or {}).items():
        if name == "waste":
            continue                       # the waste stroke dispenses into the reservoir, not a well
        viol += [dict(v, step=name) for v in envelope.check(slc, task)]
    return viol


def render(task: M.Task, lc: M.LiquidClass, steps: dict | None = None, title: str = "",
           status: str = "NOT yet checked with opentrons_simulate; NOT yet run on a robot.",
           note: str = "") -> str:
    """Protocol source for this task and liquid class. Raises ValueError outside the envelope."""
    viol = guard_all(task, lc, steps)
    if viol:
        raise ValueError("liquid class outside the action envelope: " + "; ".join(
            f"{v['step']} {v['field']} {v['asked']} -> {v['allowed']}" for v in viol))
    plan = M.plan_strokes(task, lc, steps)
    strokes = _strokes_for_robot(plan)
    tip = plan["tips"]
    n_cols = sum(1 for s in strokes if s["new_tips"])
    n_racks = -(-n_cols // 12)
    if n_racks > len(L.TIP_SLOTS):
        raise ValueError(f"needs {n_racks} tip racks; the deck has {len(L.TIP_SLOTS)} tip slots")
    tipracks = [[L.TIPS[tip]["load_name"], L.TIP_SLOTS[i]] for i in range(n_racks)]
    labware = {task.plate: [L.LABWARE[task.plate]["load_name"], SLOTS[task.plate], LABELS[task.plate]],
               "res12": [L.LABWARE["res12"]["load_name"], SLOTS["res12"], LABELS["res12"]]}
    liquids = []
    for well, vol in plan["trough_load_ul"].items():
        role = plan["trough_contents"][well]
        what = task.liquid if role in ("fill", "stock") else ("water" if role == "base"
                                                              else M.LIQUIDS[task.liquid]["diluent"])
        liquids.append([well, f"{what}: {ROLE_TEXT[role]}", vol])
    sim = M.run_plate(task, lc, M.Theta.prior(), seed=0, steps=steps, noise=False)
    name = title or f"flexbench liquid class: {task.label()}"
    lc_lines = [f"#   {k}: {v}" for k, v in lc.to_dict().items()]
    for sname, slc in (steps or {}).items():
        lc_lines.append(f"#   step {sname}: " + json.dumps(slc.to_dict()))
    header = [
        '"""Flex protocol generated by flexbench.lhproto from a task and one liquid class.',
        "",
        f"Task: {task.label()} ({'serial dilution, column 12 blank' if task.kind == 'dilution' else 'uniform fill'})",
        "Settings: inside my action envelope (flexbench/envelope.json); chosen in simulation.",
        f"Status: {status}",
        *( [f"Note: {note}"] if note else []),
        '"""',
        "# Deck",
        *[f"#   {v[1]:>3}  {v[2]} ({v[0]})" for v in labware.values()],
        *[f"#   {r[1]:>3}  tips ({r[0]})" for r in tipracks],
        f"#   {L.TRASH_SLOT:>3}  trash bin",
        "# Load before starting (volumes include dead volume)",
        *[f"#   res12 {w}: {n} -- {v:g} uL" for w, n, v in liquids],
        *([f"#   res12 {w}: leave EMPTY (waste)" for w in plan["waste"]]),
        f"#   {task.plate}: empty",
        "# Tips: full racks; the protocol takes tips from column 1 of each rack onward.",
        "# Liquid class (heights in mm above the well bottom, flows in uL/s, blowout as a fraction of the stroke)",
        *lc_lines,
        f"# Robot time (twin estimate, SIMULATED, model ASSUMED): {sim.seconds / 60:.1f} min; tips: {sim.tips_used}",
    ]
    body = [
        "import json",
        "",
        f'metadata = {{"protocolName": {json.dumps(name)}, "author": "Di Hu",',
        f'            "description": {json.dumps("Liquid class test: " + task.label() + ". Water or dye only.")}}}',
        f'requirements = {{"robotType": "Flex", "apiLevel": "{API_LEVEL}"}}',
        "",
        f"PIPETTE = {json.dumps(PIPETTE)}",
        f"TRASH = {json.dumps(L.TRASH_SLOT)}",
        f"LABWARE = {json.dumps(labware)}",
        f"TIPRACKS = {json.dumps(tipracks)}",
        f"COLORS = {json.dumps(COLORS)}",
        f"LIQUIDS = {json.dumps(liquids)}",
        "STROKES = json.loads(r\"\"\"" + json.dumps(strokes, separators=(",", ":")) + "\"\"\")",
    ]
    return "\n".join(header + body) + EXECUTOR


def write(task: M.Task, lc: M.LiquidClass, path: pathlib.Path | str, steps: dict | None = None,
          ot_sim: bool = True, note: str = "") -> dict:
    """Render, check with opentrons_simulate (local, no robot), then stamp the result into the status line."""
    from .protocols import ot_version, simulate
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(task, lc, steps, note=note))
    res = simulate(path) if ot_sim else {"ok": None, "summary": "skipped"}
    if res["ok"]:
        status = f"opentrons_simulate passed (opentrons {ot_version()}); NOT yet run on a robot."
    elif res["ok"] is False:
        status = "opentrons_simulate FAILED; do not run."
    else:
        status = "NOT yet checked with opentrons_simulate; NOT yet run on a robot."
    path.write_text(render(task, lc, steps, status=status, note=note))
    return {"file": str(path), "ot_ok": res["ok"], "ot_sim": res["summary"], "task": task.label()}
