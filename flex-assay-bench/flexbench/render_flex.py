"""Render a plan into a Python protocol the Opentrons App imports (Flex).

The protocol carries the plan's step list as data plus a small executor, so the
robot runs exactly the steps the simulator ran. Every height, flow rate and
push-out is explicit per stroke (no inherited liquid classes).
"""
from __future__ import annotations

import json

from . import labware as L
from .sim import Sim

API_LEVEL = "2.20"   # runtime parameters need 2.18; 2.20 runs on Flex software 8.0 and later

ROLE_SLOT = {"pcr96": "source", "res12": "reservoir", "deep96": "dilution", "plate96": "assay",
             "plate384": "assay", "plate96s": "standards"}
LIQUID_COLORS = ["#4A90D9", "#7FB77E", "#E8A33D", "#C0504D", "#8064A2", "#4BACC6", "#F79646",
                 "#9BBB59", "#2C4D75", "#772C2A"]

EXECUTOR = r'''

def add_parameters(parameters):
    parameters.add_str(variable_name="mount", display_name="Pipette mount",
                       description="Mount holding the 8-channel pipette",
                       choices=[{"display_name": "Left", "value": "left"},
                                {"display_name": "Right", "value": "right"}],
                       default="left")
    parameters.add_bool(variable_name="dry_run", display_name="Skip pauses",
                        description="Water or motion test: comment instead of pausing for off-deck steps",
                        default=False)
    parameters.add_float(variable_name="lift_mm", display_name="Raise heights (mm)",
                         description="Added to every aspirate, dispense and mix height; for shallower stand-in wells",
                         default=0.0, minimum=0.0, maximum=3.0, unit="mm")


def run(ctx):
    mount = ctx.params.mount
    dry = ctx.params.dry_run
    lift = ctx.params.lift_mm
    if lift:
        ctx.comment(f"Every height raised by {lift:g} mm (stand-in plates)")
    racks = {}
    for tips, load_name, slot in TIPRACKS:
        racks.setdefault(tips, []).append(ctx.load_labware(load_name, slot))
    tip_cols = {t: [c[0] for r in rs for c in r.columns()] for t, rs in racks.items()}
    used = {t: 0 for t in tip_cols}
    pip = ctx.load_instrument(PIPETTE, mount, tip_racks=[r for rs in racks.values() for r in rs])
    lw = {}
    for role, (load_name, slot, label) in LABWARE.items():
        lw[role] = ctx.load_labware(load_name, slot, label=label)
    ctx.load_trash_bin(TRASH)
    for i, (role, well, name, vol) in enumerate(LIQUIDS):
        liq = ctx.define_liquid(name=name, description=name, display_color=COLORS[i % len(COLORS)])
        lw[role][well].load_liquid(liquid=liq, volume=vol)

    def at(loc):
        return lw[loc["lw"]][loc["well"]]

    mode = None
    for op in OPS:
        if op["op"] == "pause":
            if dry:
                ctx.comment("[skip pauses] " + op["text"])
            else:
                ctx.pause(op["text"])
            continue
        ctx.comment("%s %s: %s" % (op["id"], op["step"], op.get("note", "")))
        if LOW_VOLUME_PIPETTE:
            want = min(tr["vol"] for tr in op["transfers"])
            want = want if want < 5.0 else 5.0
            if want != mode:
                pip.configure_for_volume(want)
                mode = want
        t = op["tips"]
        pip.pick_up_tip(tip_cols[t][used[t]])
        used[t] += 1
        for tr in op["transfers"]:
            fl = FLOW[tr["flow"] or t]
            pip.flow_rate.aspirate = fl["aspirate"]
            pip.flow_rate.dispense = fl["dispense"]
            src, dst = at(tr["src"]), at(tr["dst"])
            if tr["mix_before"]:
                pip.mix(tr["mix_before"][0], tr["mix_before"][1], src.bottom(tr["asp_z"] + lift))
            pip.aspirate(tr["vol"], src.bottom(tr["asp_z"] + lift))
            pip.dispense(tr["vol"], dst.bottom(tr["disp_z"] + lift), push_out=tr["push_out"])
            if tr["mix_after"]:
                pip.mix(tr["mix_after"][0], tr["mix_after"][1], dst.bottom(tr["asp_z"] + lift))
        pip.drop_tip()
'''

# Assay plans (plan["ready"]): no switch that skips pauses (every pause is an off-deck step with cells on the plate);
# Raise heights only up to what the loads cover; each mix written as aspirate and dispense pairs with push-out 0 in
# the liquid, because pip.mix at apiLevel 2.20 pushes out on its last dispense.
EXECUTOR_READY = r'''

def add_parameters(parameters):
    parameters.add_str(variable_name="mount", display_name="Pipette mount",
                       description="Mount holding the 8-channel pipette",
                       choices=[{"display_name": "Left", "value": "left"},
                                {"display_name": "Right", "value": "right"}],
                       default="left")
    if LIFT_CHOICES_MM[-1] > 0:
        parameters.add_float(variable_name="lift_mm", display_name="Raise heights (mm)",
                             description="Added to every aspirate, dispense and mix height; the loads cover up to %g mm"
                                         % LIFT_CHOICES_MM[-1],
                             default=0.0, choices=[{"display_name": "%g mm" % x, "value": x} for x in LIFT_CHOICES_MM],
                             unit="mm")


def run(ctx):
    mount = ctx.params.mount
    lift = ctx.params.lift_mm if LIFT_CHOICES_MM[-1] > 0 else 0.0
    if lift:
        ctx.comment(f"Every height raised by {lift:g} mm (stand-in plates)")
    racks = {}
    for tips, load_name, slot in TIPRACKS:
        racks.setdefault(tips, []).append(ctx.load_labware(load_name, slot))
    tip_cols = {t: [c[0] for r in rs for c in r.columns()] for t, rs in racks.items()}
    used = {t: 0 for t in tip_cols}
    pip = ctx.load_instrument(PIPETTE, mount, tip_racks=[r for rs in racks.values() for r in rs])
    lw = {}
    for role, (load_name, slot, label) in LABWARE.items():
        lw[role] = ctx.load_labware(load_name, slot, label=label)
    ctx.load_trash_bin(TRASH)
    for i, (role, well, name, vol) in enumerate(LIQUIDS):
        liq = ctx.define_liquid(name=name, description=name, display_color=COLORS[i % len(COLORS)])
        lw[role][well].load_liquid(liquid=liq, volume=vol)

    def at(loc):
        return lw[loc["lw"]][loc["well"]]

    def mix(cycles, vol, loc):
        for _ in range(cycles):
            pip.aspirate(vol, loc)
            pip.dispense(vol, loc, push_out=0.0)

    mode = None
    for op in OPS:
        if op["op"] == "pause":
            ctx.pause(op["text"])
            continue
        ctx.comment("%s %s: %s" % (op["id"], op["step"], op.get("note", "")))
        if LOW_VOLUME_PIPETTE:
            want = min(tr["vol"] for tr in op["transfers"])
            want = want if want < 5.0 else 5.0
            if want != mode:
                pip.configure_for_volume(want)
                mode = want
        t = op["tips"]
        pip.pick_up_tip(tip_cols[t][used[t]])
        used[t] += 1
        for tr in op["transfers"]:
            fl = FLOW[tr["flow"] or t]
            pip.flow_rate.aspirate = fl["aspirate"]
            pip.flow_rate.dispense = fl["dispense"]
            src, dst = at(tr["src"]), at(tr["dst"])
            if tr["mix_before"]:
                mix(tr["mix_before"][0], tr["mix_before"][1], src.bottom(tr["asp_z"] + lift))
            pip.aspirate(tr["vol"], src.bottom(tr["asp_z"] + lift))
            pip.dispense(tr["vol"], dst.bottom(tr["disp_z"] + lift), push_out=tr["push_out"])
            if tr["mix_after"]:
                mix(tr["mix_after"][0], tr["mix_after"][1], dst.bottom(tr["asp_z"] + lift))
        pip.drop_tip()
'''


def _ops_for_robot(plan: dict, days) -> list[dict]:
    out = []
    for op in plan["ops"]:
        if days is not None and op.get("day", 1) not in days:
            continue
        if op["op"] == "pause":
            out.append({"op": "pause", "id": op["id"], "step": op["step"], "text": op["text"]})
            continue
        trs = []
        for tr in op["transfers"]:
            t = {k: tr[k] for k in ("vol", "asp_z", "disp_z", "flow", "mix_before", "mix_after", "push_out")}
            t["src"] = {"lw": tr["src"]["lw"], "well": L.target_well(tr["src"]["lw"], tr["src"]["col"], tr["src"]["off"])}
            t["dst"] = {"lw": tr["dst"]["lw"], "well": L.target_well(tr["dst"]["lw"], tr["dst"]["col"], tr["dst"]["off"])}
            trs.append(t)
        out.append({"op": "group", "id": op["id"], "step": op["step"], "tips": op["tips"],
                    "note": op.get("note", ""), "transfers": trs})
    return out


def _liquids(plan: dict, days) -> list:
    out = []
    used = {tr[s]["lw"] for op in plan["ops"] if op["op"] == "group" and (days is None or op.get("day", 1) in days)
            for tr in op["transfers"] for s in ("src",)}
    if "res12" in used:
        # only the troughs this file draws from (a two-day protocol loads each trough on its own day)
        drawn = {L.target_well("res12", tr["src"]["col"], tr["src"]["off"])
                 for op in plan["ops"] if op["op"] == "group" and (days is None or op.get("day", 1) in days)
                 for tr in op["transfers"] if tr["src"]["lw"] == "res12"}
        for w, r in plan["reservoir"].items():
            if w in drawn:
                out.append(["res12", w, r["contents"], r["load_uL"]])
    if "pcr96" in used:
        for r in plan["rows"]:
            w = f"{r['row']}1"
            if w in plan["source_load_uL"]:
                label = (f"{r['compound']} {r['intermediate_mM']:g} mM in DMSO" if r["role"] != "vehicle"
                         else "DMSO only (vehicle row)")
                out.append(["pcr96", w, label, plan["source_load_uL"][w]])
    if plan.get("standards_load_uL") and "deep96" in used:
        for i in range(8):
            w = f"{L.ROWS[i]}12"
            out.append(["deep96", w, plan["dilution_map"][w]["compound"], plan["standards_load_uL"]])
    return out


def liquids_ready(plan: dict, days) -> list:
    """Assay plans: what to load, as [labware, well, contents, uL, when], for the days given."""
    when = {w: r["when"] for w, r in plan["reservoir"].items()}
    out = []
    for lw_, w, name, vol in _liquids(plan, days):
        if lw_ == "res12":
            out.append([lw_, w, name, vol, when[w]])
        elif lw_ == "deep96":
            out.append([lw_, w, name, vol, "during the last incubation (its pause says when)"])
        else:
            out.append([lw_, w, name, vol, "before Start" + (f" of day {days[0]}" if days else "")])
    return out


def layout(plan: dict, days=None) -> tuple[list, dict, list]:
    """The robot's ops for the days given, the labware it loads ({role: [load name, slot, label]}) and its tip racks
    ([tips, load name, slot]; an assay plan's racks are the ones those days use)."""
    ops = _ops_for_robot(plan, days)
    roles = {}
    for op in ops:
        if op["op"] != "group":
            continue
        for tr in op["transfers"]:
            for s in ("src", "dst"):
                roles[tr[s]["lw"]] = True
    labware = {}
    for role in roles:
        deck_role = "read" if (plan["assay"] == "dye" and role == "plate96") else ROLE_SLOT[role]
        slot = L.DECK[deck_role]
        dye_label = "read plate" if "deep96" in roles else "dilution and read plate"
        label = {"pcr96": "compound stocks (column 1)", "res12": "reagent reservoir",
                 "deep96": "dilution plate", "plate96": dye_label if plan["assay"] == "dye" else "assay plate",
                 "plate384": "assay plate (384)", "plate96s": "HTRF standards plate"}[role]
        labware[role] = [L.LABWARE[role]["load_name"], slot, label]
    used_tips = {op["tips"] for op in ops if op["op"] == "group"}
    tipracks = [[r["tips"], r["load_name"], r["slot"]] for r in plan["tip_racks"] if r["tips"] in used_tips
                and (days is None or "days" not in r or set(r["days"]) & set(days))]
    return ops, labware, tipracks


def render(plan: dict, days=None, title_suffix: str = "",
           status: str = "NOT yet checked with opentrons_simulate; NOT yet run on a robot.") -> str:
    ops, labware, tipracks = layout(plan, days)
    if plan.get("ready"):
        return _render_ready(plan, days, title_suffix, status, ops, labware, tipracks)
    pip = L.PIPETTES[plan["pipette"]]["load_name"]
    k = plan["kit"]
    name = f"{plan['assay']} {plan['fmt']}-well {title_suffix}".strip()
    if plan["assay"] == "dye":
        in_plate = plan["config"].get("dye_layout") == "plate"
        name = f"dyed-water serial dilution ({'96-well plate' if in_plate else 'deep-well + stamp'})"
        desc = "11-point, 2-fold dilution of food dye in water, 8 replicate rows, water blank. No biology."
    else:
        desc = k["kit"] + "; " + k["manual"]
    fails = [c for c in plan["checks"] if not c["ok"] and c.get("level", "fail") == "fail"]
    warns = [c for c in plan["checks"] if not c["ok"] and c.get("level") == "warn"]
    deck_lines = [f"#   {v[1]:>3}  {v[2]} ({v[0]})" for v in labware.values()]
    deck_lines += [f"#   {r[2]:>3}  tips {r[0]} ({r[1]})" for r in tipracks]
    deck_lines.append(f"#   {L.TRASH_SLOT:>3}  trash bin")
    liquids = _liquids(plan, days)
    load_lines = [f"#   {lw_} {w}: {name_} -- {vol:g} uL" for lw_, w, name_, vol in liquids]
    load_lines += [f"#   res12 {w}: leave EMPTY (waste)" for w in plan.get("reservoir_empty", [])]
    load_lines.append("# Tips: full racks; the protocol takes tips from column 1 of each rack onward.")
    header = [
        '"""Flex protocol generated by flexbench from a plan. Edit the plan, not this file.',
        "",
        *([f"Assay: dyed-water {len(plan['dilution_map']) // 8}-point serial dilution "
           f"({'in the 96-well plate' if plan['config'].get('dye_layout') == 'plate' else 'deep-well plate, then stamp'}); "
           "motion and dilution check, no biology"] if plan["assay"] == "dye" else
          [f"Assay: {plan['assay']} ({plan['target'].get('receptor', '')})",
           f"Kit: {k['kit']}",
           f"Manual: {k['manual']}",
           f"Source: {k['url']}"]),
        f"Status: {status}",
        '"""',
        "# Deck",
        *deck_lines,
        "# Load before starting (volumes include dead volume)",
        *load_lines,
        f"# Robot time estimate (timing model, untested): {plan['robot_seconds_nominal'] / 60:.1f} min of motion",
    ]
    if fails:
        header.append("# BLOCKING CHECKS FAILED: " + "; ".join(c["name"] for c in fails))
    for c in warns:
        header.append(f"# warning: {c['name']}: {c['detail']}")
    body = [
        "import json",
        "",
        "from opentrons import protocol_api",
        "",
        f'metadata = {{"protocolName": {json.dumps("flexbench " + name)}, "author": "Di Hu",',
        f'            "description": {json.dumps(desc)}}}',
        f'requirements = {{"robotType": "Flex", "apiLevel": "{API_LEVEL}"}}',
        "",
        f"PIPETTE = {json.dumps(pip)}",
        f"LOW_VOLUME_PIPETTE = {plan['pipette'] == 'p50'}",
        f"TRASH = {json.dumps(L.TRASH_SLOT)}",
        f"LABWARE = {json.dumps(labware, indent=1)}",
        f"TIPRACKS = {json.dumps(tipracks)}",
        f"FLOW = {json.dumps(L.FLOW)}",
        f"COLORS = {json.dumps(LIQUID_COLORS)}",
        f"LIQUIDS = {json.dumps(liquids, indent=1)}",
        "OPS = json.loads(r\"\"\"" + json.dumps(ops, separators=(",", ":")) + "\"\"\")",
    ]
    return "\n".join(header) + "\n" + "\n".join(body) + EXECUTOR


def robot_seconds(plan: dict, days=None) -> float:
    """The timing model's robot motion for the days given (untested)."""
    if days is None:
        return plan["robot_seconds_nominal"]
    return Sim(plan, seed=0, nominal=True, infinite=True).run(days=days).robot_seconds()


def pause_summary(plan: dict, days=None) -> list[str]:
    """Each pause of the days given: its step, and its minutes and place when it has them."""
    out = []
    for op in plan["ops"]:
        if op["op"] == "pause" and (days is None or op.get("day", 1) in days):
            out.append(op["step"].replace("_", "-") + (f" {op['minutes']:g} min" if op.get("minutes") else "")
                       + (f" ({op['where']})" if op.get("where") and op["where"] != "deck" else ""))
    return out


def lift_line(plan: dict) -> str:
    r = plan["ready"]
    lift = r["lift_max_mm"]
    if lift:
        return (f"Raise heights (mm): 0 to {lift:g} in {r['lift_step_mm']:g} mm steps; the loads cover Raise heights "
                f"up to {lift:g} mm. Leave it at 0 unless a stand-in well is shallower than its definition.")
    return f"Raise heights: not offered; the loads cover Raise heights up to 0 mm ({r['lift_note']})."


def _render_ready(plan: dict, days, title_suffix: str, status: str, ops: list, labware: dict,
                  tipracks: list) -> str:
    """The protocol file of an assay plan: the same robot steps as the plan, with the bench rules stated."""
    r, k = plan["ready"], plan["kit"]
    pip = L.PIPETTES[plan["pipette"]]["load_name"]
    name = f"{plan['assay']} {plan['fmt']}-well {title_suffix}".strip()
    desc = k["kit"] + "; " + k["manual"]
    fails = [c for c in plan["checks"] if not c["ok"] and c.get("level", "fail") == "fail"]
    warns = [c for c in plan["checks"] if not c["ok"] and c.get("level") == "warn"]
    deck_lines = [f"#   {v[1]:>3}  {v[2]} ({v[0]})" for v in labware.values()]
    deck_lines += [f"#   {t[2]:>3}  tips {t[0]} ({t[1]})" for t in tipracks]
    deck_lines.append(f"#   {L.TRASH_SLOT:>3}  trash bin")
    stand = [f"#   STAND-IN ({s['load_name']}): {s['what']}" for s in r["stand_ins"] if s["role"] in labware]
    rows = liquids_ready(plan, days)
    load_lines = [f"#   {lw_} {w}: {what} -- {vol:g} uL, {when}" for lw_, w, what, vol, when in rows]
    recipes = [f"#   {w}: {plan['reservoir'][w]['recipe']}" for lw_, w, *_ in rows if lw_ == "res12"]
    std = plan.get("standards_recipe") if any(lw_ == "deep96" for lw_, *_ in rows) else None
    two_day = days is not None and len({op.get("day", 1) for op in plan["ops"]}) > 1
    tips = "# Tips: full racks; the protocol takes tips from column 1 of each rack onward."
    if two_day:
        tips += " Each day starts every rack at column 1: put in full racks for each day's file."
    inputs = [f"#   {x['name']}: {'OPEN' if x['value'] is None else format(x['value'], 'g')} ({x['note']})"
              for x in r["operator_inputs"]]
    header = [
        '"""Flex protocol generated by flexbench from a plan. Edit the plan, not this file.',
        "",
        f"Assay: {plan['assay']} ({plan['target'].get('receptor', '')})",
        f"Kit: {k['kit']}",
        f"Manual: {k['manual']}",
        f"Source: {k['url']}",
        f"Status: {status}",
        '"""',
        "# Deck",
        *deck_lines,
        "# Stand-in labware (run Labware Position Check on the plate you use):",
        *stand,
        *([f"# {r['cells_note']}"] if r["cells_note"] else []),
        f"# Load (volumes include the dead volume; the loads cover Raise heights up to {r['lift_max_mm']:g} mm)",
        *load_lines,
        "# Recipes",
        *recipes,
        *(["# Standards (made by hand from the kit's standard):", *[f"#   {ln}" for ln in std["lines"]]]
          if std else []),
        tips,
        "# Runtime parameters: Pipette mount (left or right).",
        "# " + lift_line(plan),
        "# Skip pauses: not offered (cells or reagents are on the plate: every pause is an off-deck step).",
        "# Mixes: aspirate and dispense pairs with push-out 0 in the liquid, because pip.mix at apiLevel 2.20 pushes "
        "out on its last dispense (final_push_out needs apiLevel 2.24). Push-out only where a dispense ends above "
        "the liquid.",
        "# Operator inputs (OPEN: not set in the plan yet):",
        *inputs,
        "# Pauses: " + "; ".join(pause_summary(plan, days)) + ". The touchscreen shows each pause's full text.",
        f"# Robot time estimate (timing model, untested): {robot_seconds(plan, days) / 60:.1f} min of motion"
        + (f", day {days[0]} only" if two_day else ""),
    ]
    if fails:
        header.append("# BLOCKING CHECKS FAILED: " + "; ".join(c["name"] for c in fails))
    for c in warns:
        header.append(f"# warning: {c['name']}: {c['detail']}")
    liquids = [[lw_, w, what if when.startswith("before Start") else f"{what} ({when})", vol]
               for lw_, w, what, vol, when in rows]
    body = [
        "import json",
        "",
        "from opentrons import protocol_api",
        "",
        f'metadata = {{"protocolName": {json.dumps("flexbench " + name)}, "author": "Di Hu",',
        f'            "description": {json.dumps(desc)}}}',
        f'requirements = {{"robotType": "Flex", "apiLevel": "{API_LEVEL}"}}',
        "",
        f"PIPETTE = {json.dumps(pip)}",
        f"LOW_VOLUME_PIPETTE = {plan['pipette'] == 'p50'}",
        f"TRASH = {json.dumps(L.TRASH_SLOT)}",
        f"LABWARE = {json.dumps(labware, indent=1)}",
        f"TIPRACKS = {json.dumps(tipracks)}",
        f"FLOW = {json.dumps(L.FLOW)}",
        f"COLORS = {json.dumps(LIQUID_COLORS)}",
        f"LIQUIDS = {json.dumps(liquids, indent=1)}",
        f"LIFT_CHOICES_MM = {json.dumps(r['lift_choices_mm'])}",
        "OPS = json.loads(r\"\"\"" + json.dumps(ops, separators=(",", ":")) + "\"\"\")",
    ]
    return "\n".join(header) + "\n" + "\n".join(body) + EXECUTOR_READY
