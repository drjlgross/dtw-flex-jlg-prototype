"""Digital twin export: one JSON per protocol for the twin player (twin/index.html).

The player replays the simulator's own command list (the same steps as the
protocol file) on a 3D Flex deck. For each stroke it gets the touched wells'
volume and colour, and what each tip holds, so the plate fills exactly as the
simulation says. Faults are variants of the same timeline: the robot moves the
same way either way; only what lands in the wells changes.

Mix events carry z, the mix height above the well bottom (the protocol mixes at
the transfer's aspirate height); dispense events carry push_out, the protocol's
push-out volume (the twin moves the plunger past the bottom by it, and the
engine then resets the plunger at the next well's top before it aspirates).
export_flow() writes twin/data/flow.json: per
protocol, what goes onto the deck (reagents with volumes, tips, labware) and
what leaves it (plates with their liquid, tips to the trash, waste, leftovers),
from the twin exports themselves.
"""
from __future__ import annotations

import ast
import json
import math
import pathlib

from . import dyecheck
from . import labware as L
from .design import Config, build
from .render_flex import ROLE_SLOT
from .sim import Sim, eligible_fault_sites

PAUSE_SHOW_S = 6.0      # a pause takes this long on the twin's clock; off-deck time is noted, not played

# species -> colour (sRGB). Dye is drawn by concentration; the rest blend by volume share.
WATER = (214, 232, 247)
DYE = (37, 66, 150)
SPECIES = {"water": WATER, "dmso": (238, 178, 60), "cells": (236, 146, 132), "acceptor": (152, 118, 210),
           "donor": (63, 168, 160), "ldb": (176, 180, 186), "forskolin": (236, 210, 80),
           "detection": (104, 182, 102), "analyte_fmol": (238, 196, 120)}
BUFFER = (226, 238, 248)   # liquid with no tracked species (stimulation buffer, CP reagent)


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(round(v)))) for v in c)


def _mix(a, b, f):
    return tuple(x + (y - x) * f for x, y in zip(a, b))


def colour(vol: float, s: dict) -> str:
    if vol <= 1e-6:
        return ""
    present = {k for k, v in s.items() if v > 1e-9}
    if "dye" in present or present <= {"water"} and present:
        f = min(1.0, math.sqrt(max(s.get("dye", 0.0), 0.0) / vol / 0.5))
        return _hex(_mix(WATER, DYE, f))
    weights = {}
    known = 0.0
    for k, v in s.items():
        if v <= 0:
            continue
        if k.startswith("cmp:"):
            continue
        if k == "dmso":
            weights[k] = v * 25.0          # a few percent DMSO should still read as "compound here"
            known += v
        elif k == "analyte_fmol":
            weights[k] = min(v / 50.0, vol)
        else:
            weights[k] = v
            known += v
    rest = max(vol - known, 0.0)
    if rest > 0:
        weights["_buffer"] = rest
    tot = sum(weights.values()) or 1.0
    out = [0.0, 0.0, 0.0]
    for k, w in weights.items():
        c = BUFFER if k == "_buffer" else SPECIES.get(k, BUFFER)
        for i in range(3):
            out[i] += c[i] * w / tot
    return _hex(out)


def _slot_for(plan: dict, lw: str) -> str:
    role = "read" if (plan["assay"] == "dye" and lw == "plate96") else ROLE_SLOT[lw]
    return L.DECK[role]


def _title(plan: dict, part: str = "") -> tuple[str, str]:
    a = plan["assay"]
    if a == "dye":
        in_plate = plan["config"].get("dye_layout") == "plate"
        return ("Dyed water, 11-point dilution",
                "Dilution in the read plate itself, from a 12-well reservoir" if in_plate
                else "Deep-well dilution, then a 100 uL stamp into the read plate")
    names = {"ip1": "IP-One (Gq)", "camp_gs": "cAMP Gs", "camp_gi": "cAMP Gi", "barr": "Beta-arrestin"}
    t = plan["target"]
    sub = f"{t.get('receptor', '')}; reference {t.get('reference', '')}; {plan['fmt']}-well, {plan['kit']['kit']}"
    return (names[a] + (f", {part}" if part else ""), sub)


def _events(plan: dict, sim: Sim) -> tuple[list, list]:
    """Twin clock: robot motion only, plus a short beat per pause."""
    racks: dict[str, list] = {}
    for r in plan["tip_racks"]:
        racks.setdefault(r["tips"], []).append(r["slot"])
    used = {t: 0 for t in racks}
    ops = {op["id"]: op for op in plan["ops"]}
    mix_z = {}          # group -> mix heights in the order the simulator logs them (before, then after, per transfer)
    push = {}           # group -> push-out per transfer, in dispense order
    for op in plan["ops"]:
        if op["op"] == "group":
            mix_z[op["id"]] = [tr["asp_z"] for tr in op["transfers"]
                               for k in ("mix_before", "mix_after") if tr.get(k)]
            push[op["id"]] = [tr.get("push_out") for tr in op["transfers"]]
    mixes_seen: dict = {}
    disps_seen: dict = {}
    out, t = [], 0.0
    for e in sim.events:
        p, ct = e["params"], e["commandType"]
        dur = e["completedAt"] - e["startedAt"]
        ev = {"t0": round(t, 2)}
        if ct == "waitForResume":
            op = next((o for o in plan["ops"] if o["op"] == "pause" and o["step"] == p.get("step")), None)
            ev.update(type="pause", text=(op or {}).get("text", p.get("message", "")),
                      offdeck_min=(op or {}).get("minutes"), step=p.get("step"))
            dur = PAUSE_SHOW_S
        elif ct == "pickUpTip":
            tt = p["tipRack"]
            n = used[tt]
            used[tt] += 1
            ev.update(type="pick", tips=tt, slot=racks[tt][n // 12], col=n % 12 + 1, group=p["group"],
                      step=p["step"])
        elif ct in ("aspirate", "dispense"):
            ev.update(type=ct[:4], lw=p["labware"], slot=_slot_for(plan, p["labware"]), col=p["col"],
                      off=p["off"], vol=p["volume"], group=p["group"], z=p["z"])
            if ct == "dispense":
                k = disps_seen.get(p["group"], 0)
                disps_seen[p["group"]] = k + 1
                po = push.get(p["group"], [])
                if k < len(po) and po[k] is not None:
                    ev["push_out"] = po[k]
        elif ct == "mix":
            ev.update(type="mix", lw=p["labware"], slot=_slot_for(plan, p["labware"]), col=p["column"],
                      off=p.get("off", 0), vol=p["volume"], reps=p["repetitions"], group=p.get("group"))
            k = mixes_seen.get(p.get("group"), 0)
            mixes_seen[p.get("group")] = k + 1
            zs = mix_z.get(p.get("group"), [])
            if k < len(zs):
                ev["z"] = zs[k]
            if plan["assay"] != "dye":
                ev["push_out"] = 0.0    # the assay files mix with their own loop, push_out 0 on every cycle
        elif ct == "dropTipInPlace":
            ev.update(type="drop", slot=L.TRASH_SLOT, group=p["group"])
        else:
            continue
        t += dur
        ev["t1"] = round(t, 2)
        out.append(ev)
    steps = []
    for op in plan["ops"]:
        if op["op"] != "group":
            continue
        evs = [e for e in out if e.get("group") == op["id"]]
        if evs:
            steps.append({"id": op["id"], "step": op["step"], "note": op.get("note", ""),
                          "t0": evs[0]["t0"], "t1": evs[-1]["t1"]})
    return out, steps


def _initial(plan: dict, sim0: Sim) -> list:
    return [[lw, w, round(x.vol, 1), colour(x.vol, x.s)] for (lw, w), x in sorted(sim0.W.items()) if x.vol > 0]


def _updates(sim: Sim, ev_index: dict) -> tuple[list, list]:
    wells, tips = [], []
    for tr in sim.trace:
        i = ev_index.get(tr["event"])
        if i is None:
            continue
        wells.append([i, [[lw, w, round(v, 1), colour(v, s)] for lw, w, v, s in tr["wells"]]])
        if tr["tips"] is not None:
            tips.append([i, [[round(v, 1), colour(v, s)] for v, s in tr["tips"]]])
    return wells, tips


def _variant(plan: dict, seed: int, faults: list, label: str, ev_index: dict, days=None) -> dict:
    sim = Sim(plan, seed=seed, faults=faults)
    sim.trace = []
    sim.run(days=days)
    wells, tips = _updates(sim, ev_index)
    v = {"label": label, "wells": wells, "tips": tips}
    if faults:
        v["fault"] = faults[0].get("where", "")
    if plan["assay"] == "dye":
        clean = Sim(plan, seed=seed).run()
        # one reading: truth is judged on the same noisy plate the dye check saw (as in dyecheck.make_dye_case);
        # a second reader() call draws fresh noise and can flip a pale well
        reads = sim.reader({})
        found = dyecheck.find_fault(plan, reads, sim.camera(lws=("plate96", "deep96")))
        clean_reads = clean.reader({})
        truth = []
        for w in plan["assay_map"]:
            vf, vc = sim.W[("plate96", w)].vol, clean.W[("plate96", w)].vol
            af, ac = reads[w]["abs"], clean_reads[w]["abs"]
            if abs(vf - vc) > 0.15 * max(vc, 1e-9) or abs(af - ac) > max(0.15 * ac, dyecheck.PALE_FLOOR):
                truth.append(w)
        v["flagged"] = found["suspect_wells"]
        v["truth"] = sorted(truth, key=L.well_key) if faults else []
        v["why"] = found["rationale"]
    return v


def _dye_faults(plan: dict) -> list[tuple[str, dict]]:
    sites = eligible_fault_sites(plan, steps=tuple(dict.fromkeys(o["step"] for o in plan["ops"] if o["op"] == "group")))

    def pick(step, ch, src_col=None, dst_col=None, dst_lw=None):
        for s in sites:
            if s["step"] == step and s["channel"] == ch and (src_col is None or s["src"]["col"] == src_col) \
                    and (dst_col is None or s["dst"]["col"] == dst_col) and (dst_lw is None or s["dst"]["lw"] == dst_lw):
                return {"type": "missed_transfer", "group": s["group"], "transfer": s["transfer"], "channel": ch,
                        "step": step, "where": dyecheck.describe(s)}
        return None

    in_plate = plan["config"].get("dye_layout") == "plate"
    lw = "plate96" if in_plate else "deep96"
    cand = [("Missed carry, row H", pick("serial_dilution", 7, src_col=10, dst_col=9)),
            ("Missed water, row C", pick("diluent", 2, dst_col=7)),
            ("Missed dye stroke, row E", pick("compound_prep", 4, dst_lw=lw))]
    if in_plate:
        cand.append(("Missed waste stroke, row B", pick("serial_dilution", 1, dst_lw="res12")))
    else:
        cand.append(("Missed stamp, row D", pick("stamp", 3, dst_col=6)))
    return [(k, f) for k, f in cand if f]


def _assay_faults(plan: dict, days=None) -> list[tuple[str, dict]]:
    """One missed serial carry on test-1 series 1 (row B), mid-curve."""
    for op in plan["ops"]:
        if op["op"] == "group" and op["step"] == "serial_dilution" and (days is None or op.get("day", 1) in days):
            tr = op["transfers"][0]
            if tr["dst"]["col"] == 6:
                site = {"group": op["id"], "transfer": 0, "channel": 1, "step": op["step"], "src": tr["src"],
                        "dst": tr["dst"]}
                return [("Missed carry, row B (test-1)",
                         {"type": "missed_transfer", "group": op["id"], "transfer": 0, "channel": 1,
                          "where": dyecheck.describe(site)})]
    return []


def export(plan: dict, twin_id: str, protocol_file: str, days=None, part: str = "", seed: int = 2026) -> dict:
    base = Sim(plan, seed=seed)
    base.trace = []
    base.run(days=days)
    events, steps = _events(plan, base)
    # map simulator event index -> twin event index
    ev_index, j = {}, 0
    for i, e in enumerate(base.events):
        if e["commandType"] in ("waitForResume", "pickUpTip", "aspirate", "dispense", "mix", "dropTipInPlace"):
            ev_index[i] = j
            j += 1
    title, sub = _title(plan, part)
    used_lw = {e["lw"] for e in events if e.get("lw")}
    deck = [{"slot": _slot_for(plan, lw), "kind": lw, "label": {
        "res12": "Reservoir", "plate96": "Plate" if plan["assay"] == "dye" else "Assay plate",
        "plate384": "Assay plate (384)", "deep96": "Dilution plate", "pcr96": "Compound stocks",
        "plate96s": "Standards plate"}[lw]} for lw in sorted(used_lw)]
    tip_types = {e["tips"] for e in events if e["type"] == "pick"}
    deck += [{"slot": r["slot"], "kind": "tips", "tips": r["tips"], "label": f"Tips {L.TIPS[r['tips']]['max_ul']:g} uL"}
             for r in plan["tip_racks"] if r["tips"] in tip_types]
    deck.append({"slot": L.TRASH_SLOT, "kind": "trash", "label": "Trash"})
    sim0 = Sim(plan, seed=seed)
    variants = {"clean": _variant(plan, seed, [], "Clean run", ev_index, days)}
    faults = _dye_faults(plan) if plan["assay"] == "dye" else _assay_faults(plan, days)
    for k, (label, f) in enumerate(faults):
        variants[f"fault{k + 1}"] = _variant(plan, seed, [f], label, ev_index, days)
    liquids = []
    for w, r in plan.get("reservoir", {}).items():
        liquids.append({"where": f"Reservoir {w}", "what": r["contents"], "uL": r["load_uL"]})
    for w in plan.get("reservoir_empty", []):
        liquids.append({"where": f"Reservoir {w}", "what": "empty (waste)", "uL": 0})
    return {
        "schema": "flexbench.twin/1", "id": twin_id, "title": title, "subtitle": sub,
        "assay": plan["assay"], "fmt": plan["fmt"], "protocol_file": protocol_file,
        "pipette": L.PIPETTES[plan["pipette"]]["load_name"],
        "main_plate": plan["plate_lw"], "deck": deck, "liquids": liquids,
        "seconds": events[-1]["t1"] if events else 0.0, "events": events, "steps": steps,
        "initial": _initial(plan, sim0), "variants": variants,
        "status": "Simulated: timing model, not the robot's clock. No robot has run this yet.",
    }


TWINS = [
    ("dye_plate", "dye", "96", "p1000", {"dye_layout": "plate"}, None, "", "dye_96_p1000.py"),
    ("dye_deepwell", "dye", "96", "p1000", {"dye_layout": "deep_well"}, None, "", "dye_96_p1000_deepwell.py"),
    ("ip1_96", "ip1", "96", "p1000", {}, None, "", "ip1_96_p1000.py"),
    ("camp_gs_96", "camp_gs", "96", "p1000", {}, None, "", "camp_gs_96_p1000.py"),
    ("camp_gi_96", "camp_gi", "96", "p1000", {}, None, "", "camp_gi_96_p1000.py"),
    ("barr_day1", "barr", "96", "p1000", {}, [1], "day 1", "barr_96_p1000_day1.py"),
    ("barr_day2", "barr", "96", "p1000", {}, [2], "day 2", "barr_96_p1000_day2.py"),
    ("ip1_384", "ip1", "384", "p50", {}, None, "", "ip1_384_p50.py"),
    ("camp_gs_384", "camp_gs", "384", "p50", {}, None, "", "camp_gs_384_p50.py"),
    ("camp_gi_384", "camp_gi", "384", "p50", {}, None, "", "camp_gi_384_p50.py"),
]


def export_all(out_dir: pathlib.Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    index, plans = [], {}
    for tid, assay, fmt, pip, extra, days, part, pfile in TWINS:
        key = (assay, fmt, pip, tuple(sorted(extra.items())))
        if key not in plans:
            plans[key] = build(Config(assay=assay, fmt=fmt, pipette=pip, **extra))
        tw = export(plans[key], tid, f"protocols/{pfile}", days=days, part=part)
        (out_dir / f"{tid}.json").write_text(json.dumps(tw, separators=(",", ":")))
        index.append({"id": tid, "title": tw["title"], "subtitle": tw["subtitle"], "seconds": tw["seconds"],
                      "variants": {k: v["label"] for k, v in tw["variants"].items()}})
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    export_flow(out_dir)
    return index


# ---------------------------------------------------------------- material flow
FLOW_LABEL = ("SIMULATED: volumes from the simulator's clean run (pipetting noise included); tips and labware from "
              "the twin's command list. Nothing here was measured.")


def protocol_loads(path) -> list:
    """LIQUIDS of a rendered protocol file ([role, well, name, uL] rows, the loads the App shows), read as a literal."""
    path = pathlib.Path(path)
    if not path.exists():
        return []
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == "LIQUIDS":
            return [list(x) for x in ast.literal_eval(node.value)]
    return []


def _wells(ws) -> str:
    ws = sorted(ws, key=L.well_key)
    return ", ".join(ws) if len(ws) <= 4 else f"{len(ws)} wells, {ws[0]} to {ws[-1]}"


def material_flow(tw: dict, loads: list | None = None) -> dict:
    """What goes onto the deck and what leaves it in one twin export (clean run). loads: the protocol file's
    LIQUIDS rows, for the names of every loaded well (the twin's own liquids name the reservoir only). Only labware on
    this run's deck counts: a 2-day plan's initial wells also list the other day's labware."""
    on_deck = {d["kind"] for d in tw["deck"] if d["kind"] not in ("tips", "trash")}
    init = {(lw, w): v for lw, w, v, _c in tw["initial"] if lw in on_deck}
    final = dict(init)
    for _i, ups in tw["variants"]["clean"]["wells"]:
        for lw, w, v, _c in ups:
            if lw in on_deck:
                final[(lw, w)] = v
    labels = {d["kind"]: d["label"] for d in tw["deck"] if d["kind"] not in ("tips", "trash")}
    slots = {d["kind"]: d["slot"] for d in tw["deck"] if d["kind"] not in ("tips", "trash")}
    names = {("res12", x["where"].split()[-1]): x["what"] for x in tw["liquids"]}
    for role, well, name, _v in loads or []:
        names.setdefault((role, well), name)
    waste = {("res12", x["where"].split()[-1]) for x in tw["liquids"] if str(x["what"]).startswith("empty")}
    groups: dict = {}
    for (lw, w), v in init.items():
        if v > 0:
            g = groups.setdefault((lw, names.get((lw, w), "liquid")), {"wells": [], "uL": 0.0})
            g["wells"].append(w)
            g["uL"] += v
    reagents = [{"labware": lw, "label": labels.get(lw, lw), "name": n, "where": _wells(g["wells"]),
                 "uL": round(g["uL"], 1)} for (lw, n), g in sorted(groups.items(), key=lambda kv: -kv[1]["uL"])]
    picks = [e for e in tw["events"] if e["type"] == "pick"]
    tips = []
    for tt in sorted({e["tips"] for e in picks}, key=lambda x: int(x[1:])):
        cols = sum(e["tips"] == tt for e in picks)
        racks = sum(1 for d in tw["deck"] if d["kind"] == "tips" and d.get("tips") == tt)
        tips.append({"tips": tt, "racks": racks, "columns": cols, "count": 8 * cols})
    used_lw = [d for d in tw["deck"] if d["kind"] not in ("tips", "trash")]
    labware_in = [{"kind": d["kind"], "label": d["label"], "slot": d["slot"],
                   "filled": any(v > 0 for (lw, _w), v in init.items() if lw == d["kind"])} for d in used_lw]
    plates, leftover, waste_out = [], [], []
    for lw in [d["kind"] for d in used_lw]:
        vols = {w: v for (l2, w), v in final.items() if l2 == lw and v > 0.05}
        if lw != "res12":            # every plate leaves the deck with what it holds
            plates.append({"kind": lw, "label": labels.get(lw, lw), "slot": slots.get(lw), "wells": len(vols),
                           "uL": round(sum(vols.values()), 1),
                           "loaded_with_liquid": any(v > 0 for (l2, _w), v in init.items() if l2 == lw)})
            continue
        for w, v in sorted(vols.items(), key=lambda kv: L.well_key(kv[0])):
            row = {"labware": lw, "label": labels.get(lw, lw), "where": w, "name": names.get((lw, w), ""),
                   "uL": round(v, 1)}
            (waste_out if (lw, w) in waste else leftover).append(row)
    drops = sum(1 for e in tw["events"] if e["type"] == "drop")
    operator = [{"step": e.get("step"), "text": e.get("text", ""), "offdeck_min": e.get("offdeck_min")}
                for e in tw["events"] if e["type"] == "pause"]
    return {"id": tw["id"], "title": tw["title"], "protocol_file": tw["protocol_file"],
            "in": {"reagents": reagents, "tips": tips, "labware": labware_in},
            "out": {"plates": plates, "tips_to_trash": 8 * drops, "waste": waste_out, "leftover": leftover},
            "operator": operator,
            "balance": {"in_uL": round(sum(init.values()), 1), "out_uL": round(sum(final.values()), 1)}}


def export_flow(out_dir, proto_root=None) -> dict:
    """Write flow.json (material flow per twin) from the twin exports already in out_dir."""
    out_dir = pathlib.Path(out_dir)
    root = pathlib.Path(proto_root) if proto_root else pathlib.Path(__file__).resolve().parent.parent
    order = [t[0] for t in TWINS]
    flows = {}
    for tid in order + sorted(p.stem for p in out_dir.glob("*.json")
                              if p.stem not in order and p.stem not in ("index", "flow", "geometry", "layout")):
        f = out_dir / f"{tid}.json"
        if not f.exists():
            continue
        tw = json.loads(f.read_text())
        if tw.get("schema") != "flexbench.twin/1":
            continue
        flows[tid] = material_flow(tw, protocol_loads(root / tw["protocol_file"]))
    doc = {"schema": "flexbench.flow/1", "label": FLOW_LABEL, "flows": flows}
    (out_dir / "flow.json").write_text(json.dumps(doc, indent=1, ensure_ascii=True) + "\n")
    return doc
