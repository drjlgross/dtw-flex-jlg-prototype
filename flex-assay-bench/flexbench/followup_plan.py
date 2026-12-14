"""The follow-up plan, pure side: the condition, hand recipes, tips, the plan, its protocol, checks and deck sheet.

What it is: everything between a recorded decision and an engine-checked protocol, as functions over plan dicts
(opentrons runs only in engine_record): ONE extra experiment on NEW plates with fresh cells beside bridging
controls (vehicle, a reference bridge at the main top dose, donor-only, standards), one tip rack per
size with its first column patched into the protocol (TIP_START) and checked against the engine's pickUpTip
wells. Volumes, heights and mixes come from the main plan.
What it is not: no campaign files (followup), no robot traffic (followup_run), no report (followup_report).
design, checks, render_flex and engine are called, never changed.

Interface (underscore names are private; every Refusal ends "Nothing was sent to the robot."):
  COLS, STD_COLS, STD_NEG_COL, BRIDGE_ROWS, COND_ROWS, STEP1, TOTAL_UL, MIN_TAKE_UL, GRID_UL, EXACT, MAX_ERR,
    TIP_MODES, REAL_TIP_MODES, GROUPS
  snap(x) -> float; reference_only(plan) -> compound; intermediate_mM(main, final_uM) -> float
  hand_recipe(master_mM, target_mM) -> [{take_uL, from, dmso_uL, total_uL, conc_mM, error}, ...]
  choose(main, decision) -> {kind, well (repeat only), compound, final_uM, final_uM_asked, intermediate_mM, why}
  bridge_anchors(main, decision, bridge_uM) -> [well, ...] (decision: validated, or a record holding one)
  tips_used_from_log(doc, main) -> {"t50": 16, ...}
  resolve_tips(main, need, mode, starts=None, doc=None) -> {mode, observed, tip_start, racks, remove_slots};
    mode is a TIP_MODES name ("run_log", not the CLI's "run-log"); starts {"t50": ("A2", 5), ...} for operator
  trough_uL(h) -> uL one trough holds up to h mm; trough_loads(plan, lift_mm=0.0) -> {"A1": uL, ...}: finalize's
    loads with a dead volume that keeps 0.5 mm of liquid over the tips at Raise heights lift_mm
  followup_plan(main, chosen, bridge_uM, lift_mm=0.0) -> plan with finalize's own tip racks
  resolve(main, decision_rec, tips_mode, *, main_plan_sha256, decision_sha256, starts=None, main_doc=None,
    master_uL=None, lift_mm=0.0) -> (resolved, plan); the plan then carries the resolved racks, tip_start and followup
  tag_of(resolved) -> "fu01-" + sha256_obj(the record minus tag, protocol_file, protocol_name)[:8], as resolve
    makes it; names_ok(resolved) -> protocol_file "followup_..._<tag>.py" and protocol_name holding the tag
  patch_tip_start(text, tip_start, tip_lines) -> text; render_followup(plan, resolved) -> protocol text
  expected_picks(plan), engine_picks(analysis) -> [[slot, well], ...]
  engine_record(protocol_path, plan_path, analysis_out=None) -> the engine_check record (ok False, not an
    exception, when opentrons cannot analyze the file)
  deck_sheet(resolved, plan, campaign_dir, operator_ok=None, main_values=None) -> text; operator_ok is the code of
    the protocol bytes written (prepare passes sha256[:12]); without it, sha256(render_followup(plan, resolved))[:12];
    main_values: the main run's App values from its log, as prepare prints them
"""
from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import pathlib
import shlex
import subprocess

from . import engine, render_flex
from . import labware as L
from .checks import finalize
from .design import (ABOVE_LIQUID_MM, ASP_Z, DEAD_DEEP_UL, DEAD_PCR_UL, DEAD_RES_UL, DISP_Z_CONTACT, Config, OpBuilder,
                     xfer)
from .followup_io import (FIXTURE_NOTE, REAL_TIP_MODES, SCHEMAS, TIP_MODES, Refusal, evidence_of, labeled, now,
                          read_json, sha256_file, sha256_obj, write_replace)
from .robot import TERMINAL
from .sim import nominal_run

COLS = {"vehicle": 2, "bridge": 3, "donor_only": 4}
STD_COLS = (2, 3)
STD_NEG_COL = 4
BRIDGE_ROWS = "ABCD"
COND_ROWS = "EFGH"
STEP1 = ((10.0, 90.0), (5.0, 95.0), (5.0, 195.0))     # 1:10, 1:20, 1:40
TOTAL_UL = (100.0, 200.0)
MIN_TAKE_UL = 5.0
GRID_UL = 0.5
EXACT = 0.001
MAX_ERR = 0.01
GROUPS = ("vehicle", "reference_bridge", "condition", "donor_only")

_NS = "Nothing was sent to the robot."
_KEEP = ("schema", "config", "assay", "fmt", "pipette", "kit", "kit_not_in_manual", "target", "volumes_uL",
         "dilution", "plate_lw", "conc_snapshot", "hand_standard")
_RES = {"buffer": 1, "diluent": 2, "cells": 3, "acceptor": 4, "donor": 5, "ldb": 6}    # design.build's troughs
_LW = ("pcr96", "deep96", "res12", "plate96", "plate96s")       # the labware the protocol loads, in its order
_SIZES = ("t50", "t200", "t1000")
_STEP1_LEFT_UL = 10.0                                           # a step-1 tube keeps this much after step 2
_CHANNELS = 8                                                   # the 8-channel pipette draws on one trough at once
_MIX_STEP_UL, _MIX_MIN_UL = 10.0, 50.0                          # the capped cells mix: 10 uL steps, 50 uL or more
_NAMED = ("tag", "protocol_file", "protocol_name")              # what the tag names, so outside its hash
_OVER_TIP_MM = 0.5                                              # liquid kept over a trough tip at its last draw
# one trough of nest_12_reservoir_15ml (opentrons_shared_data v3 innerLabwareGeometry), floor up: bottom and top
# height (mm), then its x and y (mm) at the bottom and at the top of the section
_TROUGH = ((0.0, 2.05, 1.87, 64.45, 7.95, 70.53), (2.05, 26.85, 7.95, 70.53, 8.35, 71.25))
_EXEC_ANCHOR = "    used = {t: 0 for t in tip_cols}\n"
_EXEC_PATCHED = "    used = {t: TIP_START.get(t, 0) for t in tip_cols}\n"
_OPS_ANCHOR = "OPS = json.loads("
_TIPS_ANCHOR = "# Tips: full racks; the protocol takes tips from column 1 of each rack onward.\n"
_LPC_NOTE = ("Labware Position Check on a partly used rack is not verified on hardware: the App's check may reach "
             "for column 1, which is empty.", "Do the first run with partly used racks in practice mode.",
             "A real run needs tips mode fresh or operator, set by prepare before the first upload; once a step has an "
             "upload it is frozen, so start a new campaign folder (followup init with this folder's step-00 plan and "
             "intake, then decide, prepare and check there).",
             "Partly used racks serve one run: a practice run takes tips too.")


def snap(x: float) -> float:
    return float(f"{x:.3g}")


def _snap_up(x: float) -> float:
    """The smallest 3-significant-figure value at or above x > 0 (0.03125 -> 0.0313)."""
    step = 10.0 ** (math.floor(math.log10(x)) - 2)
    return snap(math.ceil(x / step - 1e-9) * step)


def _g(x: float) -> str:
    return f"{x:g}"


def reference_only(plan: dict) -> str:
    got = (plan.get("assay"), plan.get("fmt"), plan.get("pipette"))
    if got != ("ip1", "96", "p1000"):
        raise Refusal("not_built", f"the follow-up is built for ip1/96/p1000 plans only, not {'/'.join(map(str, got))}."
                                   f" {_NS}")
    ref = (plan.get("target") or {}).get("reference")
    others = {f"{r.get('compound')} ({r.get('role')})" for r in plan.get("rows") or []
              if r.get("role") != "vehicle" and (r.get("role"), r.get("compound")) != ("reference", ref)}
    doses = [m.get("compound") for m in (plan.get("assay_map") or {}).values() if m.get("kind") == "dose"]
    others |= {f"dose wells of {c}" for c in doses if c != ref}
    if not ref or not doses or others:
        raise Refusal("not_reference_only", f"every dose well must hold the reference {ref}; this plan has "
                                            f"{', '.join(sorted(others)) or 'no dose wells'}. {_NS}")
    return ref


def _master_mM(main: dict, ref: str) -> float:
    for c in main["config"].get("compounds") or []:
        if c.get("name") == ref and c.get("master_stock_mM"):
            return float(c["master_stock_mM"])
    raise Refusal("not_reference_only", f"the main plan names no master stock of {ref}. {_NS}")


def _top_dose(main: dict, ref: str) -> float:
    return max(m["final_uM"] for m in main["assay_map"].values() if m.get("kind") == "dose" and m["compound"] == ref)


def intermediate_mM(main: dict, final_uM: float) -> float:
    d = main["dilution"]
    return final_uM * d["compound_factor"] / (d["dmso_working_pct"] / 100.0) / 1000.0


def _best_step(c0: float, target: float, source: str, max_take: float | None = None) -> dict:
    """One hand step from c0 to target (mM): among recipes within EXACT the smallest total wins, then the larger
    take; if none is within EXACT, the smallest error."""
    t_min, exact, best = round(MIN_TAKE_UL / GRID_UL), None, None
    for n in range(round(TOTAL_UL[0] / GRID_UL), round(TOTAL_UL[1] / GRID_UL) + 1):     # totals in grid units
        t_max = n if max_take is None else min(n, math.floor(max_take / GRID_UL + 1e-9))
        ideal = target / c0 * n
        for t in sorted({min(max(math.floor(ideal), t_min), t_max), min(max(math.ceil(ideal), t_min), t_max)}):
            if t < t_min:
                continue
            take, total = t * GRID_UL, n * GRID_UL
            err = c0 * take / total / target - 1.0
            if abs(err) <= EXACT and (exact is None or (total, -take) < exact[0]):
                exact = ((total, -take), take, total, err)
            if best is None or (abs(err), total, -take) < best[0]:
                best = ((abs(err), total, -take), take, total, err)
    _, take, total, err = exact or best
    return {"take_uL": take, "from": source, "dmso_uL": total - take, "total_uL": total, "conc_mM": c0 * take / total,
            "error": round(err, 6) + 0.0}


def _floor_mM(master_mM: float) -> float:
    """The weakest intermediate 2 hand steps make: master / 1600 (1:40, then 5 uL into 200 uL)."""
    return master_mM * STEP1[-1][0] / sum(STEP1[-1]) * MIN_TAKE_UL / TOTAL_UL[1]


def hand_recipe(master_mM: float, target_mM: float) -> list[dict]:
    """Hand dilution of the master stock in DMSO into a tube: one step within MAX_ERR, else step 1 the
    first of STEP1 whose step 2 lands within MAX_ERR and leaves 10 uL in the step-1 tube."""
    floor_mM = _floor_mM(master_mM)
    if not (math.isfinite(target_mM) and floor_mM * (1 - 1e-9) <= target_mM <= master_mM * (1 + 1e-9)):
        raise Refusal("hand_recipe_out_of_range", f"a {_g(target_mM)} mM intermediate is outside what 1 or 2 hand "
                                                  f"dilutions of the {_g(master_mM)} mM master make ({_g(floor_mM)} to "
                                                  f"{_g(master_mM)} mM). {_NS}")
    source = f"master {_g(master_mM)} mM"
    one = _best_step(master_mM, target_mM, source)
    if abs(one["error"]) <= MAX_ERR:
        return [one]
    for take1, dmso1 in STEP1:
        c1 = master_mM * take1 / (take1 + dmso1)
        two = _best_step(c1, target_mM, f"step 1 tube {_g(c1)} mM", max_take=take1 + dmso1 - _STEP1_LEFT_UL)
        if abs(two["error"]) <= MAX_ERR:
            return [{"take_uL": take1, "from": source, "dmso_uL": dmso1, "total_uL": take1 + dmso1, "conc_mM": c1,
                     "error": 0.0}, two]
    raise Refusal("hand_recipe_inexact", f"no hand dilution of 1 or 2 steps lands within {_g(MAX_ERR * 100)} percent "
                                         f"of {_g(target_mM)} mM. {_NS}")


def choose(main: dict, decision: dict) -> dict:
    """The condition the follow-up tests, from a validate_decision() decision. A new concentration is snapped to 3
    significant figures, upward when snapping alone would put it under the hand-dilution floor and the ask is not."""
    ref = reference_only(main)
    nxt = decision.get("next") or {}
    if nxt.get("type") == "repeat":
        well = str(nxt.get("well") or "").strip().upper()
        m = main["assay_map"].get(well) or {}
        if m.get("kind") != "dose" or m.get("compound") != ref:
            raise Refusal("repeat_not_dose", f"repeat {well or '(no well)'}: that well is "
                                             f"{m.get('kind', 'not on the main map')} ({m.get('compound')}), not a "
                                             f"dose well of {ref}. {_NS}")
        chosen = {"kind": "repeat", "well": well, "compound": ref, "final_uM": m["final_uM"],
                  "final_uM_asked": m["final_uM"]}
    elif nxt.get("type") == "new_concentration":
        asked = float(nxt["final_uM"])
        final = snap(asked)
        try:
            low = _floor_mM(_master_mM(main, ref)) * (1 - 1e-9)
        except Refusal:
            low = 0.0               # no master stock: hand_recipe below refuses it, as before
        if intermediate_mM(main, final) < low <= intermediate_mM(main, asked):     # snapped under the floor
            final = _snap_up(asked)
        chosen = {"kind": "new_concentration", "compound": ref, "final_uM": final, "final_uM_asked": asked}
    else:
        raise Refusal("decision_no_next", f"the decision asks for no extra experiment (next {nxt.get('type')!r}). "
                                          f"{_NS}")
    chosen["intermediate_mM"] = intermediate_mM(main, chosen["final_uM"])
    try:
        hand_recipe(_master_mM(main, ref), chosen["intermediate_mM"])
    except Refusal as e:
        raise Refusal(e.code, f"{_g(chosen['final_uM'])} uM final: {e.msg}") from None
    chosen["why"] = decision.get("rationale", "")
    return chosen


def bridge_anchors(main: dict, decision: dict, bridge_uM: float) -> list[str]:
    """Main dose wells of the reference at bridge_uM minus the decision's suspect and exclude wells, plate order."""
    d = decision["decision"] if isinstance(decision.get("decision"), dict) else decision
    drop = {str(w).strip().upper() for k in ("suspect_wells", "exclude_wells") for w in d.get(k) or []}
    ref = main["target"]["reference"]
    return sorted((w for w, m in main["assay_map"].items() if m.get("kind") == "dose" and m.get("compound") == ref
                   and math.isclose(float(m.get("final_uM", 0.0)), bridge_uM, rel_tol=1e-9) and w not in drop),
                  key=L.well_key)


def _main_racks(main: dict) -> dict:
    out: dict = {}
    for r in main.get("tip_racks") or []:
        out.setdefault(r["tips"], []).append(r)
    return out


def tips_used_from_log(doc: dict, main: dict) -> dict:
    """Tip columns per size the main run took, from its robot.pull_run document; refused unless the log is
    complete, the run finished, every pick succeeded and the picks are columns 1, 2, ... of the main racks."""
    def unsure(why: str) -> Refusal:
        return Refusal("tips_ambiguous", f"the main run log cannot say which tips are left: {why}. Use --tips fresh or "
                                         f"name the start columns at the deck (--tips operator). {_NS}")

    data = doc.get("data") or {}
    if (doc.get("pulled") or {}).get("complete") is not True:
        raise unsure("the pulled log is not complete")
    if data.get("status") not in TERMINAL:
        raise unsure(f"the run is {data.get('status')!r}, not finished")
    where = {lw.get("id"): (lw.get("loadName"), (lw.get("location") or {}).get("slotName"))
             for lw in data.get("labware") or []}
    racks = _main_racks(main)
    size_of = {(r["load_name"], r["slot"]): t for t, rs in racks.items() for r in rs}
    used = dict.fromkeys(racks, 0)
    for c in (doc.get("commands") or {}).get("data") or []:
        if c.get("commandType") != "pickUpTip":
            continue
        p = c.get("params") or {}
        lw = where.get(p.get("labwareId"))
        if c.get("status") != "succeeded" or lw not in size_of:
            raise unsure(f"pickUpTip {c.get('id')} is {c.get('status')!r} on {lw or 'unlisted labware'}")
        t, k = size_of[lw], used[size_of[lw]]
        want = (racks[t][k // 12]["slot"] if k // 12 < len(racks[t]) else None, f"A{k % 12 + 1}")
        if (lw[1], p.get("wellName")) != want:
            raise unsure(f"{t} pick {k + 1} was {lw[1]} {p.get('wellName')}, not {want[0]} {want[1]}")
        used[t] = k + 1
    return used


def resolve_tips(main: dict, need: dict, mode: str, starts: dict | None = None, doc: dict | None = None) -> dict:
    """One rack per tip size the follow-up uses, in a main-plan rack slot of that size, and its first column."""
    if mode not in TIP_MODES:
        raise Refusal("tips_mode_bad", f"tips mode {mode!r} is not one of {', '.join(TIP_MODES)}. {_NS}")
    sizes, racks, starts = [t for t in _SIZES if need.get(t)], _main_racks(main), dict(starts or {})
    if mode == "operator" and set(starts) != set(sizes):
        raise Refusal("tips_bad_start", f"--tip-start names {', '.join(sorted(starts)) or 'no size'}; it needs one "
                                        f"entry per tip size this run uses ({', '.join(sizes)}). {_NS}")
    if mode == "run_log" and doc is None:
        raise Refusal("tips_no_log", f"--tips run-log needs the main run's pulled log in step-00/runs/. {_NS}")
    used = tips_used_from_log(doc, main) if mode == "run_log" else main.get("tip_columns") or {}
    out = []
    for t in sizes:
        have, k = racks.get(t) or [], int(used.get(t, 0))
        if mode == "operator":
            slot, col = starts[t]
            rack = next((r for r in have if r["slot"] == str(slot).strip().upper()), None)
            if rack is None or isinstance(col, bool) or not isinstance(col, int) or not 1 <= col <= 12:
                raise Refusal("tips_bad_start", f"{t} start {slot}:{col}: the slot must hold a {t} rack in the main "
                                                f"plan ({', '.join(r['slot'] for r in have)}), column 1-12. {_NS}")
            start = col - 1
        elif have and mode == "fresh":
            rack, start = have[0], 0
        elif k // 12 < len(have):
            rack, start = have[k // 12], k % 12
        else:
            raise Refusal("tips_exhausted", f"no {t} rack slot of the main plan has columns left. {_NS}")
        if start + need[t] > 12:
            raise Refusal("tips_exhausted", f"the {t} rack in {rack['slot']} from column {start + 1} has {12 - start} "
                                            f"columns; this run needs {need[t]}. Use --tips fresh. {_NS}")
        out.append({"tips": t, "load_name": rack["load_name"], "slot": rack["slot"], "start_column": start + 1,
                    "columns_needed": need[t], "columns_left_after": 12 - start - need[t], "partly_used": start > 0})
    return {"mode": mode, "observed": mode != "plan", "tip_start": {r["tips"]: r["start_column"] - 1 for r in out},
            "racks": out, "remove_slots": [r["slot"] for r in main.get("tip_racks") or []
                                           if r["slot"] not in {x["slot"] for x in out}]}


def _main_op(main: dict, step: str, src: str | None = None) -> dict:
    return next(op for op in main["ops"]
                if op["step"] == step and (src is None or op["transfers"][0]["src"]["lw"] == src))


def _cells_first(plan: dict) -> dict:
    return next(op for op in plan["ops"] if op["step"] == "cells")["transfers"][0]     # the stroke that mixes


def trough_uL(h: float) -> float:
    """What one trough holds up to h mm over its floor (exact for its sections, whose sides are straight)."""
    out = 0.0
    for lo, hi, x0, y0, x1, y1 in _TROUGH:
        t = min(h, hi) - lo
        if t > 0:
            ax, ay = (x1 - x0) / (hi - lo), (y1 - y0) / (hi - lo)
            out += x0 * y0 * t + (x0 * ay + y0 * ax) * t * t / 2 + ax * ay * t ** 3 / 3
    return out


def trough_dead_uL(plan: dict, lift_mm: float = 0.0) -> float:
    """The dead volume a trough keeps: DEAD_RES_UL, or what keeps 0.5 mm of liquid over the highest trough tip
    (asp_z + Raise heights) when that is more."""
    z = max((tr["asp_z"] for op in plan["ops"] if op["op"] == "group" for tr in op["transfers"]
             if tr["src"]["lw"] == "res12"), default=ASP_Z)
    return max(DEAD_RES_UL, math.ceil(trough_uL(z + float(lift_mm or 0.0) + _OVER_TIP_MM)))


def trough_loads(plan: dict, lift_mm: float = 0.0) -> dict:
    """Each trough's load as finalize makes it (its draw plus the dead volume, up to the next 50 uL), with the dead
    volume trough_dead_uL(plan, lift_mm): at lift 0 the same loads as finalize."""
    dead, drawn = trough_dead_uL(plan, lift_mm), nominal_run(plan, infinite=True).drawn
    return {w: round(math.ceil((v + dead) / 50.0) * 50.0, 0) for (lw, w), v in drawn.items() if lw == "res12"}


def _cap_cells_mix(plan: dict, lift_mm: float = 0.0) -> None:
    """The cells mix before the first column leaves the trough its dead volume: per channel at most the largest
    multiple of 10 uL not above (A3 load - dead) / 8, with the main plan's cycles. The A3 load and the dead volume
    are trough_loads' and trough_dead_uL's at this lift (a mix draws nothing from the trough)."""
    tr = _cells_first(plan)
    if not tr.get("mix_before"):
        return
    load, dead = trough_loads(plan, lift_mm)[f"A{_RES['cells']}"], trough_dead_uL(plan, lift_mm)
    cap = math.floor((load - dead) / _CHANNELS / _MIX_STEP_UL + 1e-9) * _MIX_STEP_UL
    if cap < _MIX_MIN_UL:
        raise Refusal("not_built", f"the cells trough A{_RES['cells']} holds {_g(load)} uL, so a mix that leaves its "
                                   f"{_g(dead)} uL is {_g(cap)} uL per channel: the follow-up is built for a "
                                   f"cells mix of {_g(_MIX_MIN_UL)} uL or more. {_NS}")
    cycles, vol = tr["mix_before"]
    tr["mix_before"] = [cycles, min(float(vol), cap)]


def followup_plan(main: dict, chosen: dict, bridge_uM: float, lift_mm: float = 0.0) -> dict:
    """The follow-up plan, finalized; its tip racks are finalize's own until resolve() swaps them. Its
    trough loads keep 0.5 mm of liquid over the tips at Raise heights lift_mm (the main run's, from its log)."""
    ref, d, v, rows8 = reference_only(main), main["dilution"], main["volumes_uL"], L.ROWS[:8]
    factor, top = d["compound_factor"], d["top_col"]
    final = {r: bridge_uM if r in BRIDGE_ROWS else chosen["final_uM"] for r in rows8}
    series = {r: 1 if r in BRIDGE_ROWS else 2 for r in rows8}
    plan = {k: copy.deepcopy(main[k]) for k in _KEEP}
    plan["rows"] = [{"row": r, "compound": ref, "role": "reference", "series": series[r], "idx": series[r] - 1,
                     "intermediate_mM": intermediate_mM(main, final[r]), "working_top_uM": final[r] * factor}
                    for r in rows8]
    dil = {f"{r}{top}": {"compound": ref, "role": "reference", "series": series[r], "col": top,
                         "working_uM": final[r] * factor, "final_uM": final[r]} for r in rows8}
    plan["dilution_map"] = {**dil, **{f"{r}12": copy.deepcopy(main["dilution_map"][f"{r}12"]) for r in rows8}}

    ob = OpBuilder(Config(assay=main["assay"], fmt=main["fmt"], pipette=main["pipette"]), L.PIPETTES[main["pipette"]])
    for src, note in (("pcr96", "tubes R (rows A-D) and F (rows E-H) into the empty prep well"),
                      ("res12", "buffer onto the intermediates, then mix: the main plate's 1:100 prep")):
        op = _main_op(main, "compound_prep", src)
        ob.group("compound_prep", copy.deepcopy(op["transfers"]), tips=op["tips"], note=note)
    cells, cols = _main_op(main, "cells", "res12"), (COLS["vehicle"], COLS["bridge"], COLS["donor_only"])
    mix = cells["transfers"][0].get("mix_before")
    ob.group("cells", [xfer(("res12", _RES["cells"]), ("plate96", c), v["cells"], flow="cells",
                            mix_before=list(mix) if mix and i % 4 == 0 else None, note="empty well")
                       for i, c in enumerate(cols)], tips=cells["tips"], note="fresh cells into columns 2-4")
    ob.group("compound", [xfer(("deep96", top), ("plate96", COLS["bridge"]), v["compound"], disp_z=DISP_Z_CONTACT,
                               note="fresh tips")], note="reference bridge (A-D) and condition (E-H) into column 3")
    after = v["cells"] + v["compound"]
    ob.group("compound", [xfer(("res12", _RES["diluent"]), ("plate96", c), v["compound"], note="matched vehicle",
                               disp_z=L.liquid_height_mm("plate96", after) + ABOVE_LIQUID_MM)
                          for c in (COLS["vehicle"], COLS["donor_only"])],
             note="matched vehicle into the vehicle and donor-only columns")
    std, neg = _main_op(main, "standards", "deep96"), _main_op(main, "standards", "res12")
    std_v, neg_v = std["transfers"][0]["vol"], neg["transfers"][0]["vol"]
    ob.group("standards", [xfer(("deep96", 12), ("plate96s", c), std_v, note="empty wells") for c in STD_COLS],
             tips=std["tips"], note="Std0..Std7 down rows A-H in duplicate, made by hand from the kit's standards")
    ob.group("standards", [xfer(("res12", _RES["buffer"]), ("plate96s", STD_NEG_COL), neg_v, note="buffer only")],
             tips=neg["tips"], note="buffer only: the standard curve's negative control")
    stim = _main_op(main, "stimulate")      # the robot pipettes into the plate next: the seal comes off first
    text = stim["text"].replace("Seal the assay plate", "Seal the NEW assay plate")
    text = text if text != stim["text"] else "NEW assay plate. " + text
    text = (text.replace("Return it to", "Remove the seal, return it to") if "Return it to" in text
            else text + " Remove the seal before you resume.")
    ob.pause("stimulate", text, stim.get("minutes"), stim.get("where", ""), day=stim.get("day", 1))

    def reagent(key: str, vol: float, targets: list, note: str) -> None:
        ob.group("detection", [xfer(("res12", _RES[key]), t, vol, note=note,
                                    disp_z=L.liquid_height_mm("plate96", before + vol) + ABOVE_LIQUID_MM)
                               for t, before in targets], note=note)

    acc, std_before = v["acceptor"], [(c, std_v) for c in STD_COLS] + [(STD_NEG_COL, neg_v)]
    reagent("acceptor", acc, [(("plate96", c), after) for c in cols[:2]]
            + [(("plate96s", c), b) for c, b in std_before[:2]], "acceptor conjugate")
    reagent("ldb", acc, [(("plate96", COLS["donor_only"]), after), (("plate96s", STD_NEG_COL), neg_v)],
            "negative controls: Lysis & Detection Buffer instead of acceptor")
    reagent("donor", v["donor"], [(("plate96", c), after + acc) for c in cols]
            + [(("plate96s", c), b + acc) for c, b in std_before], "donor cryptate to every well")
    det = _main_op(main, "detect")          # resumed, the run ends succeeded (P7)
    text = det["text"] if "resume" in det["text"].lower() else det["text"] + " Then resume, so the run ends succeeded."
    ob.pause("detect", text, det.get("minutes"), det.get("where", ""), day=det.get("day", 1))

    am = {f"{r}{COLS['vehicle']}": {"kind": "vehicle", "compound": "vehicle", "role": "vehicle", "final_uM": 0.0,
                                    "group": "vehicle"} for r in rows8}
    for r in rows8:
        am[f"{r}{COLS['bridge']}"] = {"kind": "dose", "compound": ref, "role": "reference", "series": series[r],
                                      "col": COLS["bridge"], "working_uM": final[r] * factor, "final_uM": final[r],
                                      "group": "reference_bridge" if r in BRIDGE_ROWS else "condition"}
        if r in COND_ROWS and chosen["kind"] == "repeat":
            am[f"{r}{COLS['bridge']}"]["repeat_of"] = chosen["well"]
    am.update({f"{r}{COLS['donor_only']}": {"kind": "neg_control", "compound": "vehicle", "final_uM": 0.0,
                                            "group": "donor_only"} for r in rows8})
    am.update({f"standards:{r}{c}": {"kind": "standard", "compound": main["dilution_map"][f"{r}12"]["compound"],
                                     "final_nM": main["dilution_map"][f"{r}12"]["final_nM"]}
               for c in STD_COLS for r in rows8})
    am.update({f"standards:{r}{STD_NEG_COL}": {"kind": "std_neg_control", "compound": "buffer"} for r in rows8})
    plan.update(assay_map=am, reservoir={}, ops=ob.ops)
    _cap_cells_mix(plan, lift_mm)
    finalize(plan)
    for w, x in trough_loads(plan, lift_mm).items():        # more than finalize's only at a raised lift
        plan["reservoir_load_uL"][w] = plan["reservoir"][w]["load_uL"] = x
    bad = [f"{c['name']} ({c['detail']})" for c in plan["checks"] if not c["ok"] and c.get("level", "fail") == "fail"]
    if bad:
        raise Refusal("plan_checks_failed", f"the follow-up plan fails {'; '.join(bad)}. {_NS}")
    return plan


def _available(where: str, load: float, draw: float, dead: float) -> dict:
    return {"where": where, "load_uL": load, "draw_uL": round(draw, 3), "left_uL": round(load - draw, 3),
            "dead_uL": dead, "ok": load - draw >= dead - 1e-6}


def _title_suffix(tag: str, evidence: str) -> str:
    return f"follow-up {tag}" + (" FIXTURE" if evidence == "fixture" else "")


def tag_of(resolved: dict) -> str:
    """The tag a resolved record must carry: "fu01-" + sha256_obj(the record minus tag, protocol_file and
    protocol_name)[:8]. resolve() makes the tag with it, so a record edited after prepare no longer matches."""
    return "fu01-" + sha256_obj({k: v for k, v in resolved.items() if k not in _NAMED})[:8]


def names_ok(resolved: dict) -> bool:
    """protocol_file is followup_..._<tag>.py and protocol_name holds the tag."""
    tag, file, name = (resolved.get(k) for k in _NAMED)
    return (isinstance(tag, str) and tag != "" and isinstance(file, str) and isinstance(name, str)
            and file.startswith("followup_") and file.endswith(f"_{tag}.py") and tag in name)


def resolve(main: dict, decision_rec: dict, tips_mode: str, *, main_plan_sha256: str, decision_sha256: str,
            starts: dict | None = None, main_doc: dict | None = None, master_uL: float | None = None,
            lift_mm: float = 0.0) -> tuple[dict, dict]:
    """(resolved, plan). Same inputs, same tag; any change (tips, decision, the lift the trough
    loads are made for) gives a new tag."""
    if not decision_rec.get("buildable"):
        why = decision_rec.get("refusal") or {}
        msg = str(why.get("msg") or "").removesuffix(f" {_NS}").rstrip(".")
        raise Refusal("decision_unbuildable", f"the decision record is not buildable ({why.get('code')}: {msg}). {_NS}")
    chosen, ref = decision_rec["chosen"], reference_only(main)
    bridge_uM, master, dil = _top_dose(main, ref), _master_mM(main, ref), main["dilution"]
    lift_mm = float(lift_mm or 0.0)
    plan = followup_plan(main, chosen, bridge_uM, lift_mm)
    tips = resolve_tips(main, plan["tip_columns"], tips_mode, starts=starts, doc=main_doc)
    ev, load, bridge_mM = evidence_of(decision_rec), plan["source_load_uL"], intermediate_mM(main, bridge_uM)
    src, prep, res = L.DECK["source"], L.DECK["dilution"], L.DECK["reservoir"]
    tubes = {name: {"for": f"{src} {rows[0]}1-{rows[-1]}1", "target_mM": mM,
                    "need_uL": round(sum(load[f"{r}1"] for r in rows), 3), "steps": hand_recipe(master, mM)}
             for name, rows, mM in (("R", BRIDGE_ROWS, bridge_mM), ("F", COND_ROWS, chosen["intermediate_mM"]))}
    master_need = sum(t["steps"][0]["take_uL"] for t in tubes.values())
    if master_uL is not None and master_uL < master_need:
        raise Refusal("master_short", f"the hand steps take {_g(master_need)} uL of the {_g(master)} mM {ref} master; "
                                      f"{_g(master_uL)} uL is at hand. {_NS}")
    drawn = nominal_run(plan).drawn
    available = ([_available(f"{src} {w}", x, drawn.get(("pcr96", w), 0.0), DEAD_PCR_UL) for w, x in load.items()]
                 + [_available(f"{res} {w}", r["load_uL"], drawn.get(("res12", w), 0.0),
                               trough_dead_uL(plan, lift_mm)) for w, r in plan["reservoir"].items()]
                 + [_available(f"{prep} {r}12", plan["standards_load_uL"], drawn.get(("deep96", f"{r}12"), 0.0),
                               DEAD_DEEP_UL) for r in L.ROWS[:8]])
    mix = next(tr["mix_after"] for op in plan["ops"] if op.get("step") == "compound_prep" for tr in op["transfers"]
               if tr.get("mix_after"))
    condition = {k: chosen[k] for k in ("kind", "well", "compound", "final_uM", "intermediate_mM", "why")
                 if k in chosen}
    bridge = {"compound": ref, "final_uM": bridge_uM, "intermediate_mM": bridge_mM,
              "main_anchor_wells": bridge_anchors(main, decision_rec.get("decision") or {}, bridge_uM)}
    lw = {k: L.LABWARE[k]["load_name"] for k in _LW}
    body = {"schema": SCHEMAS["resolved"], "step": 1, "evidence": ev,
            "label": (decision_rec.get("label") or FIXTURE_NOTE) if ev == "fixture" else None,
            "decision": {"file": "step-01/decision.json", "sha256": decision_sha256,
                         "policy": (decision_rec.get("policy") or {}).get("name")},
            "main_plan": {"file": "step-00/plan.json", "sha256": main_plan_sha256},
            "condition": condition, "bridge": bridge, "tubes": tubes, "master_need_uL": master_need,
            "source": {"slot": src, "load_name": lw["pcr96"], "new": True, "column": 1, "load_uL": max(load.values())},
            "prep": {"slot": prep, "load_name": lw["deep96"], "new": True, "column": dil["top_col"],
                     "stock_uL": dil["stock_uL"], "buffer_uL": dil["buffer_uL"], "mix": mix, "standards_column": 12,
                     "standards_load_uL": plan["standards_load_uL"]},
            "destination": {
                "assay": {"slot": L.DECK["assay"], "load_name": lw["plate96"], "new": True,
                          "columns": {str(COLS["vehicle"]): "vehicle", str(COLS["bridge"]): "A-D reference bridge, "
                                      "E-H condition", str(COLS["donor_only"]): "donor-only"}},
                "standards": {"slot": L.DECK["standards"], "load_name": lw["plate96s"], "new": True,
                              "columns": {**{str(c): "Std0-Std7" for c in STD_COLS}, str(STD_NEG_COL): "buffer only"}}},
            "available": available,
            "reservoir": {w: [r["contents"], r["load_uL"]] for w, r in plan["reservoir"].items()},
            "trough_lift_mm": lift_mm,
            "tips": tips,
            "deck": [[L.DECK[render_flex.ROLE_SLOT[k]], lw[k]] for k in _LW]
            + [[r["slot"], r["load_name"]] for r in tips["racks"]]}
    tag = tag_of(body)
    a, fmt, pip = main["assay"], main["fmt"], main["pipette"]
    resolved = {"schema": body["schema"], "step": 1, "tag": tag, **body,
                "protocol_file": f"followup_{a}_{fmt}_{pip}_{tag}.py",
                "protocol_name": f"flexbench {a} {fmt}-well {_title_suffix(tag, ev)}"}     # render's protocolName
    plan["tip_racks"], plan["tip_start"] = copy.deepcopy(tips["racks"]), dict(tips["tip_start"])
    plan["followup"] = {"step": 1, "tag": tag, "evidence": ev, "main_plan_sha256": main_plan_sha256,
                        "decision_sha256": decision_sha256, "condition": copy.deepcopy(condition),
                        "bridge": copy.deepcopy(bridge),
                        "groups": {g: [w for w, m in plan["assay_map"].items() if m.get("group") == g] for g in GROUPS}}
    return resolved, plan


def patch_tip_start(text: str, tip_start: dict, tip_lines: list[str]) -> str:
    """Our own render() output with each tip size starting at TIP_START[size] (0 = column 1), TIP_START defined
    before OPS, and the header's tip line replaced by tip_lines (each a "# " comment)."""
    for name, anchor in (("executor tip line", _EXEC_ANCHOR), ("OPS line", _OPS_ANCHOR),
                         ("header tip line", _TIPS_ANCHOR)):
        if text.count(anchor) != 1:
            raise Refusal("render_anchor_missing", f"the rendered protocol holds the {name} {anchor.strip()!r} "
                                                   f"{text.count(anchor)} times, not once; no protocol was written. "
                                                   f"{_NS}")
    text = text.replace(_EXEC_ANCHOR, _EXEC_PATCHED)
    text = text.replace(_OPS_ANCHOR, f"TIP_START = {json.dumps(tip_start, sort_keys=True)}\n{_OPS_ANCHOR}")
    return text.replace(_TIPS_ANCHOR, "".join(ln + "\n" for ln in tip_lines))


def _tip_lines(racks: list[dict]) -> list[str]:
    out = []
    for r in racks:
        s = r["start_column"] - 1
        empty = "column 1" if s == 1 else f"columns 1-{s}"
        out.append(f"# Tips: {r['tips']} rack in {r['slot']}, "
                   + (f"first full column {s + 1} ({empty} empty)" if s else "full, first column 1"))
    return out


def render_followup(plan: dict, resolved: dict) -> str:
    tag, ev = resolved["tag"], resolved["evidence"]
    status = (f"follow-up {tag} of main plan {resolved['main_plan']['sha256'][:8]}; engine record: engine_check.json "
              "beside this file; robot runs: dispatch.jsonl")
    status += "; FIXTURE decision, practice only" if ev == "fixture" else ""
    text = render_flex.render(plan, title_suffix=_title_suffix(tag, ev), status=status)
    return patch_tip_start(text, resolved["tips"]["tip_start"], _tip_lines(resolved["tips"]["racks"]))


def expected_picks(plan: dict) -> list[list[str]]:
    """[slot, well] of every tip pickup the rendered protocol makes: one per group, column by column."""
    slots, used, out = {}, dict(plan.get("tip_start") or {}), []
    for r in plan["tip_racks"]:
        slots.setdefault(r["tips"], []).append(r["slot"])
    for op in plan["ops"]:
        if op["op"] == "group":
            t = op["tips"]
            i, rs = used.get(t, 0), slots.get(t) or []
            used[t] = i + 1
            out.append([rs[i // 12] if i // 12 < len(rs) else None, f"A{i % 12 + 1}"])
    return out


def engine_picks(analysis: dict) -> list[list[str]]:
    slot, out = {}, []
    for c in analysis.get("commands") or []:
        p = c.get("params") or {}
        if c.get("commandType") == "loadLabware":
            slot[(c.get("result") or {}).get("labwareId")] = (p.get("location") or {}).get("slotName")
        elif c.get("commandType") == "pickUpTip":
            out.append([slot.get(p.get("labwareId")), p.get("wellName")])
    return out


def engine_record(protocol_path, plan_path, analysis_out=None) -> dict:
    """engine.check (as written and at lift 1.5 mm) plus one analysis for the tip wells, the pipetting command count
    and the runtime parameter defaults. ok = engine ok and the engine's tip wells equal expected_picks(plan)."""
    protocol_path, plan_path = pathlib.Path(protocol_path), pathlib.Path(plan_path)
    plan = read_json(plan_path)
    rec = {"schema": SCHEMAS["engine"], "tag": (plan.get("followup") or {}).get("tag"),
           "protocol_file": protocol_path.name, "protocol_sha256": sha256_file(protocol_path),
           "plan_sha256": sha256_file(plan_path), "opentrons": importlib.metadata.version("opentrons"),
           "checked_at": now()}
    expected = expected_picks(plan)
    try:
        row, a = engine.check(protocol_path, plan), engine.analyze(protocol_path)
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as e:     # recorded; upload then refuses the file
        return {**rec, "engine": {"ok": False, "error": str(e)[-800:]}, "pipetting_commands": None,
                "tips": {"ok": False, "expected": expected, "engine": None}, "runtime_parameters": None,
                "analysis_file": None, "analysis_sha256": None, "ok": False}
    picks = engine_picks(a)
    rec.update(engine=row,
               pipetting_commands=sum(c.get("commandType") in ("aspirate", "dispense") for c in a["commands"]),
               tips={"ok": picks == expected, "expected": expected, "engine": picks},
               runtime_parameters={p.get("variableName"): p.get("default") for p in a.get("runTimeParameters") or []},
               analysis_file=None, analysis_sha256=None)
    if analysis_out is not None:
        rec.update(analysis_file=pathlib.Path(analysis_out).name, analysis_sha256=write_replace(analysis_out, a))
    rec["ok"] = bool(row.get("ok")) and rec["tips"]["ok"]
    return rec


def _recipe_text(steps: list[dict]) -> str:
    return "; then ".join(
        f"{_g(s['take_uL'])} uL {s['from'] if i == 0 else 'of that'} + {_g(s['dmso_uL'])} uL DMSO = {_g(s['total_uL'])}"
        f" uL at {_g(s['conc_mM'])} mM" + (f" ({s['error'] * 100:+.3f} percent)" if s["error"] else "")
        for i, s in enumerate(steps))


def _grid(rack: dict, fresh: bool) -> list[str]:
    """The rack's grid, then what every run takes from it: the protocol is frozen at its first upload, so a
    practice run and the real run take the same columns."""
    s, n = rack["start_column"] - 1, rack["columns_needed"]
    state = ("NEW full rack, first column 1" if fresh else
             f"partly used, first full column {s + 1}" if rack["partly_used"] else "full, first column 1")
    cols, are = (f"column {s + 1}", "is") if n == 1 else (f"columns {s + 1}-{s + n}", "are")
    return [f"{rack['tips']} rack in {rack['slot']} ({state}):", "  column" + "".join(f"{c:>3}" for c in range(1, 13)),
            "        " + "".join(f"{'.' if c < s else 'U' if c < s + n else 'o':>3}" for c in range(12))
            + "      . empty   U this run   o left full",
            f"  Every run of this protocol, practice or real, takes {cols} of the rack in {rack['slot']}: before each "
            f"run put a rack there whose {cols} {are} full."]


def _after(why: str | None, ev: str, d: str, bridge_at: str) -> list[str]:
    """The sheet's last lines after pull, as pull's next line goes on: the reads and the intake of a
    real run; the FIXTURE reads; or, practice only, the report and why no real run follows here."""
    report = f"  python -m flexbench.followup_report --dir {d}"
    if not why:
        return ["  Export both NEW plates' reads (columns plate_id,well,620,665), then make the intake with the NEW "
                "plate ids and the reconciled run id:",
                f"  python -m flexbench.reader_packet --plan {d}/step-01/plan.json --assay-plate-id <NEW id> "
                f"--standards-plate-id <NEW id> --run-id <reconciled run id> --input export.csv --out "
                f"{d}/step-01/intake.json", report]
    if ev == "fixture":
        return ["  The FIXTURE reads (synthetic counts; no plate is read), then the report:",
                f"  python -m flexbench.followup fixture --plan {d}/step-01/plan.json --out {d}/step-01 --seed <n>",
                report]
    way = (f"no follow-up of this decision can be bridged to the main plate (no clean main anchor at {bridge_at}), "
           "and a new campaign from these main records decides the same" if why.startswith("no clean") else
           "a real run needs tips mode fresh or operator: start a new campaign folder (followup init with this "
           "folder's step-00 plan and intake, then decide, prepare --tips fresh and check there)")
    return [f"{report} (its execution section: a practice run gives no intake)", f"  For a real run: {way}."]


def deck_sheet(resolved: dict, plan: dict, campaign_dir, operator_ok: str | None = None,
               main_values: str | None = None) -> str:
    """The operator's sheet; ASCII, every line labeled() with the evidence. operator_ok: the code of the
    protocol bytes written (sha256[:12]); without it, the code of render_followup(plan, resolved). main_values: the
    main run's App values from its log."""
    ev, tag, tips, cond, br = (resolved[k] for k in ("evidence", "tag", "tips", "condition", "bridge"))
    tubes, src, prep, dest, res = (resolved[k] for k in ("tubes", "source", "prep", "destination", "reservoir"))
    d, host = shlex.quote(str(campaign_dir)), "<robot IP>"
    sha12 = operator_ok or hashlib.sha256(render_followup(plan, resolved).encode("utf-8")).hexdigest()[:12]
    stim, det = (next(op for op in plan["ops"] if op["step"] == s) for s in ("stimulate", "detect"))
    fresh, partly, cells = tips["mode"] == "fresh", any(r["partly_used"] for r in tips["racks"]), f"A{_RES['cells']}"
    anchors, bridge_at = br["main_anchor_wells"], f"{_g(br['final_uM'])} uM"
    why = ("a FIXTURE decision never runs in real mode" if ev == "fixture" else f"tips mode {tips['mode']}"
           if tips["mode"] not in REAL_TIP_MODES else f"no clean main anchor at {bridge_at}" if not anchors else None)
    if why:
        mode, mode_why = "practice", f"practice only: {why}"
    else:
        mode, mode_why = "<practice or real>", "practice first, then real" if partly else "practice or real"
    what = f"repeat {cond['well']} at" if cond["kind"] == "repeat" else "new concentration"
    out = [f"FOLLOW-UP {tag}: deck sheet for the operator", f"campaign: {campaign_dir}",
           f"protocol: {resolved['protocol_file']} (\"{resolved['protocol_name']}\")"]
    if ev == "fixture":
        out.append("FIXTURE: the decision came from synthetic counts, not measured data: practice only.")
    sections = [("Decision", [
        f"  {what} {_g(cond['final_uM'])} uM {cond['compound']} (policy {resolved['decision'].get('policy') or '?'})",
        f"  why: {cond['why']}",
        f"  bridge: {br['compound']} {bridge_at} in rows A-D of column {COLS['bridge']} (main plate "
        f"anchors {', '.join(anchors) or 'none left'})",
        *([f"  WARNING: no clean main anchor at {bridge_at} is left, so QC cannot bridge this follow-up to the main "
           "plate: practice only"] if not anchors else [])]), (
        "Hand steps before the run (mix after every hand step)", [
            *(f"  Tube {k}, {name}, {_g(tubes[k]['target_mM'])} mM in DMSO: {_recipe_text(tubes[k]['steps'])}"
              for k, name in (("R", "reference bridge"), ("F", "condition"))),
            f"  PCR plate {src['slot']} column {src['column']}: {_g(src['load_uL'])} uL of tube R into each of A1-D1, "
            f"{_g(src['load_uL'])} uL of tube F into each of E1-H1",
            f"  Deep-well {prep['slot']} column {prep['standards_column']}: Std0..Std7, "
            f"{_g(prep['standards_load_uL'])} uL each down rows A-H, made by hand from the kit's standard dilution as "
            "for the main plate",
            f"  Reservoir {L.DECK['reservoir']} {cells}: fresh cells (same culture and density as the main plate), "
            f"{_g(res[cells][1])} uL, resuspended just before the run",
            f"  Master stock used: {_g(resolved['master_need_uL'])} uL of {cond['compound']} "
            f"({tubes['R']['steps'][0]['from']})"])]
    contents = {src["slot"]: f"column {src['column']}: A1-D1 tube R, E1-H1 tube F, {_g(src['load_uL'])} uL each",
                prep["slot"]: f"column {prep['column']} empty (the robot's 1:100 prep); column "
                              f"{prep['standards_column']} Std0..Std7", L.DECK["reservoir"]: "fresh reagents:",
                **{dest[k]["slot"]: f"{k} plate: " + ", ".join(f"col {c} {x}" for c, x in dest[k]["columns"].items())
                   for k in ("assay", "standards")}}
    # what goes down (labware stand_in_for: the HTRF plate first, the dye run's clear plates after the ";")
    plates = {dest[k]["slot"]: L.LABWARE[lw]["stand_in_for"].split(";")[0] + "; not a clear plate"
              for k, lw in (("assay", "plate96"), ("standards", "plate96s"))}
    dil, w_dil = plan["dilution"], f"A{_RES['diluent']}"
    pct, v_dil = dil.get("dmso_working_pct"), res.get(w_dil, [None, 0.0])[1]      # vehicle wells match the prep
    dmso = v_dil * (pct or 0.0) / 100.0
    matched = {w_dil: f" = {_g(dmso)} uL DMSO + {_g(v_dil - dmso)} uL stimulation buffer (1X), so {_g(pct)} percent "
                      f"DMSO as in the robot's 1:{_g(dil['prep_volume_uL'] / dil['stock_uL'])} prep"} if pct else {}
    mix, lift = _cells_first(plan).get("mix_before"), float(resolved.get("trough_lift_mm") or 0.0)   # SCI-R4-4
    if mix:
        matched[cells] = (f"; the robot mixes {_g(mix[0])} x {_g(mix[1])} uL before the first column, capped so the "
                          f"trough keeps its {_g(trough_dead_uL(plan, lift))} uL")
    racks, deck = {r["slot"]: r for r in tips["racks"]}, [f"  {'slot':<5} {'labware':<40} {'state':<12} contents"]
    dw = f" (column {prep['column']} empty; Std0..Std7 in column {prep['standards_column']})"
    names = {src["slot"]: ("PCR plate", " with tubes R and F"), prep["slot"]: ("deep-well plate", dw),
             L.DECK["reservoir"]: ("reservoir", " with cells and kit reagents"),
             dest["assay"]["slot"]: ("assay plate", ""), dest["standards"]["slot"]: ("standards plate", "")}
    renew = []                      # every slot the deck table marks NEW or fresh
    for slot, load_name in resolved["deck"]:
        r = racks.get(slot)
        if r:
            first, last = r["start_column"], r["start_column"] + r["columns_needed"] - 1
            state = "NEW" if fresh else "partly used" if r["partly_used"] else "full"
            text = f"this run takes column {first}" if first == last else f"this run takes columns {first}-{last}"
        else:
            state, text = "fresh" if slot == L.DECK["reservoir"] else "NEW", contents.get(slot, "")
            renew.append(f"    {slot}: a {state} {names[slot][0]}{names[slot][1]}" if slot in names else
                         f"    {slot}: a {state} {load_name}")
        deck.append(f"  {slot:<5} {load_name:<40} {state:<12} {text}")
        deck += [f"{'':<61}{plates[slot]}"] if slot in plates else []
        if slot == L.DECK["reservoir"]:
            deck += [f"{'':<61}{w} {name}: {_g(vol)} uL{matched.get(w, '')}" for w, (name, vol) in res.items()]
    deck += [f"  {L.TRASH_SLOT:<5} trash bin", "  Clear these slots (main tip racks this run does not load): "
             + (", ".join(tips["remove_slots"]) or "none"),
             f"  The trough loads keep 0.5 mm of liquid over the tips at Raise heights {_g(lift)} mm"
             + (", the main run's (its log)." if main_values else "." if why else
                "; a real run at raised heights checks them and refuses when they would run below the tips "
                "(troughs_short): a campaign whose init had --main-log loads them for the main run's height."),
             f"  Label the NEW assay plate ({dest['assay']['slot']}) and NEW standards plate "
             f"({dest['standards']['slot']}) with the ids you will give reader_packet."]
    sections += [("Deck (every slot not listed stays empty; NEW assay plate and NEW standards plate)", deck),
                 ("Tip racks (check each grid against the rack on the deck)",
                  [line for r in tips["racks"] for line in _grid(r, fresh)])]
    if partly:
        sections.append(("Labware Position Check on partly used racks", ["  " + s for s in _LPC_NOTE]))
    water = ("loads water in place of the cells, kit reagents, master and standards (at this sheet's volumes); its "
             "plates are not read and give no intake.")
    if not why:                     # a real run is allowed: how a practice run goes first, and what it uses up
        sections.append(("Practice run, then the real run", [
            f"  A practice run (--mode practice) {water}",
            "  Before the real run, renew every slot the deck table marks NEW or fresh, and the tip columns the "
            "practice run took:", *renew,
            f"    {', '.join(racks)}: racks whose columns this run takes are full again (the grids above)",
            "  Then the run steps below again, with --mode real: start it with followup_run dispatch (step 3), never "
            "with Run again or Start on the touchscreen or in the App.",
            "  A campaign gets one real dispatch, whatever becomes of it: if it starts no run, start a new campaign "
            "(the same decision, with its own protocol id on the robot)."]))
    else:                           # what a practice-only sheet loads
        sections.append((f"Practice only ({why})", [f"  Every run of this protocol is a practice run: it {water}"]))
    values = (f"     The main run's values: {main_values}." if main_values else
              "     The main run's values: its log from init --main-log (step-00/runs), else that run's parameters in "
              "the App.")
    if why:
        read = "     Practice only: the plates are not read; resume."
    else:
        read = ("     Real run only: read both NEW plates on the reader protocol of the main plates (the bridge to the "
                "main plate needs it), before you resume; a practice run's plates are not read.")
    sections += [(f"Run steps (mode: {mode_why})", [
        f"  1. python -m flexbench.followup_run upload --dir {d} --host {host} --mode {mode}",
        f"  2. In the App: Labware Position Check on a run of this protocol (its name holds {tag}); do not press "
        "Start there.",
        "     Set the run's parameters to the main run's before the check: Pipette mount the same, Skip pauses off, "
        "Raise heights (mm) the same; a real dispatch refuses other values.",
        values,
        f"     Its run id: python -m flexbench robot runs --host {host} (the idle current run of this protocol, with "
        "its offsets).",
        f"  3. python -m flexbench.followup_run dispatch --dir {d} --host {host} --mode {mode} --offsets-from-run "
        f"<LPC run id> --go --operator-ok {sha12} --note \"<what you checked, in your own words>\"",
        *([] if why or main_values else ["     (real mode without init --main-log: add --expect-mount <left or "
                                         "right> --expect-lift-mm <mm>, 0 if the main run raised none)"]),
        "     Start every run this way, never with Start or Run again on the touchscreen or in the App: a run "
        "started there is never recorded, and it ends this campaign.",
        f"  4. At the first pause, confirm the run: python -m flexbench.followup_run reconcile --dir {d} --host {host} "
        "lists it (GET only); match it at the robot, then",
        f"     python -m flexbench.followup_run reconcile --dir {d} --host {host} --confirm-run <first 8+ characters "
        "of the run id> (pull and the report wait for this).",
        f"  5. At the stimulate pause: seal the NEW assay plate, {_g(stim['minutes'] or 0)} min at {stim['where']}, "
        f"remove the seal, return it to {dest['assay']['slot']} in the same orientation, resume.",
        f"  6. At the final detect pause: {det['text']}", read]), (
        "If anything is interrupted (restart, kill, Ctrl-C, lost answer)", [
            f"  1. python -m flexbench.followup_run status --dir {d} (OPEN: a dispatch is not reconciled yet; upload, "
            "dispatch and pull refuse until it is).",
            f"  2. To stop the robot: the touchscreen, or python -m flexbench robot stop --host {host} --run <run id> "
            f"--go (python -m flexbench robot status --host {host} shows the current run).",
            f"  3. python -m flexbench.followup_run reconcile --dir {d} --host {host} lists the candidate runs (GET "
            "only).",
            "  4. Match each at the robot by protocol name (it holds the tag) and start time; an idle run: Cancel it "
            "at the touchscreen (never Start it there), then reconcile again.",
            f"  5. python -m flexbench.followup_run reconcile --dir {d} --host {host} --confirm-run <first 8+ "
            "characters of the run id> (or --confirm-none in its place, only when reconcile offers it).",
            f"  6. Then python -m flexbench robot watch --host {host} --run <run id> --out {d}/step-01/runs "
            "(read-only); pull when it ends.",
            "  When reconcile says ENDED, no run can close the dispatch (two runs played, or the run is not listed "
            "now): this campaign runs nothing more, and reconcile says what comes next."]),
        (f"After the {'run' if why else 'REAL run'}", [
            "  Once reconcile has confirmed the run (step 4):",
            f"  python -m flexbench.followup_run pull --dir {d} --host {host}", *_after(why, ev, d, bridge_at)])]
    for i, (title, lines) in enumerate(sections, start=1):
        out += ["", f"{i}. {title}", *lines]
    return "".join(labeled(ln.encode("ascii", "backslashreplace").decode("ascii"), ev) + "\n" for ln in out)
