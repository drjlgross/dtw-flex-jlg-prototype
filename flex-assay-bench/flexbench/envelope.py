"""The action envelope: fixed limits on every liquid class, applied by plain code (never learned).

guard(lc, task) clamps a proposed liquid class into flexbench/envelope.json's limits for the task's plate
and returns it with the list of what it changed and why. Every liquid class a policy proposes passes
through guard before the twin scores it (lhenv) and before a protocol is written (lhproto refuses a class
the guard would change). Limits marked source=draft in the JSON wait for my confirmation.

Static limits come from the JSON per plate. Dynamic limits depend on the task:
- aspirate height: at most the liquid left in a plate well after its aspirate less the liquid margin
  (dilutions draw from wells that keep volume_ul; troughs are loaded for the chosen height instead);
- flows: at most the pipette's default flow for the tip the task needs (478 uL/s with 50 uL tips);
- push-out: at most the plunger's travel (79.52 uL) for the class's main stroke;
- air gap: the stroke plus its air gap within 90 percent of the largest tip;
- mix volume: within 90 percent of the largest tip and the liquid above the tip less the margin.
"""
from __future__ import annotations

import json
import math
import pathlib

from . import lhmodel as M

PATH = pathlib.Path(__file__).with_name("envelope.json")
NUMERIC = ("asp_z_mm", "disp_z_mm", "asp_flow_ul_s", "disp_flow_ul_s", "blowout_frac", "prewet_cycles",
           "mix_cycles", "mix_frac", "delay_s", "air_gap_ul")
INTEGER = ("prewet_cycles", "mix_cycles")

_CACHE: dict = {}


def load(path: pathlib.Path | str = PATH) -> dict:
    path = pathlib.Path(path)
    key = str(path.resolve())
    if key not in _CACHE:
        _CACHE[key] = json.loads(path.read_text())
    return _CACHE[key]


def margin_mm(env: dict | None = None) -> float:
    return float((env or load())["global"]["liquid_margin_mm"]["value"])


def asp_z_ceiling(task: M.Task, env: dict | None = None) -> float | None:
    """Highest aspirate height that keeps the liquid margin in the plate wells the task draws from
    (None when every aspirate is from a trough, which is loaded for the height instead)."""
    if task.kind != "dilution":
        return None
    g = M.geometry(task.plate)
    return round(float(g.height(task.volume_ul)) - margin_mm(env), 3)


def bounds(task: M.Task, lc: M.LiquidClass | None = None, env: dict | None = None) -> dict:
    """field -> (low, high, reason, source) for this task; dynamic limits folded in (they may depend on
    the class: its tip sets the flow ceiling, its aspirate height the mix ceiling)."""
    env = env or load()
    task.validate()
    p = env["plates"][task.plate]
    out = {}
    for f in NUMERIC:
        e = p[f]
        lo, hi = float(e["min"]), float(e["max"])
        if f == "mix_cycles" and task.kind == "dilution":
            lo = float(e.get("min_dilution", lo))
        out[f] = [lo, hi, e["reason"], e["source"]]
    margin = margin_mm(env)
    ceil = asp_z_ceiling(task, env)
    if ceil is not None and ceil < out["asp_z_mm"][1]:
        out["asp_z_mm"][1] = ceil
        out["asp_z_mm"][2] += f" Here: the dilution wells keep {task.volume_ul:g} uL, so at most {ceil:g} mm."
        out["asp_z_mm"][3] += ", owner (liquid margin)"
    fill = float(env["global"]["tip_fill_max"]["value"])
    big = max(M._stroke_volumes(task))
    gap_hi = max(fill * M.TIP_MAX["t1000"] - big, 0.0)
    if gap_hi < out["air_gap_ul"][1]:
        out["air_gap_ul"][1] = round(gap_hi, 2)
    push_hi = float(env["global"]["push_out_max_ul"]["value"]) / M.main_volume(task)
    if push_hi < out["blowout_frac"][1]:
        out["blowout_frac"][1] = round(push_hi, 4)
        out["blowout_frac"][2] += f" Here: {M.main_volume(task):g} uL strokes, so at most {push_hi:.3f}."
    if lc is not None:
        tip = M.tip_for(task, lc)
        q = M.qmax(tip)
        for f in ("asp_flow_ul_s", "disp_flow_ul_s"):
            if q < out[f][1]:
                out[f][1] = q
        if lc.mix_cycles > 0:                 # the mix limits matter only when the class mixes
            hi = mix_ceiling(task, lc.asp_z_mm, env)
            if hi < out["mix_frac"][1]:
                out["mix_frac"][1] = hi
                out["mix_frac"][0] = min(out["mix_frac"][0], hi)
                out["mix_frac"][2] += (f" Here: the liquid above the tip allows at most {hi:g} of the well.")
    return {k: tuple(v) for k, v in out.items()}


def mix_ceiling(task: M.Task, asp_z: float, env: dict | None = None) -> float:
    """Largest mix fraction of the well that stays within 90 percent of the largest tip and draws only
    liquid above the tip less the liquid margin (the mix is at the aspirate height)."""
    env = env or load()
    g = M.geometry(task.plate)
    fill = float(env["global"]["tip_fill_max"]["value"])
    above = task.well_ul - float(g.volume(asp_z + margin_mm(env)))
    return round(max(min(fill * M.TIP_MAX["t1000"], above) / task.well_ul, 0.0), 4)


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def guard(lc: M.LiquidClass, task: M.Task, env: dict | None = None) -> tuple[M.LiquidClass, list[dict]]:
    """Clamp a liquid class into the envelope. Returns (the class to use, violations); each violation
    is {field, asked, allowed, reason, source}. A value that is not a number falls back to the expert's.
    Plain code: the same input always gives the same output, and nothing here is learned."""
    env = env or load()
    task.validate()
    viol: list[dict] = []
    vals = {f: _num(getattr(lc, f)) for f in NUMERIC}
    expert = None
    for f in NUMERIC:
        if not math.isfinite(vals[f]):
            expert = expert or M.EXPERT(task)
            viol.append({"field": f, "asked": str(getattr(lc, f)), "allowed": getattr(expert, f),
                         "reason": "not a number: the expert's value is used", "source": "guard"})
            vals[f] = float(getattr(expert, f))
    for f in INTEGER:
        r = float(round(vals[f]))
        if abs(r - vals[f]) > 1e-9:
            vals[f] = r                      # rounding a cycle count is not a violation
    touch = bool(lc.touch_tip)

    def clamp(f, b):
        lo, hi, reason, source = b[f]
        v = vals[f]
        new = min(max(v, lo), hi)
        if abs(new - v) > 1e-9:
            viol.append({"field": f, "asked": round(v, 4), "allowed": round(new, 4), "reason": reason,
                         "source": source})
            vals[f] = new

    # pass 1: static and task limits; pass 2: the limits that depend on the class (tip, aspirate height)
    b = bounds(task, env=env)
    for f in NUMERIC:
        clamp(f, b)
    draft = M.LiquidClass(**{f: vals[f] for f in NUMERIC}, touch_tip=touch)
    if task.kind == "uniform" and vals["mix_cycles"] > 0 and \
            mix_ceiling(task, vals["asp_z_mm"], env) < b["mix_frac"][0]:
        viol.append({"field": "mix_cycles", "asked": int(vals["mix_cycles"]), "allowed": 0,
                     "reason": "No room to mix: the liquid above the tip is under the smallest mix volume.",
                     "source": "draft"})
        vals["mix_cycles"] = 0.0
        draft = draft.replace(mix_cycles=0)
    b2 = bounds(task, draft, env=env)
    for f in ("asp_flow_ul_s", "disp_flow_ul_s", "mix_frac"):
        clamp(f, b2)
    out = M.LiquidClass(**{f: (int(vals[f]) if f in INTEGER else round(vals[f], 4)) for f in NUMERIC},
                        touch_tip=touch)
    return out, viol


def check(lc: M.LiquidClass, task: M.Task, env: dict | None = None) -> list[dict]:
    """The violations guard would report (an empty list: the class is inside the envelope)."""
    return guard(lc, task, env)[1]


def describe(task: M.Task, lc: M.LiquidClass | None = None) -> list[dict]:
    """One row per field: the limits that apply to this task, with the reason (for the proposal sheet)."""
    b = bounds(task, lc)
    return [{"field": f, "min": lo, "max": hi, "source": src, "reason": why} for f, (lo, hi, why, src) in b.items()]
