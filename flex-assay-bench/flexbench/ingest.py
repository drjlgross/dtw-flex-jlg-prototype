"""Sim to real for the dyed-water run.

Predicted values come from a noise-free simulation of the same plan the robot
runs. Observed values come from:
- the Opentrons run log (App: run -> Download run log; JSON). Every group of
  strokes opens with a comment "gNNN step: note", so timing splits by step.
- a per-well plate table (CSV: Well,value) from a plate reader or from
  flexbench.photo on a top-down photo,
- the hand-made dye standard (CSV: Well,value) read the same way: its known
  fractions of the dye stock turn plate values into dye fractions.

Water results stay apart from biology results: nothing here is an assay result.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import pathlib
import re
import statistics

import numpy as np

from .sim import nominal_run

STEP_LABEL = {"compound_prep": "dye stock into the top column", "diluent": "water into the wells",
              "serial_dilution": "serial dilution (10 steps)", "stamp": "stamp to the read plate"}


# ------------------------------------------------------------------ predicted
def predicted(plan: dict) -> dict:
    sim = nominal_run(plan)
    per_step: dict[str, float] = {}
    for e in sim.events:
        if e["commandType"] == "waitForResume":
            continue
        step = None
        g = e["params"].get("group")
        if g:
            step = next(op["step"] for op in plan["ops"] if op.get("id") == g)
        if step:
            per_step[step] = per_step.get(step, 0.0) + (e["completedAt"] - e["startedAt"])
    dose = {w: m for w, m in plan["assay_map"].items() if m.get("kind") == "dose"}
    blank = [w for w, m in plan["assay_map"].items() if m.get("kind") == "blank"]
    levels = sorted({m["final_uM"] for m in dose.values()})
    folds = [levels[i + 1] / levels[i] for i in range(len(levels) - 1)]
    tip_cols = sum(plan["tip_columns"].values())
    return {"seconds": round(sim.robot_seconds(), 1), "per_step": {k: round(v, 1) for k, v in per_step.items()},
            "n_dose": len(dose), "n_blank": len(blank), "n_levels": len(levels), "fold": statistics.mean(folds),
            "top_fraction": max(levels), "bottom_fraction": min(levels), "read_volume_uL": plan["volumes_uL"]["final"],
            "tip_columns": tip_cols, "tips": tip_cols * 8,
            "dose_fraction": {w: m["final_uM"] for w, m in dose.items()}, "blank_wells": blank}


# ------------------------------------------------------------------ observed: run log
def _t(x) -> float:
    if isinstance(x, (int, float)):
        return float(x)
    return dt.datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp()


def _commands(obj):
    """Find the command list in a run log, whatever wraps it."""
    if isinstance(obj, list) and obj and isinstance(obj[0], dict) and "commandType" in obj[0]:
        return obj
    if isinstance(obj, dict):
        for k in ("commands", "data"):
            if k in obj:
                found = _commands(obj[k])
                if found:
                    return found
        for v in obj.values():
            found = _commands(v)
            if found:
                return found
    return None


GROUP_RE = re.compile(r"^(g\d{3}) (\w+):")


def parse_run_log(path: pathlib.Path) -> dict:
    cmds = _commands(json.loads(pathlib.Path(path).read_text())) or []
    per_step: dict[str, float] = {}
    step, failed, motion = None, [], 0.0
    first = last = None
    for c in cmds:
        ctype = c.get("commandType")
        if ctype == "comment":
            m = GROUP_RE.match(c.get("params", {}).get("message", ""))
            step = m.group(2) if m else step
            continue
        if c.get("status") == "failed":   # listed even if it never started
            failed.append(f'{ctype} {(c.get("params") or {}).get("wellName", "")} '
                          f'{(c.get("error") or {}).get("detail", "")}'.strip())
        if c.get("startedAt") in (None, "") or c.get("completedAt") in (None, ""):   # 0 s is a valid start
            continue
        a, b = _t(c["startedAt"]), _t(c["completedAt"])
        first = a if first is None else min(first, a)
        last = b if last is None else max(last, b)
        if ctype in ("waitForResume", "pause") or step is None:
            continue
        per_step[step] = per_step.get(step, 0.0) + (b - a)
        motion += b - a
    return {"n_commands": len(cmds), "seconds": round(motion, 1), "per_step": {k: round(v, 1) for k, v in per_step.items()},
            "wall_seconds": round(last - first, 1) if first is not None else None, "failed": failed}


# ------------------------------------------------------------------ observed: plate values
def read_plate_csv(path: pathlib.Path) -> dict[str, float]:
    """Per-well values from a CSV in either shape:
    - rows "Well,value" (A1,0.52), as flexbench.photo writes;
    - a plate-reader grid: a header row 1..12 (or 1..24) and one row per plate row (A,0.51,0.49,...).
      Without a header row the columns are taken as 1, 2, 3, ... in order.
    Lines starting with # and other metadata rows are skipped. Empty readings
    are missing. A reader error token at a named well is an unusable reading."""
    out, header = {}, None

    def record(well, cell):
        if cell:
            try:
                out[well] = float(cell)
            except ValueError:
                out[well] = math.nan

    with open(path, newline="") as f:
        for row in csv.reader(r for r in f if not r.startswith("#")):
            cells = [c.strip() for c in row]
            if len(cells) >= 2 and re.fullmatch(r"[A-P]\d{1,2}", cells[0]):
                record(cells[0], cells[1])
                continue
            rest = [c for c in cells[1:] if c]
            if len(rest) >= 6 and not re.fullmatch(r"[A-P]", cells[0] if cells else "") \
                    and rest == [str(i) for i in range(1, len(rest) + 1)]:
                header = [int(c) for c in rest]          # the grid's column numbers
                continue
            if cells and re.fullmatch(r"[A-P]", cells[0]) and len(cells) > 2:
                cols = header or list(range(1, len(cells)))
                for c, v in zip(cols, cells[1:]):
                    record(f"{cells[0]}{c}", v)
    return out


def calibrate(standard: dict[str, float], known: dict[str, float], blank: float):
    """Fit value - blank = k * fraction^p on the hand standard (log-log line).
    Returns a function from a plate value to a dye fraction."""
    xs, ys = [], []
    for w, frac in known.items():
        if w in standard and math.isfinite(standard[w] - blank) and standard[w] > blank and frac > 0:
            xs.append(math.log10(frac))
            ys.append(math.log10(standard[w] - blank))
    if len(xs) < 3:
        raise ValueError("need at least 3 readable standard wells")
    if len(set(ys)) == 1:
        raise ValueError("standard readings have no signal change")
    p, logk = np.polyfit(xs, ys, 1)
    if not math.isfinite(p) or p <= 0 or not math.isfinite(logk):
        raise ValueError("standard readings do not yield an increasing calibration")
    p, logk = float(p), float(logk)

    def to_fraction(v):
        return 10 ** ((math.log10(v - blank) - logk) / p) if v - blank > 0 else 0.0
    return to_fraction, {"slope": round(float(p), 3), "points": len(xs)}


def dilution_vs_plan(plan: dict, plate: dict[str, float], standard: dict[str, float]) -> dict:
    pred = predicted(plan)
    targets = pred["dose_fraction"]
    coverage = {}
    for kind, wells in (("dye", targets), ("blank", pred["blank_wells"])):
        missing = [w for w in wells if w not in plate]
        unusable = [w for w in wells if w in plate and not math.isfinite(plate[w])]
        coverage[kind] = {"planned": len(wells), "measured": len(wells) - len(missing) - len(unusable),
                          "missing": missing, "unusable": unusable}

    blanks = [plate[w] for w in pred["blank_wells"] if w in plate and math.isfinite(plate[w])]
    blank = statistics.median(blanks) if blanks else None
    cal, to_frac = None, None
    error = None
    if blank is None:
        error = "no usable water blank wells"
    else:
        known = {s["well"]: s["fraction_of_stock"] for s in plan["hand_standard"]}
        try:
            to_frac, cal = calibrate(standard, known, blank)
        except ValueError as exc:
            error = str(exc)

    fractions, errs, wrong, unquantifiable = {}, [], [], []
    if to_frac:
        for w, target in targets.items():
            if w not in plate or not math.isfinite(plate[w]):
                continue
            try:
                got = to_frac(plate[w])
            except OverflowError:
                got = math.inf
            if not math.isfinite(got):
                unquantifiable.append(w)
                continue
            fractions[w] = got
            if got <= 0:
                wrong.append(w)
            else:
                log_error = math.log2(got) - math.log2(target)
                errs.append(log_error)
                if abs(log_error) > 0.5:
                    wrong.append(w)
    coverage["dye"].update(scored=len(fractions), on_plan=len(fractions) - len(wrong),
                           off_plan=len(wrong), unquantifiable=unquantifiable)
    coverage["complete"] = len(fractions) == len(targets) and len(blanks) == pred["n_blank"]

    cols = sorted({int(w[1:]) for w in targets})
    med = {}
    for col in cols:
        values = [v for w, v in fractions.items() if int(w[1:]) == col]
        if values:
            med[col] = statistics.median(values)
    folds = []
    for c in cols:
        if med.get(c, 0) > 0 and med.get(c + 1, 0) > 0:
            ratio = med[c + 1] / med[c]
            if math.isfinite(ratio):
                folds.append(ratio)
    coverage["fold_steps"] = {"measured": len(folds), "planned": sum(c + 1 in cols for c in cols)}
    return {"calibration": cal, "calibration_error": error, "coverage": coverage, "blank": blank,
            "median_log2_error": round(statistics.median(errs), 3) if errs else None,
            "off_by_more_than_1_4_fold": wrong, "fold_median": round(statistics.median(folds), 3) if folds else None}


# ------------------------------------------------------------------ report rows
def rows(plan: dict, run_log: dict | None = None, dil: dict | None = None) -> list[dict]:
    p = predicted(plan)
    out = [{"what": "Well identity", "predicted": f"{p['n_dose']} dye wells ({p['n_levels']} levels x 8 rows) + "
            f"{p['n_blank']} water blanks, each at its planned position",
            "how": "photo of the read plate next to the hand-made standard; every well within 1.4-fold of its "
                   "planned level"}]
    if dil:
        bad = dil["off_by_more_than_1_4_fold"]
        coverage = dil.get("coverage")
        if coverage:
            dye, blanks = coverage["dye"], coverage["blank"]
            if coverage["complete"]:
                out[0]["observed"] = f"{dye['on_plan']} of {dye['planned']} dye wells on plan" + (
                    f"; off: {', '.join(sorted(bad)[:8])}" if bad else "")
                out[0]["diff"] = f"{len(bad)} wells"
            else:
                out[0]["observed"] = (f"Incomplete. Measured {dye['measured']}/{dye['planned']} dye wells and "
                                      f"{blanks['measured']}/{blanks['planned']} blanks. "
                                      f"{len(dye['missing']) + len(blanks['missing'])} readings missing, "
                                      f"{len(dye['unusable']) + len(blanks['unusable'])} unusable. ")
                if dil["calibration_error"]:
                    out[0]["observed"] += f"Dye wells unscored ({dil['calibration_error']})."
                else:
                    out[0]["observed"] += (f"Of {dye['scored']} scored dye wells, {dye['on_plan']} were on plan "
                                           f"and {dye['off_plan']} off plan.")
                out[0]["diff"] = f"{dye['planned'] - dye['scored']} unscored dye wells, {len(bad)} off plan"
        else:
            out[0]["observed"] = f"{len(bad)} dye wells flagged off plan. Measurement coverage unavailable."
    out.append({"what": "Robot motion time", "predicted": f"{p['seconds'] / 60:.1f} min (timing model)",
                "how": "run log: sum of command durations, pauses excluded"})
    if run_log:
        out[-1]["observed"] = f"{run_log['seconds'] / 60:.1f} min"
        out[-1]["diff"] = f"{(run_log['seconds'] - p['seconds']) / 60:+.1f} min"
    for step, sec in p["per_step"].items():
        r = {"what": f"  {STEP_LABEL.get(step, step)}", "predicted": f"{sec:.0f} s",
             "how": "run log, split at each group's comment"}
        if run_log and step in run_log["per_step"]:
            r["observed"] = f"{run_log['per_step'][step]:.0f} s"
            r["diff"] = f"{run_log['per_step'][step] - sec:+.0f} s"
        out.append(r)
    out.append({"what": "Dilution factor per step", "predicted": f"{p['fold']:.2f}-fold, {p['top_fraction']:g} to "
                f"{p['bottom_fraction']:.2g} of the dye stock",
                "how": "column medians, converted to dye fraction with the hand standard"})
    if dil and dil.get("fold_median"):
        out[-1]["observed"] = f"{dil['fold_median']:.2f}-fold (median)"
        out[-1]["diff"] = f"{dil['fold_median'] - p['fold']:+.2f}"
    if dil and dil.get("coverage"):
        steps = dil["coverage"]["fold_steps"]
        if steps["measured"] < steps["planned"] or not dil["coverage"]["complete"]:
            out[-1]["observed"] = (out[-1].get("observed", "Unavailable") +
                                   f", {steps['measured']}/{steps['planned']} adjacent steps measured")
    out.append({"what": "Volume per well", "predicted": f"{p['read_volume_uL']:g} uL in every well",
                "how": "side camera against a marked reference well, or weigh the plate"})
    out.append({"what": "Tips used", "predicted": f"{p['tip_columns']} columns of 200 uL filter tips ({p['tips']} tips)",
                "how": "count empty tip columns after the run"})
    return out
