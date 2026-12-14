"""Bench sheet for this repository's 100 uL dyed-water dilution example.

  python -m flexbench.benchsheet               write bench/thursday_dye_run.html
  python -m flexbench.benchsheet --out F.html  write it somewhere else

Every number on the sheet comes from the two dye plans (build(Config(assay="dye",
dye_layout="plate")) for Run 1 and dye_layout="deep_well" for Run 2), from
labware.py, or from the protocol files those plans rendered. Each protocol file is
read with ast and checked against its plan; if a file would run something other
than what the sheet says, the sheet opens with STOP and the command exits 1.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import pathlib
import re
import sys
from fractions import Fraction

from . import __version__, ingest
from . import labware as L
from .design import DEAD_RES_UL, Config, build
from .protocols import SPECS
from .render_flex import API_LEVEL, EXECUTOR, _ops_for_robot
from .report import COMPARISON_GUIDE

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "thursday_dye_run.html"
PROTO_DIR = ROOT / "protocols"

LAYOUTS = ("plate", "deep_well")      # Run 1, Run 2

# Hand standard (STD): every level is made at LEVEL_UL in its own 1.5 mL tube, then the plan's
# read volume goes into its STD well. A level that would need less than MIN_HAND_UL of the dye
# stock D comes from one intermediate tube I instead (never from another level). If one I cannot
# serve all of those, the strongest of them stays on D, with at least FLOOR_UL of it.
LEVEL_UL = 320.0
MIN_HAND_UL = 20.0
FLOOR_UL = 2.0          # nothing smaller is ever pipetted by hand
INTER_MARGIN = 1.25     # I is made 25 percent bigger than the levels draw from it
# Dye stock D: make STOCK_MARGIN x what the plans need, rounded up to the next STOCK_ROUND_UL.
STOCK_MARGIN = 2.0
STOCK_ROUND_UL = 5000.0
DYE_START = 0.01        # starting recipe: liquid food dye per volume of water (about 1 in 100); adjust
WATER_MARGIN = 1.2
WATER_ROUND_UL = 10000.0
PEAK_NM = 630           # absorbance peak of Brilliant Blue FCF, about 630 nm
TOP_OD = (1, 2)         # plate reader, top level, roughly
HAND_PIPETTES = (("P20", 2.0, 20.0), ("P200", 20.0, 200.0), ("P1000", 200.0, 1000.0))
MIX_SHARE = 0.5         # hand mixing: pipette up and down at about half the liquid's volume
MIX_TIMES = 5
VENV = ".venv/bin/activate"   # the laptop commands run in the project folder with this venv on

DECK_LW = {"read": "plate96", "dilution": "deep96", "reservoir": "res12"}   # plan["deck"] role -> labware
ROLE = {"plate96": "READ", "deep96": "DW", "res12": "RES"}
KIND = {"plate96": "96-well flat plate", "deep96": "96 deep-well plate", "res12": "12-well reservoir"}
VENDOR = {"corning": "Corning", "nest": "NEST", "opentrons": "Opentrons"}
CONSTS = ("PIPETTE", "TRASH", "LABWARE", "TIPRACKS", "FLOW", "LIQUIDS")


# ----------------------------------------------------------------------------- formatting
def esc(x) -> str:
    """HTML-escape with named entities only; 'uL' becomes &micro;L."""
    s = str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    return re.sub(r"\buL\b", "&micro;L", s)


def num(v: float) -> str:
    """10200.0 -> '10,200'; 12.5 -> '12.5'."""
    v = round(float(v), 1)
    return f"{v:,.0f}" if v == int(v) else f"{v:,.1f}"


def vol(v: float) -> str:
    return f"{num(v)} &micro;L"


def ml(v_ul: float) -> str:
    return f"{v_ul / 1000:g} mL"


def minutes(sec: float) -> str:
    return f"{sec / 60:.1f} min"


def frac(f: float) -> str:
    """0.0625 -> '1/16'; a fraction that is not 1/n stays a decimal."""
    if f <= 0:
        return "0"
    fr = Fraction(f).limit_denominator(1 << 20)
    if fr.numerator == 1 and abs(float(fr) - f) < 1e-12:
        return f"1/{fr.denominator}"
    return f"{f:.4g}"


def lw_text(key: str) -> str:
    """'Corning 96-well flat plate, 360 uL' from the load name and the definition's capacity."""
    lw = L.LABWARE[key]
    cap = ml(lw["max_ul"]) if lw["max_ul"] >= 1000 else vol(lw["max_ul"])
    return f"{VENDOR.get(lw['load_name'].split('_')[0], '')} {KIND[key]}, {cap}".strip()


def _depth_text(key: str) -> str:
    """The definition's well depth (from the opentrons package's own labware definition), for the depth check."""
    try:
        from opentrons.protocols.labware import get_labware_definition
        depth = get_labware_definition(L.LABWARE[key]["load_name"])["wells"]["A1"]["depth"]
    except Exception:  # noqa: BLE001
        return ""
    return f"Definition well depth <b>{depth:g} mm</b>."


def tip_text(t: str) -> str:
    filt = "filter " if "filter" in L.TIPS[t]["load_name"] else ""
    return f"Flex {num(L.TIPS[t]['max_ul'])} &micro;L {filt}tips"


def pipette_text(key: str) -> str:
    p = L.PIPETTES[key]
    ch = re.search(r"(\d+)channel", p["load_name"])
    return f"Flex {ch.group(1) if ch else 1}-Channel {p['max_ul']:g} &micro;L"


def _span(tubes: list[str]) -> str:
    """['S1', 'S2', 'S3', 'S4'] -> 'S1 to S4'."""
    if len(tubes) > 2:
        return f"{tubes[0]} to {tubes[-1]}"
    return " and ".join(tubes)


# ----------------------------------------------------------------------------- protocol files
def protocol_path(layout: str, proto_dir=PROTO_DIR) -> pathlib.Path:
    """protocols/dye_96_p1000[_deepwell].py, named the way protocols.render_all names it."""
    for assay, fmt, pip, _days, part, extra in SPECS:
        if assay == "dye" and extra.get("dye_layout") == layout:
            return pathlib.Path(proto_dir) / f"{assay}_{fmt}_{pip}{'_' + part if part else ''}.py"
    raise KeyError(f"no dye protocol for layout {layout!r}")


class _Params:
    """Stands in for the App's `parameters` object: records every add_* call."""

    def __init__(self):
        self.items: list[dict] = []

    def __getattr__(self, name):
        if not name.startswith("add_"):
            raise AttributeError(name)
        return lambda **kw: self.items.append({"kind": name[4:], **kw})


def read_protocol(path) -> dict:
    """Constants, status line, header loads and runtime parameters of a rendered protocol.
    Read with ast; opentrons is not imported."""
    path = pathlib.Path(path)
    src = path.read_text()
    tree = ast.parse(src)
    out = {"path": path, "src": src, "status": None, "params": [], "OPS": None}
    for line in (ast.get_docstring(tree) or "").splitlines():
        if line.startswith("Status:"):
            out["status"] = line.split(":", 1)[1].strip()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "OPS":
                try:
                    out["OPS"] = json.loads(node.value.args[0].value)
                except (AttributeError, IndexError, TypeError, ValueError):
                    out["OPS"] = None
            elif name in CONSTS:
                out[name] = ast.literal_eval(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "add_parameters":
            ns: dict = {}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
            rec = _Params()
            ns["add_parameters"](rec)
            out["params"] = rec.items
    out["empty_troughs"] = re.findall(r"^#\s+res12 (A\d+): leave EMPTY", src, flags=re.M)
    m = re.search(r"^# Robot time estimate[^:]*: ([\d.]+) min", src, flags=re.M)
    out["minutes"] = float(m.group(1)) if m else None
    return out


def check_protocol(plan: dict, proto: dict | None) -> list[str]:
    """What in the protocol file differs from the plan. Empty: the file runs what the sheet says."""
    if proto is None:
        return ["protocol file not found"]
    bad = []

    def same(what, got, want):
        if json.dumps(got, sort_keys=True) != json.dumps(want, sort_keys=True):
            bad.append(what)

    same("pipette", proto.get("PIPETTE"), L.PIPETTES[plan["pipette"]]["load_name"])
    same("trash slot", proto.get("TRASH"), plan["deck"]["trash"])
    same("labware and slots", {k: v[:2] for k, v in (proto.get("LABWARE") or {}).items()},
         {DECK_LW[r]: [L.LABWARE[DECK_LW[r]]["load_name"], s] for r, s in plan["deck"].items() if r in DECK_LW})
    same("tip racks", proto.get("TIPRACKS"), [[r["tips"], r["load_name"], r["slot"]] for r in plan["tip_racks"]])
    same("reservoir loads", {w: v for lw, w, _name, v in proto.get("LIQUIDS") or [] if lw == "res12"},
         {w: r["load_uL"] for w, r in plan["reservoir"].items()})
    same("empty troughs", proto.get("empty_troughs"), plan["reservoir_empty"])
    same("flow rates", proto.get("FLOW"), L.FLOW)
    same("steps", proto.get("OPS"), _ops_for_robot(plan, None))
    if proto.get("minutes") is None or abs(proto["minutes"] - plan["robot_seconds_nominal"] / 60) > 0.051:
        bad.append("run time")
    if EXECUTOR not in proto["src"]:
        bad.append("runtime code")
    return bad


# ----------------------------------------------------------------------------- recipes
def mix_volume(total_ul: float) -> float:
    """Hand mixing volume: about half the liquid, rounded down to 10 uL (a P20 tip cannot mix 320 uL)."""
    return max(10.0, math.floor(total_ul * MIX_SHARE / 10.0) * 10.0)


def standard_recipe(plan: dict, level_ul: float = LEVEL_UL, min_ul: float = MIN_HAND_UL,
                    floor_ul: float = FLOOR_UL) -> dict:
    """Hand recipe for the STD plate from plan["hand_standard"]: each level straight from D, or
    from one intermediate I where the volume of D would fall under min_ul."""
    levels = plan["hand_standard"]
    well_ul = plan["volumes_uL"]["final"]
    if level_ul < 2 * well_ul:
        raise ValueError("each STD level must hold at least twice the well volume")
    weak = sorted((s["fraction_of_stock"] for s in levels if s["fraction_of_stock"] * level_ul < min_ul - 1e-9),
                  reverse=True)
    # I is twice the strongest level it feeds, so its draws run from half a tube down; if the palest
    # draw is still under min_ul, the strongest pale level goes straight from D instead.
    while weak and weak[-1] / (2.0 * weak[0]) * level_ul < min_ul - 1e-9:
        if weak[0] * level_ul < floor_ul - 1e-9:
            raise ValueError("the palest STD levels need a second intermediate; raise LEVEL_UL")
        weak.pop(0)
    inter = None
    if weak:
        f_i = 2.0 * weak[0]
        draws = [f / f_i * level_ul for f in weak]
        d_ul = max(min_ul, math.ceil(sum(draws) * INTER_MARGIN * f_i / 5.0) * 5.0)
        total = d_ul / f_i
        inter = {"tube": "I", "fraction": f_i, "dye_uL": d_ul, "water_uL": round(total - d_ul, 1),
                 "total_uL": round(total, 1), "drawn_uL": round(sum(draws), 1), "mix_uL": mix_volume(total)}
    rows = []
    for i, s in enumerate(levels):
        f = s["fraction_of_stock"]
        src, src_f = ("I", inter["fraction"]) if inter and f in weak else ("D", 1.0)
        dye = round(f / src_f * level_ul, 1)
        rows.append({"tube": f"S{i + 1}", "well": s["well"], "fraction": f, "from": src,
                     "dye_uL": dye, "water_uL": round(level_ul - dye, 1)})
    col = max(int(r["well"][1:]) for r in rows)
    blank = {"well": f"A{col + 1}", "water_uL": well_ul}
    used_d = sum(r["dye_uL"] for r in rows if r["from"] == "D") + (inter["dye_uL"] if inter else 0.0)
    water = sum(r["water_uL"] for r in rows) + (inter["water_uL"] if inter else 0.0) + blank["water_uL"]
    return {"level_uL": level_ul, "well_uL": well_ul, "min_uL": min_ul, "intermediate": inter,
            "levels": rows, "blank": blank, "stock_uL": round(used_d, 1), "water_uL": round(water, 1),
            "mix_uL": mix_volume(level_ul)}


def strength_check(plan: dict) -> dict:
    """One test well at the top level: same strength and volume as the robot's top well."""
    well, top = plan["volumes_uL"]["final"], plan["config"]["dye_top_fraction"]
    return {"fraction": top, "dye_uL": round(well * top, 1), "water_uL": round(well * (1 - top), 1),
            "mix_uL": mix_volume(well)}


def beyond_standard(pred: dict, plan: dict) -> dict | None:
    """READ columns paler than STD's palest level: the hand standard does not reach them, so their
    dye fractions are extrapolated, and a well at or below the blank counts as off plan in ingest."""
    palest = min(s["fraction_of_stock"] for s in plan["hand_standard"])
    by_col: dict[int, set] = {}
    for w, f in pred["dose_fraction"].items():
        by_col.setdefault(int(w[1:]), set()).add(f)
    if any(len(fs) != 1 for fs in by_col.values()):
        raise ValueError("a READ column holds more than 1 dye level")
    col_f = {c: fs.pop() for c, fs in by_col.items()}
    out = sorted(c for c, f in col_f.items() if f < palest * (1 - 1e-9))
    if not out:
        return None
    inside = sorted(set(col_f) - set(out))
    return {"cols": out, "inside": inside, "palest": palest, "fractions": [col_f[c] for c in out]}


def _cols(cols: list[int], cap: bool = False) -> str:
    """[1, 2, 3] -> 'columns 1 to 3'; [4] -> 'column 4'. Contiguous runs only."""
    if cols != list(range(cols[0], cols[-1] + 1)):
        raise ValueError(f"columns {cols} are not contiguous")
    word = "Column" if cap else "column"
    return f"{word} {cols[0]}" if len(cols) == 1 else f"{word}s {cols[0]} to {cols[-1]}"


def photo_command(n: int) -> str:
    """The flexbench.photo line for run n: READ corners, STD column 1, and run-numbered outputs that
    the ingest line reads (photo's own defaults, plate.csv and standard.csv, would be overwritten
    by the next run)."""
    pts = " ".join(f"--{k} X,Y" for k in ("a1", "a12", "h1", "h12", "std-a1", "std-h1"))
    return (f"python -m flexbench.photo PHOTO{n} {pts} --out read{n}.csv --std-out std{n}.csv "
            f"--overlay overlay{n}.bmp")


def ingest_command(n: int, layout: str) -> str:
    return (f"python -m flexbench ingest --run-log run{n}.json --plate read{n}.csv --standard std{n}.csv "
            f"--layout {layout} --out out/run{n}")


def _trough(plan: dict, contents: str) -> tuple[str, float]:
    for w, r in plan["reservoir"].items():
        if r["contents"].startswith(contents):
            return w, r["load_uL"]
    raise KeyError(contents)


def stock_budget(plans: dict, recipe: dict, check: dict) -> dict:
    """How much D both runs, STD and the strength check need, and how much to make."""
    items = []
    for i, lay in enumerate(LAYOUTS):
        w, load = _trough(plans[lay], "dye")
        items.append((f"Run {i + 1}: RES {w}", load))
    d_tubes = [r["tube"] for r in recipe["levels"] if r["from"] == "D"]
    items.append((f"STD: {_span(d_tubes)}" + (" and I" if recipe["intermediate"] else ""), recipe["stock_uL"]))
    items.append(("Strength check", check["dye_uL"]))
    need = round(sum(v for _, v in items), 1)
    make = math.ceil(need * STOCK_MARGIN / STOCK_ROUND_UL) * STOCK_ROUND_UL
    return {"items": items, "need_uL": need, "make_uL": make, "dye_start_uL": round(make * DYE_START, 1),
            "adjust_dye_uL": round(make * DYE_START / 2, 1), "adjust_water_uL": round(make / 5, 1),
            "tube_uL": 15000.0 if make <= 10000.0 else 50000.0}     # room to adjust


def water_budget(plans: dict, recipe: dict, check: dict, budget: dict) -> dict:
    items = []
    for i, lay in enumerate(LAYOUTS):
        w, load = _trough(plans[lay], "water")
        items.append((f"Run {i + 1}: RES {w}", load))
    items += [("STD tubes, I and the blank", recipe["water_uL"]), ("Dye stock D", budget["make_uL"]),
              ("Strength check", check["water_uL"])]
    total = round(sum(v for _, v in items), 1)
    return {"items": items, "total_uL": total,
            "have_uL": math.ceil(total * WATER_MARGIN / WATER_ROUND_UL) * WATER_ROUND_UL}


def hand_volumes(recipe: dict, check: dict) -> list[float]:
    """Every volume pipetted by hand for STD and the strength check, mixing included (a 0 is not
    pipetted)."""
    vols = [check["dye_uL"], check["water_uL"], check["mix_uL"], recipe["blank"]["water_uL"], recipe["well_uL"],
            recipe["mix_uL"]]
    for r in recipe["levels"]:
        vols += [r["dye_uL"], r["water_uL"]]
    if recipe["intermediate"]:
        vols += [recipe["intermediate"][k] for k in ("dye_uL", "water_uL", "mix_uL")]
    return [v for v in vols if v > 0]


def hand_pipettes(vols: list[float]) -> list[str]:
    """The smallest standard hand pipette for each volume, listed once each."""
    need = set()
    for v in vols:
        for name, lo, hi in HAND_PIPETTES:
            if lo <= v <= hi:
                need.add(name)
                break
    return [name for name, _lo, _hi in HAND_PIPETTES if name in need]


# ----------------------------------------------------------------------------- runs
def _strokes(op: dict) -> str:
    """'12 x 100 uL', '120 uL, mix 5x at 180 uL'."""
    vols: dict[float, int] = {}
    for t in op["transfers"]:
        vols[t["vol"]] = vols.get(t["vol"], 0) + 1
    parts = [f"{n} x {num(v)} uL" if n > 1 else f"{num(v)} uL" for v, n in vols.items()]
    mixes = dict.fromkeys(tuple(t[m]) for t in op["transfers"] for m in ("mix_before", "mix_after") if t.get(m))
    parts += [f"mix {reps}x at {num(mv)} uL" for reps, mv in mixes]
    return ", ".join(parts)


def run_info(n: int, plan: dict, proto_dir=PROTO_DIR) -> dict:
    layout = plan["config"]["dye_layout"]
    path = protocol_path(layout, proto_dir)
    proto = read_protocol(path) if path.exists() else None
    grid, items = {}, []
    for role, slot in plan["deck"].items():
        if role == "trash":
            grid[slot] = "Trash"
            continue
        key = DECK_LW[role]
        name = ROLE[key] + (f" {n}" if role == "read" else "")
        grid[slot] = name
        items.append({"slot": slot, "name": name, "what": f"empty {lw_text(key)}" if key != "res12"
                      else lw_text(key), "load_name": L.LABWARE[key]["load_name"]})
    order = {"read": 0, "dilution": 1, "reservoir": 2}
    items.sort(key=lambda it: order[next(r for r, s in plan["deck"].items() if s == it["slot"])])
    for r in plan["tip_racks"]:
        grid[r["slot"]] = "Tips"
        items.append({"slot": r["slot"], "name": "Tips", "what": f"full rack, {tip_text(r['tips'])}",
                      "load_name": r["load_name"]})
    items.append({"slot": plan["deck"]["trash"], "name": "Trash", "what": "trash bin", "load_name": None})
    steps = []
    for op in plan["ops"]:
        if op["op"] == "pause":
            steps.append({"id": op["id"], "pause": True, "text": op["text"], "detail": ""})
        else:
            steps.append({"id": op["id"], "pause": False, "text": op["note"], "detail": _strokes(op)})
    res = [{"well": w, "contents": r["contents"], "load_uL": r["load_uL"]} for w, r in plan["reservoir"].items()]
    cols = sum(plan["tip_columns"].values())
    return {"n": n, "layout": layout, "plan": plan, "path": path, "proto": proto,
            "problems": check_protocol(plan, proto), "grid": grid, "deck": items, "reservoir": res,
            "reservoir_empty": list(plan["reservoir_empty"]), "tip_columns": cols, "tips": cols * 8,
            "tip_racks": [r["slot"] for r in plan["tip_racks"]],
            "tip_types": sorted({r["tips"] for r in plan["tip_racks"]}), "seconds": plan["robot_seconds_nominal"],
            "steps": steps, "pauses": sum(s["pause"] for s in steps),
            "pause_last": bool(steps) and steps[-1]["pause"]}


def sheet(proto_dir=PROTO_DIR) -> dict:
    """Everything the page shows, from the two dye plans."""
    plans = {lay: build(Config(assay="dye", dye_layout=lay)) for lay in LAYOUTS}
    runs = [run_info(i + 1, plans[lay], proto_dir) for i, lay in enumerate(LAYOUTS)]
    first = plans[LAYOUTS[0]]
    keys = ("n_levels", "fold", "top_fraction", "bottom_fraction", "read_volume_uL", "blank_wells")
    preds = [ingest.predicted(p) for p in plans.values()]
    if any(pr[k] != preds[0][k] for pr in preds for k in keys):
        raise ValueError("the two runs make different series; section 1 describes only one")
    recipe = standard_recipe(first)
    if any(p["hand_standard"] != first["hand_standard"] for p in plans.values()):
        raise ValueError("the two runs want different hand standards; one STD plate cannot serve both")
    check = strength_check(first)
    budget = stock_budget(plans, recipe, check)
    params = next((r["proto"]["params"] for r in runs if r["proto"] and r["proto"]["params"]), [])
    return {"plans": plans, "runs": runs, "pred": preds[0], "recipe": recipe, "check": check,
            "budget": budget, "water": water_budget(plans, recipe, check, budget), "params": params,
            "pipettes": hand_pipettes(hand_volumes(recipe, check)),
            "stamp_uL": plans["deep_well"]["volumes_uL"].get("stamp"), "beyond": beyond_standard(preds[0], first)}


# ----------------------------------------------------------------------------- page
CSS = """
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:#fff;color:#000;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;font-weight:300;
 font-size:16px;line-height:1.55}
main{max-width:720px;margin:0 auto;padding:40px 20px 72px}
h1{font-weight:300;font-size:30px;line-height:1.2;margin:0 0 8px}
h2{font-weight:300;font-size:23px;line-height:1.25;margin:52px 0 12px;padding-top:18px;border-top:1px solid #ddd}
h3{font-weight:400;font-size:18px;margin:32px 0 8px}
h4{font-weight:400;font-size:16px;margin:22px 0 6px}
p{margin:8px 0}
b{font-weight:500}
.m{color:#767676}
.stop{border:1px solid #000;padding:12px 14px;margin:18px 0}
.wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;margin:8px 0 12px;font-size:15px}
th{font-weight:400;color:#767676;text-align:left;border-bottom:1px solid #ccc;padding:6px 10px 6px 0}
td{padding:6px 10px 6px 0;border-bottom:1px solid #eee;vertical-align:top}
td.n,th.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
table.deck{table-layout:fixed;margin:2px 0}
table.deck td{border:1px solid #ccc;padding:6px 8px;height:58px;width:33.33%}
table.deck .s{display:block;font-size:13px;color:#767676}
.side{font-size:13px;color:#767676;margin:2px 0}
ol,ul{margin:8px 0;padding-left:24px}
li{margin:5px 0}
code,pre{font-family:Menlo,Consolas,monospace;font-size:13px}
code{overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:8px 0;padding:8px 0;border-top:1px solid #eee;
 border-bottom:1px solid #eee}
pre+pre{border-top:0;margin-top:-8px}
.foot{margin-top:48px;font-size:13px}
@page{margin:12mm}
@media print{
 body{font-size:9.5pt;line-height:1.3}
 main{max-width:none;padding:0}
 h1{font-size:17pt;margin:0 0 4pt}
 h2{font-size:13pt;margin:12pt 0 4pt;padding-top:5pt;break-after:avoid}
 h3{font-size:10.5pt;margin:9pt 0 3pt;break-after:avoid}
 h4{font-size:9.5pt;margin:6pt 0 2pt;break-after:avoid}
 p{margin:3pt 0}
 ol,ul{margin:3pt 0;padding-left:16pt}
 li{margin:1pt 0}
 table{font-size:9pt;margin:3pt 0 4pt}
 th,td{padding:2pt 8pt 2pt 0}
 table.deck td{height:auto;padding:2pt 6pt}
 table.deck .s{display:inline;margin-right:4pt}
 .side{font-size:8pt;margin:0}
 ol.steps{columns:2;column-gap:18pt}
 .pair{display:flex;gap:18pt;align-items:flex-start}
 .pair>div{flex:1 1 0;min-width:0}
 li,tr,pre,table.deck,.wrap{break-inside:avoid}
 code,pre{font-size:8pt}
 pre{padding:3pt 0;margin:3pt 0}
 pre+pre{margin-top:-3pt}
 .stop{padding:6pt 8pt}
 .foot{margin-top:12pt}
}
"""


def _param_lines(params: list[dict], pauses: int, pause_last: bool) -> list[str]:
    out = []
    for p in params:
        name = f"<b>{esc(p.get('display_name', p.get('variable_name')))}</b> <span class=\"m\">" \
               f"({esc(p.get('variable_name'))})</span>"
        if p.get("variable_name") == "mount":
            choices = " or ".join(esc(c["display_name"]) for c in p.get("choices", []))
            default = next((c["display_name"] for c in p.get("choices", []) if c["value"] == p.get("default")),
                           p.get("default"))
            out.append(f"{name}: {choices}, default {esc(default)}. Set it in the App's Parameters step, while "
                       "setting up the run, to the side the pipette is on. Before start, the setup must show "
                       "that pipette as attached and calibrated.")
        elif p.get("variable_name") == "dry_run":
            where = "at the end" if pause_last and pauses == 1 else f"at each of its {pauses} pauses"
            out.append(f"{name}: default {'On' if p.get('default') else 'Off'}. <b>Leave it Off.</b> Off: the "
                       f"robot stops {where} with the photo reminder and waits for Resume. On: the reminder only "
                       "goes into the run log. Pipetting is the same either way: it is not a dry run.")
        elif p.get("variable_name") == "lift_mm":
            out.append(f"{name}: default {esc(p.get('default'))} mm, at most {esc(p.get('maximum', 3.0))} mm. "
                       "Adds the same height to every aspirate, dispense and mix. Keep it at 0 unless the "
                       "well-depth check in section 6 finds a plate's wells shallower than its definition.")
        else:
            out.append(f"{name}: {esc(p.get('description', ''))} (default {esc(p.get('default'))}).")
    return out


def _run_html(r: dict, prev: dict | None) -> list[str]:
    plan, n = r["plan"], r["n"]
    in_plate = r["layout"] == "plate"
    title = ("dilute in the 96-well plate" if in_plate else
             f"deep-well plate, then a {vol(plan['volumes_uL']['stamp'])} stamp")
    rel = f"protocols/{r['path'].name}"
    h = [f'<section id="run-{r["layout"]}">', f"<h3>Run {n}: {title}</h3>", f"<p><code>{esc(rel)}</code><br>"]
    status = r["proto"]["status"] if r["proto"] else None
    if r["problems"]:
        h.append(f'<span class="m">{esc(status or "file not found")}</span></p>')
        h.append(f'<p class="stop"><b>STOP.</b> This file does not match the plan on this sheet: '
                 f"{esc(', '.join(r['problems']))}. Run <code>python -m flexbench render-all</code>, then "
                 "<code>python -m flexbench.benchsheet</code>, before running.</p>")
    else:
        h.append(f'<span class="m">{esc(status)} Checked: this file runs the plan on this sheet (deck, loads, '
                 f"tips, {len(r['steps'])} steps).</span></p>")
    if prev:
        read = next(it for it in r["deck"] if it["name"].startswith("READ"))
        fresh = [f"empty flat plate {read['name']} in {read['slot']}"]
        fresh += [f"empty DW in {it['slot']}" for it in r["deck"] if it["name"] == "DW"]
        fresh.append(f"{len(r['tip_racks'])} full tip rack{'s' if len(r['tip_racks']) > 1 else ''} in "
                     f"{' and '.join(r['tip_racks'])}")
        prev_read = next(it["name"] for it in prev["deck"] if it["name"].startswith("READ"))
        h.append(f"<p><b>Before Run {n}:</b> {esc(prev_read)} off the deck after its photo. Fresh: "
                 f"{', '.join(fresh)}. RES: empty it (or take a fresh one), then fill as below.</p>")
    # deck grid (rows A at the back to D at the front, columns 1-3) beside RES when printed
    h.append('<div class="pair"><div>')
    h.append("<h4>Deck</h4>")
    h.append('<p class="side">Back of the robot</p>')
    h.append(f'<table class="deck" id="deck-{r["layout"]}">')
    for row in "ABCD":
        cells = []
        for col in (1, 2, 3):
            slot = f"{row}{col}"
            cells.append(f'<td><span class="s">{slot}</span> {esc(r["grid"].get(slot, ""))}</td>')
        h.append("<tr>" + "".join(cells) + "</tr>")
    h.append("</table>")
    h.append('<p class="side">Front</p>')
    h.append("</div><div>")
    res_slot = plan["deck"]["reservoir"]
    h.append(f"<h4>RES ({res_slot})</h4>")
    h.append(f'<div class="wrap"><table id="res-{r["layout"]}"><tr><th>Well</th><th>Load</th>'
             '<th class="n">Volume</th></tr>')
    for x in r["reservoir"]:
        what = "dye stock D" if x["contents"].startswith("dye") else x["contents"]
        h.append(f'<tr><td>{x["well"]}</td><td>{esc(what)}</td><td class="n">{vol(x["load_uL"])}</td></tr>')
    for w in r["reservoir_empty"]:
        h.append(f'<tr><td>{w}</td><td>leave empty (waste)</td><td class="n">0 &micro;L</td></tr>')
    h.append("</table></div>")
    h.append(f'<p class="m">Includes about {vol(DEAD_RES_UL)} left in each trough. A little more is fine, never '
             "less. The App's liquid setup lists the same volumes.</p>")
    h.append("</div></div>")
    h.append("<ul>")
    for it in r["deck"]:
        extra = f" <code>{esc(it['load_name'])}</code>" if it["load_name"] else ""
        h.append(f"<li><b>{it['slot']} {esc(it['name'])}</b>: {it['what']}{extra}</li>")
    h.append("<li>Every other slot empty. Every lid off. Every plate with A1 at the back left; RES with trough "
             "A1 on the left.</li></ul>")
    # tips, pipette, time
    racks = len(r["tip_racks"])
    tips = " and ".join(tip_text(t) for t in r["tip_types"])
    h.append("<h4>Tips, pipette, time</h4><ul>")
    h.append(f"<li>Tips: {r['tip_columns']} columns = {r['tips']} tips ({tips}): {racks} full "
             f"rack{'s' if racks > 1 else ''} in {' and '.join(r['tip_racks'])}.</li>")
    h.append(f"<li>Pipette: {pipette_text(plan['pipette'])} "
             f"<code>{esc(L.PIPETTES[plan['pipette']]['load_name'])}</code>, on the mount the parameter names."
             "</li>")
    h.append(f"<li>Time: about {minutes(r['seconds'])} of robot motion ({r['seconds']:.0f} s, timing model, not "
             "measured yet), plus setup and Labware Position Check.</li></ul>")
    # steps
    h.append(f"<h4>Steps ({len(r['steps'])})</h4>")
    h.append(f'<ol class="steps" id="steps-{r["layout"]}">')
    for s in r["steps"]:
        if s["pause"]:
            h.append(f"<li><b>{s['id']}</b> pause: {esc(s['text'])} <span class=\"m\">Then Resume; the run "
                     "ends.</span></li>")
        else:
            h.append(f"<li><b>{s['id']}</b> {esc(s['text'])} <span class=\"m\">({esc(s['detail'])})</span></li>")
    h.append("</ol>")
    h.append("</section>")
    return h


def render(sh: dict) -> str:
    runs, pred, rec, chk, bud, wat = sh["runs"], sh["pred"], sh["recipe"], sh["check"], sh["budget"], sh["water"]
    p1 = sh["plans"][LAYOUTS[0]]
    blank_cols = sorted({int(w[1:]) for w in pred["blank_wells"]})
    n_rows = len({w[0] for w in pred["dose_fraction"]})
    well = pred["read_volume_uL"]
    h = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
         '<meta name="viewport" content="width=device-width, initial-scale=1">',
         f"<title>Flex assay bench | {vol(well)} dye example</title>", f"<style>{CSS}</style></head><body><main>"]
    a = h.append
    a(f"<h1>{vol(well)} dyed-water example on the Flex</h1>")
    a(f'<p>For the model comparison, follow the <a href="{COMPARISON_GUIDE}">comparison guide '
      '(80 &micro;L per well)</a>.</p>')
    bad = [r for r in runs if r["problems"]]
    if bad:
        a('<p class="stop"><b>STOP.</b> ' + "; ".join(
            f"<code>protocols/{esc(r['path'].name)}</code> does not match its plan ({esc(', '.join(r['problems']))})"
            for r in bad) + ". Do not run it until the files are re-rendered and this sheet rebuilt.</p>")
    a("<p>" + "<br>".join(
        f"Run {r['n']}: " + ("dilute in the 96-well plate" if r["layout"] == "plate"
                             else f"deep-well plate, then a {vol(r['plan']['volumes_uL']['stamp'])} stamp")
        + f", about {minutes(r['seconds'])}." for r in runs) + "</p>")

    # 1 ---------------------------------------------------------------- the run
    a('<h2 id="s1">1 The run</h2>')
    a(f"<p>Dyed water, no biology. The Flex makes an {pred['n_levels']}-point, {pred['fold']:g}-fold serial "
      f"dilution of blue food dye in water: {n_rows} replicate rows (1 per nozzle), a water blank in column "
      f"{', '.join(str(c) for c in blank_cols)}, {vol(well)} in every well, from "
      f"{frac(pred['top_fraction'])} down to {frac(pred['bottom_fraction'])} of the dye stock. Filmed. "
      "It checks motion and dilution only. Afterwards the robot's dilution is compared with a dye standard "
      "made by hand from the same stock (STD).</p>")
    a(f"<p>Run 1 dilutes in the read plate itself. Run 2 dilutes in a deep-well plate, then stamps "
      f"{vol(sh['stamp_uL'])} into a fresh read plate. Same dye, same layout, same {vol(well)} per well.</p>")
    a("<p>On the day: checks (6), dye stock D (3), STD plate (4), cameras (5), Run 1 then Run 2 (2), then "
      "compare (5).</p>")

    # 2 ---------------------------------------------------------------- runs
    a('<h2 id="s2">2 Run 1, then Run 2</h2>')
    a("<h3>Start each run the same way</h3><ol>")
    a("<li>Opentrons App: import the run's protocol file and set the run up on the Flex.</li>")
    names = {p.get("variable_name"): p.get("display_name") for p in sh["params"]}
    a(f"<li>Parameters: <b>{esc(names.get('mount', 'Pipette mount'))}</b> = the side the pipette is on. "
      f"<b>{esc(names.get('dry_run', 'Skip pauses'))}</b> = Off. "
      f"<b>{esc(names.get('lift_mm', 'Raise heights (mm)'))}</b> = 0, or the value from the well-depth "
      "check (section 6).</li>")
    a("<li>Place the labware as in the run's deck grid: plates empty, tip racks full, every lid off. Every "
      "plate with A1 at the back left; RES with trough A1 on the left. Run Labware Position Check.</li>")
    a("<li>Fill RES as in the run's table.</li>")
    a("<li>Video rolling (section 5).</li>")
    a("<li>Say <b>PRACTICE</b> or <b>REAL</b> out loud. Then press start. Write down the clock time.</li>")
    a("<li>At the pause: READ off the deck, close the door, top-down photo beside STD (section 5), then "
      "Resume. The run ends; leave the video rolling.</li>")
    a("<li>Save the run log (section 5) as run1.json or run2.json.</li></ol>")
    a(f"<h3>The {len(sh['params'])} parameters</h3><ul>")
    for line in _param_lines(sh["params"], runs[0]["pauses"], runs[0]["pause_last"]):
        a(f"<li>{line}</li>")
    a("</ul>")
    ex = next(op for op in runs[0]["plan"]["ops"] if op["op"] == "group" and op["step"] == "serial_dilution")
    a(f'<p class="m">In the App and the run log each step starts with a comment such as '
      f'"{ex["id"]} {esc(ex["step"])}: {esc(ex["note"])}": the ids in the step lists below.</p>')
    for i, r in enumerate(runs):
        h += _run_html(r, runs[i - 1] if i else None)

    # 3 ---------------------------------------------------------------- dye stock
    a('<h2 id="s3">3 Dye stock D</h2>')
    a("<p>1 tube, labelled D, for everything: both runs and STD.</p>")
    a('<div class="wrap"><table id="stock"><tr><th>For</th><th class="n">D</th></tr>')
    for what, v in bud["items"]:
        a(f'<tr><td>{esc(what)}</td><td class="n">{vol(v)}</td></tr>')
    a(f'<tr><td>The plans need</td><td class="n">{vol(bud["need_uL"])}</td></tr></table></div>')
    a(f"<p><b>Make {ml(bud['make_uL'])}</b> in a {ml(bud['tube_uL'])} tube: {STOCK_MARGIN:g}x what the plans "
      "need, rounded up "
      f"to the next {ml(STOCK_ROUND_UL)}. The rest covers a repeat run and the adjusting below. The RES volumes "
      f"already include the trough's {vol(DEAD_RES_UL)}.</p>")
    a("<h4>Starting recipe</h4><ol>")
    a(f"<li>{ml(bud['make_uL'])} water, then {vol(bud['dye_start_uL'])} liquid blue food dye (about 1 in "
      f"{1 / DYE_START:g}). Mix: cap, invert 10x.</li>")
    a("<li>Best: a dye whose label lists only Brilliant Blue FCF (FD&amp;C Blue No. 1, E133). Food dyes "
      "differ in strength, so this is a start: adjust with the check below.</li></ol>")
    a("<h4>Strength check</h4><ol>")
    a(f"<li>1 well of a spare flat plate (not READ, not STD): {vol(chk['water_uL'])} water, then "
      f"{vol(chk['dye_uL'])} D. That is the top level, {frac(chk['fraction'])} of D. Mix: pipette up and "
      f"down {MIX_TIMES}x at {vol(chk['mix_uL'])}.</li>")
    a("<li>It should look deep blue but translucent: you can still see through it.</li>")
    a(f"<li>Plate reader free? Read the well at about {PEAK_NM} nm, the peak of Brilliant Blue FCF: "
      f"roughly {TOP_OD[0]} to {TOP_OD[1]} OD.</li>")
    room = int((bud["tube_uL"] - bud["make_uL"] - bud["dye_start_uL"]) // bud["adjust_water_uL"])
    a(f"<li>Too pale: add {vol(bud['adjust_dye_uL'])} dye to D. Too dark: add {ml(bud['adjust_water_uL'])} "
      f"water to D (room for {room} in the tube; still too dark: make a new D, {ml(bud['make_uL'])} water, then "
      f"{vol(bud['adjust_dye_uL'])} dye). Mix D (cap, invert 10x), then check again in a fresh well. The exact "
      "strength does not matter: STD comes from the same D.</li>")
    a("<li>Write down what went in: dye ________ &micro;L, water ________ mL.</li></ol>")
    a(f"<p class=\"m\">Water: about {ml(round(wat['total_uL'], -2))} in all (" + ", ".join(
        f"{esc(w)} {vol(v)}" for w, v in wat["items"]) + f"). Have {ml(wat['have_uL'])} ready, 1 source for "
      "everything (deionized if there is one).</p>")

    # 4 ---------------------------------------------------------------- hand standard
    inter = rec["intermediate"]
    a('<h2 id="s4">4 Hand-made standard STD</h2>')
    a("<p>Made by hand from D, apart from the robot, after the strength check (D final). Each level comes "
      "straight from D" + (", or for the palest levels from 1 intermediate tube I made from D" if inter else "")
      + f". Never from another level. Smallest hand volume: {vol(min(hand_volumes(rec, chk)))}.</p>")
    a(f"<p>STD plate: a second flat plate of the same type as READ, {vol(rec['well_uL'])} per well like READ: "
      "same liquid height, same path length.</p><ol>")
    if inter:
        a(f'<li id="std-intermediate">Tube I ({frac(inter["fraction"])} of D): {vol(inter["water_uL"])} water, '
          f"then {vol(inter['dye_uL'])} D. Mix: pipette up and down {MIX_TIMES}x at {vol(inter['mix_uL'])}.</li>")
    tubes = [x["tube"] for x in rec["levels"]]
    a(f"<li>Tubes {_span(tubes)}, 1.5 mL, {vol(rec['level_uL'])} each: water first, then D"
      + (" or I" if inter else "") + f" as in the table. Mix each: pipette up and down {MIX_TIMES}x at "
      f"{vol(rec['mix_uL'])}. Fresh tip each time.</li>")
    a(f"<li>STD plate: {vol(rec['well_uL'])} of each tube into its well. Blank: {vol(rec['blank']['water_uL'])} "
      f"water into {rec['blank']['well']}.</li></ol>")
    a('<div class="wrap"><table id="std-levels"><tr><th>Tube</th><th>Well</th><th class="n">Water</th>'
      '<th class="n">Then</th><th class="n">Of D</th></tr>')
    if inter:
        a(f'<tr><td>I</td><td>-</td><td class="n">{vol(inter["water_uL"])}</td>'
          f'<td class="n">{vol(inter["dye_uL"])} D</td><td class="n">{frac(inter["fraction"])}</td></tr>')
    for x in rec["levels"]:
        a(f'<tr><td>{x["tube"]}</td><td>{x["well"]}</td><td class="n">{vol(x["water_uL"])}</td>'
          f'<td class="n">{vol(x["dye_uL"])} {x["from"]}</td><td class="n">{frac(x["fraction"])}</td></tr>')
    a(f'<tr><td>blank</td><td>{rec["blank"]["well"]}</td><td class="n">{vol(rec["blank"]["water_uL"])}</td>'
      '<td class="n">-</td><td class="n">0</td></tr></table></div>')
    a(f"<p class=\"m\">Make STD before Run 1 and keep its lid on between photos: it goes beside READ in the "
      f"photo of every run. Its known levels turn photo values into dye fractions; {rec['blank']['well']} should "
      f"look like READ column {', '.join(str(c) for c in blank_cols)}.</p>")

    # 5 ---------------------------------------------------------------- cameras and records
    a('<h2 id="s5">5 Cameras and records</h2>')
    a(f"<p>Every <code>python -m flexbench</code> command on this sheet runs on the laptop, in the project "
      f"folder, with its venv on:</p><pre>source {VENV}</pre><ul>")
    a("<li><b>Video</b>: side or front view of the deck, the whole run. Start it before pressing start.</li>")
    a("<li><b>Start time</b>: " + " ".join(f"Run {r['n']} ________" for r in runs) + "</li>")
    a("<li><b>Photo</b> at the end of each run: top-down, READ on the left and STD on the right, both with A1 "
      "at the top left, lids off, on a white card or a light box. Same even light on both, no glare, HDR off "
      "if the camera allows, plates filling most of the frame. 2 or 3 shots, in the least compressed format "
      "the camera offers.</li>")
    a("<li><b>Run log</b>: download it from the App (the run's menu, Download run log, JSON), or:"
      "<pre>python -m flexbench robot pull --host IP --run ID</pre>which prints where it saved the file. IP: "
      "the robot's address, in the App's Networking settings for the robot. ID: "
      "<code>python -m flexbench robot runs --host IP</code> lists the recent runs. Name the logs run1.json "
      "and run2.json, in the project folder.</li>")
    a(f"<li><b>Plate reader</b> free? Read READ and STD near {PEAK_NM} nm and save each as CSV (Well,value).</li>"
      "</ul>")
    a("<h3>Compare, on the laptop</h3>")
    a("<p>Photo to numbers: the photo command turns 1 top-down photo into per-well values (CSV: Well,value), "
      "1 file for READ and 1 for STD. PHOTO1 is Run 1's best photo (.jpg or .heic), PHOTO2 Run 2's. Each X,Y "
      "is that well's pixel centre (A1, A12, H1 and H12 of READ; A1 and H1 of STD), read off the photo in any "
      "viewer that shows pixel coordinates. Then open the overlay: every ring must sit inside its well. With a "
      "plate reader instead, save its CSV files under the same names and skip the photo command.</p>")
    for r in runs:
        a(f"<p>Run {r['n']}:</p><pre>{photo_command(r['n'])}</pre><pre>{ingest_command(r['n'], r['layout'])}</pre>")
    a("<p>Each ingest prints predicted next to observed: robot time per step, fold per step, wells off plan, "
      "tips.</p>")
    bey = sh["beyond"]
    if bey:
        palest = next(x["tube"] for x in rec["levels"] if x["fraction"] == bey["palest"])
        fr = sorted(bey["fractions"])
        span = frac(fr[0]) if len(fr) == 1 else f"{frac(fr[0])} to {frac(fr[-1])}"
        a(f"<p>{_cols(bey['cols'], cap=True)} of READ ({span} of D) {'is' if len(fr) == 1 else 'are'} paler "
          f"than STD's palest level ({palest}, {frac(bey['palest'])}): the standard does not reach "
          f"{'it' if len(fr) == 1 else 'them'}, so the dye fraction there is extrapolated, and a well that reads "
          f"at or below the blank counts as off plan. Judge the robot first on {_cols(bey['inside'])}.</p>")

    # 6 ---------------------------------------------------------------- check on site
    n_runs = len(runs)
    racks = sum(len(r["tip_racks"]) for r in runs)
    tip_kinds = sorted({t for r in runs for t in r["tip_types"]})
    pips = sorted({r["plan"]["pipette"] for r in runs})
    n_dw = sum("dilution" in r["plan"]["deck"] for r in runs)
    a('<h2 id="s6">6 Check on site before starting</h2>')
    a("<p>The protocols are written for the labware definitions named below. The plates you have stand in "
      f"for them: {esc(L.LABWARE['plate96']['dye_run'])} for the Corning definition and the "
      f"{esc(L.LABWARE['deep96']['dye_run'])} for the NEST one. Labware Position Check corrects where a "
      "plate sits, not how deep its wells are, so check the depth once before Run 1.</p>")
    a("<p><b>Well-depth check.</b> With a ruler or caliper, measure one well of each item from the rim to "
      "the floor at its centre. The tip goes 1 mm above the floor the definition expects. If a real well is "
      "shallower than the definition, set <b>Raise heights (mm)</b> to the difference, rounded up to the "
      "next 0.5 mm, in the App's Parameters step, for both runs. If it is more than 3 mm shallower, do not "
      "run: that plate needs its own labware definition first. Deeper wells need no change.</p><ul>")
    reads = ", ".join(next(it["name"] for it in r["deck"] if it["name"].startswith("READ")) for r in runs)
    a(f"<li><b>Flat plates</b>: {n_runs + 2} ({reads}, STD, 1 spare). Expected: {lw_text('plate96')} "
      f"<code>{L.LABWARE['plate96']['load_name']}</code>. {_depth_text('plate96')}</li>")
    a(f"<li><b>Deep-well plate</b> DW: {n_dw}. Expected: {lw_text('deep96')} "
      f"<code>{L.LABWARE['deep96']['load_name']}</code>. {_depth_text('deep96')}</li>")
    a(f"<li><b>Reservoir</b> RES: 1 per run ({n_runs}), or 1 emptied between runs. Expected: {lw_text('res12')} "
      f"<code>{L.LABWARE['res12']['load_name']}</code>. {_depth_text('res12')}</li>")
    per_run = ", ".join(f"{len(r['tip_racks'])} for Run {r['n']}" for r in runs)
    a(f"<li><b>Tips</b>: {racks} full racks ({per_run}; a repeat run needs its own) of " + " and ".join(
        f"{tip_text(t)} <code>{L.TIPS[t]['load_name']}</code>" for t in tip_kinds) + ".</li>")
    a("<li><b>Pipette</b>: " + " and ".join(
        f"{pipette_text(p)} <code>{L.PIPETTES[p]['load_name']}</code>" for p in pips)
      + ". Which mount? Set the parameter to match.</li>")
    a(f"<li><b>Trash bin</b> in {p1['deck']['trash']}.</li>")
    a(f"<li><b>Robot software</b> new enough for API {API_LEVEL} (Flex software 8.0 or later); the App says if "
      "not.</li>")
    a(f"<li><b>Plate reader</b>: is one free? Absorbance near {PEAK_NM} nm, and does it take the READ "
      "plate?</li>")
    a(f"<li><b>Hand pipettes</b>: {', '.join(sh['pipettes'])}; a 10 mL serological pipette for RES and D. "
      f"{len(tubes) + (1 if inter else 0)} tubes of 1.5 mL ({_span(tubes)}" + (", I" if inter else "")
      + f"), 1 tube of {ml(bud['tube_uL'])} (D).</li>")
    a("<li><b>Cameras</b>: 1 for the side or front video, 1 for top-down photos, a stand, a white card or a "
      "light box big enough for 2 plates side by side.</li>")
    a("<li><b>Laptop</b>: the project folder with its venv (section 5), on the robot's network for "
      "<code>robot pull</code>.</li>")
    a("<li><b>Dye and water</b>: liquid blue food dye; water as in section 3.</li></ul>")

    # 7 ---------------------------------------------------------------- safety and stopping
    a('<h2 id="s7">7 Safety and stopping</h2><ul>')
    a("<li>Hands out of the deck while the robot moves.</li>")
    a("<li>Pause: in the App or on the touchscreen. Resume continues the run.</li>")
    a("<li>Stop for good: Cancel run. It cannot be resumed.</li>")
    a("<li>Tip missed, liquid outside a well, anything unexpected: Pause. Note the step: the last g-line "
      "(g001, g002, ...) in the run log. Photograph the deck. Cancel only if the run cannot go on.</li>")
    a("<li>Water and food dye only. Gloves: the dye stains. Wipe spills with paper towel.</li>")
    a("<li>Water results stay separate from any biology results. Never pool them.</li></ul>")
    a(f'<p class="m foot">Built by <code>python -m flexbench.benchsheet</code> (flexbench {esc(__version__)}) '
      "from the 2 dye plans and their protocol files. Change the plans, then rebuild; do not edit this page."
      "</p>")
    a("</main></body></html>")
    return "\n".join(h) + "\n"


def write(out=OUT, proto_dir=PROTO_DIR) -> tuple[pathlib.Path, dict]:
    out = pathlib.Path(out)
    sh = sheet(proto_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(sh), encoding="ascii")
    return out, sh


def _rel(path) -> str:
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.benchsheet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT), help="HTML file to write (default bench/thursday_dye_run.html)")
    ap.add_argument("--protocols", default=str(PROTO_DIR), help="folder holding the rendered dye protocols")
    a = ap.parse_args(argv)
    path, sh = write(a.out, a.protocols)
    print(f"bench sheet: {_rel(path)}")
    for r in sh["runs"]:
        state = "matches its plan" if not r["problems"] else "STOP: " + ", ".join(r["problems"])
        print(f"  Run {r['n']} {r['path'].name}: {minutes(r['seconds'])}, {r['tip_columns']} tip columns; {state}")
    return 1 if any(r["problems"] for r in sh["runs"]) else 0


if __name__ == "__main__":
    sys.exit(main())
