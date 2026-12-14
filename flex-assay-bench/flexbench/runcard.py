"""Run cards: one printable page per assay protocol file, for the operator at the Flex.

    python -m flexbench.runcard        writes bench/run_cards.html

Each card gives the deck, what to load and when (with the Raise heights the loads cover), the tips, the Opentrons
App steps, the operator's steps in order with their times, and the operator inputs still open. It is built from the
same plans as the protocol files. Robot times are SIMULATED by the timing model (untested); nothing on it has run on a
robot.
"""
from __future__ import annotations

import argparse
import html
import json
import pathlib
import re

from . import __version__, protocols
from . import labware as L
from .design import Config, build
from .render_flex import layout, lift_line, liquids_ready
from .sim import Sim

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "run_cards.html"
MANIFEST = ROOT / "protocols" / "manifest.json"
TITLE = {"ip1": "IP-One (IP1)", "camp_gs": "cAMP Gs", "camp_gi": "cAMP Gi", "barr": "beta-arrestin"}
SHORT = {"pcr96": "SRC", "deep96": "DW", "res12": "RES", "plate96": "ASSAY", "plate384": "ASSAY 384",
         "plate96s": "STD"}

CSS = """*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:#fff;color:#000;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;font-weight:300;
 font-size:15px;line-height:1.5}
main{max-width:760px;margin:0 auto;padding:40px 20px 72px}
h1{font-weight:300;font-size:28px;line-height:1.2;margin:0 0 8px}
h2{font-weight:300;font-size:22px;line-height:1.25;margin:52px 0 6px;padding-top:18px;border-top:1px solid #ddd}
h3{font-weight:400;font-size:16px;margin:20px 0 6px}
p{margin:6px 0}
b{font-weight:500}
.m{color:#767676}
.stop{border:1px solid #000;padding:10px 12px;margin:14px 0}
table{border-collapse:collapse;width:100%;margin:6px 0 10px;font-size:14px}
th{font-weight:400;color:#767676;text-align:left;border-bottom:1px solid #ccc;padding:4px 8px 4px 0}
td{padding:4px 8px 4px 0;border-bottom:1px solid #eee;vertical-align:top}
td.n,th.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
table.deck{table-layout:fixed;margin:2px 0}
table.deck td{border:1px solid #ccc;padding:5px 7px;height:52px;width:33.33%;font-size:13px}
table.deck .s{display:block;font-size:12px;color:#767676}
.side{font-size:12px;color:#767676;margin:2px 0}
ol,ul{margin:6px 0;padding-left:22px}
li{margin:4px 0}
code{font-family:Menlo,Consolas,monospace;font-size:12px;overflow-wrap:anywhere}
.foot{margin-top:40px;font-size:12px}
@page{size:auto;margin:12mm}
@media print{
 body{font-size:8.5pt;line-height:1.28}
 main{max-width:none;padding:0}
 h1{font-size:15pt}
 h2{font-size:12.5pt;margin:0 0 3pt;padding-top:0;border-top:0}
 h3{font-size:9.5pt;margin:6pt 0 2pt;break-after:avoid}
 p{margin:2pt 0}
 ol,ul{margin:2pt 0;padding-left:14pt}
 li{margin:1pt 0}
 table{font-size:8pt;margin:2pt 0 3pt}
 th,td{padding:1pt 6pt 1pt 0}
 table.deck td{height:auto;padding:2pt 4pt;font-size:7.5pt}
 table.deck .s{display:inline;margin-right:3pt}
 .side{font-size:7pt;margin:0}
 .pair{display:flex;gap:14pt;align-items:flex-start}
 .pair>div{flex:1 1 0;min-width:0}
 .card{break-before:page}
 li,tr,table.deck{break-inside:avoid}
 code{font-size:7.5pt}
 .stop{padding:4pt 6pt;margin:4pt 0}
 .foot{margin-top:10pt}
}"""


def e(x) -> str:
    return html.escape(str(x), quote=False)


def assay_files(specs=protocols.SPECS) -> list[tuple]:
    """(file name, plan, days) for each assay protocol file, one plan per assay and format."""
    plans, out = {}, []
    for assay, fmt, pip, days, part, extra in specs:
        if assay == "dye":
            continue
        key = (assay, fmt, pip, tuple(sorted(extra.items())))
        if key not in plans:
            plans[key] = build(Config(assay=assay, fmt=fmt, pipette=pip, **extra))
        out.append((protocols.file_name(assay, fmt, pip, part), plans[key], days))
    return out


def motion_before_pauses(plan: dict, days) -> tuple[list[float], float]:
    """Robot motion (s, timing model) from Start to each pause of the days given, and in all."""
    sim = Sim(plan, seed=0, nominal=True, infinite=True).run(days=days)
    motion, before = 0.0, []
    for ev in sim.events:
        if ev["commandType"] == "waitForResume":
            before.append(motion)
        else:
            motion += ev["completedAt"] - ev["startedAt"]
    return before, motion


def depth_mm(role: str) -> float | None:
    """The definition's well depth, as the bench sheet's depth check reads it."""
    try:
        from opentrons.protocols.labware import get_labware_definition
        return float(get_labware_definition(L.LABWARE[role]["load_name"])["wells"]["A1"]["depth"])
    except Exception:  # noqa: BLE001
        return None


def status_of(name: str, manifest: dict) -> str:
    row = manifest.get(name)
    if row and row.get("ot_ok"):
        return f"opentrons_simulate {row['ot_sim']}; NOT yet run on a robot."
    if row and row.get("ot_ok") is False:
        return "opentrons_simulate FAILED: do not run."
    return "NOT yet checked with opentrons_simulate; NOT yet run on a robot."


def deck_grid(labware: dict, tipracks: list, stand: set) -> str:
    cell = {L.TRASH_SLOT: "Trash"}
    for role, (load_name, slot, _label) in labware.items():
        cell[slot] = SHORT[role] + (" (stand-in)" if role in stand else "")
    for tips, _load_name, slot in tipracks:
        cell[slot] = f"Tips {tips[1:]} uL"
    rows = ["<p class=\"side\">Back of the robot</p><table class=\"deck\">"]
    for r in "ABCD":
        rows.append("<tr>" + "".join(f"<td><span class=\"s\">{r}{c}</span> {e(cell.get(f'{r}{c}', ''))}</td>"
                                     for c in (1, 2, 3)) + "</tr>")
    rows.append("</table><p class=\"side\">Front</p>")
    return "\n".join(rows)


def load_table(rows: list) -> str:
    out = ["<table><tr><th>Where</th><th>What</th><th class=\"n\">uL</th><th>When</th></tr>"]
    std = [r for r in rows if r[0] == "deep96"]
    for lw_, w, what, vol, when in rows:
        if lw_ == "deep96":
            continue
        where = {"res12": "RES", "pcr96": "SRC"}[lw_] + f" {w}"
        out.append(f"<tr><td>{where}</td><td>{e(what)}</td><td class=\"n\">{vol:g}</td><td>{e(when)}</td></tr>")
    if std:
        out.append(f"<tr><td>DW A12-H12</td><td>standards Std0 (A12) to Std7 (H12), each</td>"
                   f"<td class=\"n\">{std[0][3]:g}</td><td>{e(std[0][4])}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def card(name: str, plan: dict, days, manifest: dict) -> str:
    r, k = plan["ready"], plan["kit"]
    ops, labware, tipracks = layout(plan, days)
    rows = liquids_ready(plan, days)
    stand = {s["role"] for s in r["stand_ins"]} & set(labware)
    lift = r["lift_max_mm"]
    before, motion = motion_before_pauses(plan, days)
    two_day = days is not None and len({op.get("day", 1) for op in plan["ops"]}) > 1
    day = f", day {days[0]}" if two_day else ""
    title = f"{TITLE[plan['assay']]} {plan['fmt']}-well{day}"
    a = [f"<section class=\"card\" id=\"{e(name[:-3])}\">",
         f"<h2>{e(title)} <span class=\"m\">protocols/{e(name)}</span></h2>",
         f"<p class=\"m\">{e(k['kit'])}; {e(k['manual'])}. {e(status_of(name, manifest))} About "
         f"{motion / 60:.1f} min of robot motion{e(day)} (SIMULATED: timing model, untested), plus the pauses below."
         "</p>"]
    if not r["cells_ok"]:
        a.append(f"<p class=\"stop\"><b>{e(r['cells_note'])}.</b> Water runs only on a standard-depth Corning 384 "
                 "flat plate (3640, 3662, 3680, 3700, 3701 or 3702). Never put the kits' low-volume plate on this "
                 "file before it has a measured definition: its floor is higher, so the tips would hit it.</p>")
    a.append("<div class=\"pair\"><div><h3>Deck</h3>")
    a.append(deck_grid(labware, tipracks, stand))
    a.append("</div><div><h3>Load</h3>")
    a.append(load_table(rows))
    a.append(f"<p class=\"m\">Volumes include the dead volume; the loads cover Raise heights up to {lift:g} mm. "
             "A little more is fine, never less. The App's liquid setup lists the same volumes.</p></div></div>")
    a.append("<h3>Labware</h3><ul>")
    for role, (load_name, slot, label) in labware.items():
        what = next((s["what"] for s in r["stand_ins"] if s["role"] == role), None)
        a.append(f"<li><b>{slot} {SHORT[role]}</b>: {e(label)} <code>{e(load_name)}</code>"
                 + (f". STAND-IN: {e(what)}" if what else "") + "</li>")
    a.append("<li>Every plate with A1 at the back left; RES with trough A1 on the left. Every other slot empty.</li>"
             "</ul>")
    recipes = [(w, plan["reservoir"][w]["recipe"]) for lw_, w, *_ in rows if lw_ == "res12"]
    a.append("<h3>Recipes</h3><ul>" + "".join(f"<li><b>{w}</b>: {e(t)}</li>" for w, t in recipes) + "</ul>")
    if plan.get("standards_recipe") and any(x[0] == "deep96" for x in rows):
        a.append("<h3>Standards</h3><ul>" + "".join(f"<li>{e(ln)}</li>" for ln in plan["standards_recipe"]["lines"])
                 + "</ul>")
    n_tips = {}
    for op in ops:
        if op["op"] == "group":
            n_tips[op["tips"]] = n_tips.get(op["tips"], 0) + 1
    racks = ", ".join(f"{t[2]} ({t[0][1:]} uL)" for t in tipracks)
    a.append(f"<h3>Tips</h3><p>Full racks in {e(racks)}. This file uses "
             + ", ".join(f"{n} column{'s' if n != 1 else ''} of {t[1:]} uL" for t, n in sorted(n_tips.items()))
             + "; every type keeps a spare column." + (" Each day starts every rack at column 1: put in full racks."
                                                       if two_day else "") + "</p>")
    depth = [f"{SHORT[role]} {d:g} mm" for role in labware if role != "res12" and (d := depth_mm(role)) is not None]
    a.append("<h3>Before Start: well-depth check</h3><p>With a ruler or caliper, measure one well of each plate from "
             "the rim to the floor at its centre (definition depths: " + e("; ".join(depth)) + "). The tip goes 1 mm "
             "above the floor the definition expects. "
             + (f"If a well is shallower than its definition by up to {lift:g} mm, set Raise heights (mm) to the "
                f"difference, rounded up to the next {r['lift_step_mm']:g} mm. If it is more than {lift:g} mm "
                "shallower, do not run this file, water or cells: that plate needs its own labware definition first "
                "(or, for a 96-well plate that is shallower all over, a plan built with a larger max_lift_mm, which "
                "raises every dead volume)."
                if lift else "If a well is shallower than its definition, do not run this file, water or cells: "
                             "that plate needs its own labware definition first.")
             + " Deeper wells need no change.</p>")
    lpc = ("an empty plate of the same type in B2: the cell plate stays in the incubator until the bring-plate pause"
           if plan["assay"] == "barr" and days == [2] else "plates empty, tip racks full, every lid off")
    a.append("<h3>Opentrons App</h3><ol>"
             f"<li>Import <code>protocols/{e(name)}</code> and set up the run on the Flex.</li>"
             "<li>Runtime parameters: <b>Pipette mount</b> = the side the pipette is on. "
             + (f"<b>Raise heights (mm)</b> = 0, or the depth-check value (0 to {lift:g} mm). " if lift else
                "Raise heights is not offered (the loads cover 0 mm). ")
             + "Skip pauses is not offered.</li>"
             f"<li>Place the labware as in the deck grid ({e(lpc)}). Run Labware Position Check.</li>"
             "<li>Load what the table says before Start. Keep the rest for its pause.</li>"
             "<li>Say <b>PRACTICE</b> or <b>REAL</b> out loud, then press Start. Write down the clock time.</li>"
             "</ol>")
    a.append("<h3>Operator steps <span class=\"m\">(robot times SIMULATED: timing model, untested)</span></h3><ol>")
    pauses = [op for op in plan["ops"] if op["op"] == "pause" and (days is None or op.get("day", 1) in days)]
    for i, (op, t) in enumerate(zip(pauses, before)):
        off = (f" <span class=\"m\">Off the deck: {op['minutes']:g} min ({e(op['where'])}).</span>"
               if op.get("minutes") else "")
        when = ("right after Start, before the robot moves" if t == 0 else
                "right after the step before, with no robot motion between" if i and t == before[i - 1]
                else f"pause after about {t / 60:.1f} min of robot motion")
        parts = [x for x in re.split(r"(?<=[.)])\s+(?=[A-Z])", op["text"]) if x.strip()]
        body = (e(op["text"]) if len(parts) < 2 else
                "<ol type=\"a\">" + "".join(f"<li>{e(x)}</li>" for x in parts) + "</ol>")
        a.append(f"<li><b>{e(op['step'].replace('_', '-'))}</b> <span class=\"m\">({when})</span>:{off} "
                 f"{body}</li>")
    a.append("<li>Save the run log from the App (Download run log) next to this run's files.</li></ol>")
    a.append("<h3>Operator inputs</h3><ul>" + "".join(
        f"<li><b>{e(x['name'])}</b>: {'OPEN' if x['value'] is None else e(format(x['value'], 'g'))} "
        f"<span class=\"m\">({e(x['note'])})</span></li>" for x in r["operator_inputs"]) + "</ul>")
    a.append("<p class=\"m\">" + e(lift_line(plan)) + " Mixes run as aspirate and dispense pairs with push-out 0 "
             "in the liquid (pip.mix at apiLevel 2.20 pushes out on its last dispense; final_push_out needs "
             "apiLevel 2.24).</p>")
    warns = [c for c in plan["checks"] if not c["ok"]]
    if warns:
        a.append("<h3>Open checks</h3><ul>" + "".join(
            f"<li><b>{e(c['name'])}</b> <span class=\"m\">({e(c['level'])})</span>: {e(c['detail'])}</li>"
            for c in warns) + "</ul>")
    a.append("</section>")
    return "\n".join(a)


def page(files: list[tuple], manifest: dict) -> str:
    a = ["<!DOCTYPE html>", "<html lang=\"en\"><head><meta charset=\"utf-8\">",
         "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
         "<title>Flex assay bench | run cards</title>", f"<style>\n{CSS}\n</style></head><body><main>",
         "<h1>Run cards: the assay protocol files</h1>",
         f"<p>One card per protocol file ({len(files)}): deck, loads, tips, App steps, the operator's steps in order "
         "and the inputs still open. Printed (A4 or Letter), each card starts on a new page.</p>",
         "<p class=\"m\">Built from the same plans as the protocol files. Robot times are SIMULATED by the timing "
         "model (untested). None of these files has run on a robot yet.</p>",
         "<ul>" + "".join(f"<li><a href=\"#{e(n[:-3])}\">{e(n)}</a></li>" for n, _, _ in files) + "</ul>"]
    for name, plan, days in files:
        a.append(card(name, plan, days, manifest))
    a.append(f"<p class=\"m foot\">Built by <code>python -m flexbench.runcard</code> (flexbench {__version__}) from "
             "the assay plans and their protocol files. Change the plans, then rebuild; do not edit this page.</p>")
    a.append("</main></body></html>")
    return "\n".join(a) + "\n"


def write(out: pathlib.Path = OUT, manifest_path: pathlib.Path = MANIFEST) -> pathlib.Path:
    manifest = {}
    if manifest_path.exists():
        manifest = {pathlib.Path(r["file"]).name: r for r in json.loads(manifest_path.read_text())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page(assay_files(), manifest))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.runcard", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--manifest", default=str(MANIFEST))
    a = ap.parse_args(argv)
    print(f"run cards: {write(pathlib.Path(a.out), pathlib.Path(a.manifest))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
