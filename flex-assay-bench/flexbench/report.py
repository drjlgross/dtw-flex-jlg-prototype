"""One-page HTML report: the missed-transfer milestone, model scores, sim-to-real
pairs, failed runs and the next experiment. Pure white, Helvetica Light."""
from __future__ import annotations

import html
import math

from . import labware as L
from . import vendor

COMPARISON_GUIDE = ("https://github.com/di-omics/ot-flex-automation/tree/"
                    "c1eecdef59a88e8f8a40e557164a02babb1c1d5a/bench")

KIND_LABEL = {
    "clean": "Clean run",
    "fault_well": "One assay well missed its compound",
    "genuine_partial": "Genuine partial agonist",
    "fault_prep": "One series never got its stock",
    "genuine_low_potency": "Genuine low potency",
    "fault_serial": "Missed serial-dilution step",
    "genuine_glare": "Genuine, glare on one well in the photo",
    "fault_partial_well": "Part-volume compound addition",
}
PAIR_ORDER = ["genuine_partial", "fault_prep", "genuine_low_potency", "fault_serial", "clean", "fault_well",
              "genuine_glare", "fault_partial_well"]
ASSAY_LABEL = {"ip1": "IP-One (Gq)", "camp_gs": "cAMP Gs", "camp_gi": "cAMP Gi", "barr": "beta-arrestin",
               "dye": "dyed water"}

CSS = """
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#111;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;font-weight:300;
 font-size:15px;line-height:1.5}
main{max-width:1000px;margin:0 auto;padding:56px 32px 96px}
h1{font-weight:300;font-size:34px;margin:0;letter-spacing:-.01em}
h2{font-weight:400;font-size:13px;letter-spacing:.08em;text-transform:uppercase;margin:52px 0 14px;
 padding-top:18px;border-top:1px solid #e6e6e6}
p{margin:6px 0 10px;max-width:780px}
.sub{color:#666}
.small{font-size:13px;color:#666}
.tag{display:inline-block;font-size:11px;letter-spacing:.08em;text-transform:uppercase;border:1px solid #bbb;
 border-radius:2px;padding:1px 7px;color:#555;margin-right:6px;font-weight:400}
.tag.warn{border-color:#c0392b;color:#c0392b}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0 6px}
th{font-weight:400;color:#777;text-align:left;border-bottom:1px solid #ddd;padding:6px 8px;vertical-align:bottom}
td{padding:6px 8px;border-bottom:1px solid #f1f1f1;vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.muted td{color:#999}
.plates{display:flex;gap:36px;flex-wrap:wrap;margin:10px 0 4px}
.plate figcaption{font-size:13px;color:#666;margin-top:4px}
.key{font-size:13px;color:#666;display:flex;gap:18px;flex-wrap:wrap;margin:4px 0 10px}
.key span{display:inline-flex;align-items:center;gap:6px}
code{font-family:Menlo,Consolas,monospace;font-size:13px;background:#f6f6f6;padding:1px 5px;border-radius:2px}
pre{font-family:Menlo,Consolas,monospace;font-size:13px;background:#f6f6f6;padding:10px 12px;border-radius:2px;
 overflow-x:auto;margin:6px 0 10px}
ul{margin:6px 0 10px;padding-left:20px}
li{margin:3px 0}
"""

DYE = "#2b4a9b"
RED = "#c0392b"


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(x, nd=2, dash="-") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return dash
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def minutes(sec) -> str:
    return "-" if sec is None else f"{sec / 60:.1f} min"


# ------------------------------------------------------------------ plate figure
def plate_svg(values: dict, vmax: float, truth=(), flagged=(), blank_col: int = 12, title: str = "") -> str:
    cell, r, padl, padt = 30, 11.5, 22, 20
    w, h = padl + 12 * cell + 6, padt + 8 * cell + 6
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}" '
           f'font-family="Helvetica Neue,Helvetica,Arial,sans-serif" font-size="10" fill="#999">']
    for c in range(1, 13):
        out.append(f'<text x="{padl + (c - 0.5) * cell:.1f}" y="12" text-anchor="middle">{c}</text>')
    for ri in range(8):
        out.append(f'<text x="8" y="{padt + (ri + 0.5) * cell + 3.5:.1f}" text-anchor="middle">{L.ROWS[ri]}</text>')
        for c in range(1, 13):
            wname = f"{L.ROWS[ri]}{c}"
            cx, cy = padl + (c - 0.5) * cell, padt + (ri + 0.5) * cell
            v = max(0.0, values.get(wname, 0.0))
            op = min(1.0, math.sqrt(v / vmax)) if vmax > 0 else 0.0
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{DYE}" fill-opacity="{op:.3f}" '
                       f'stroke="#d6d6d6" stroke-width="0.8"><title>{wname}: {v:.3f}</title></circle>')
            if wname in truth:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r + 2.6}" fill="none" stroke="{RED}" '
                           f'stroke-width="1.4" stroke-dasharray="3 2"/>')
            if wname in flagged:
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r - 3.5}" fill="none" stroke="#111" '
                           f'stroke-width="1.6"/>')
    out.append("</svg>")
    return "".join(out)


def _key() -> str:
    return ('<div class="key">'
            f'<span><svg width="16" height="16"><circle cx="8" cy="8" r="6" fill="{DYE}" fill-opacity=".8"/></svg>'
            'dye level (square-root scale)</span>'
            f'<span><svg width="18" height="18"><circle cx="9" cy="9" r="7.5" fill="none" stroke="{RED}" '
            'stroke-width="1.4" stroke-dasharray="3 2"/></svg>wells the miss changed (hidden from the check)</span>'
            '<span><svg width="16" height="16"><circle cx="8" cy="8" r="5" fill="none" stroke="#111" '
            'stroke-width="1.6"/></svg>wells the check flagged</span></div>')


# ------------------------------------------------------------------ sections
def _milestone(m: dict) -> str:
    sc = m["score"]
    vmax = max(m["plate_expected"].values()) or 1.0
    fault = m["fault"]
    s = ['<h2>1. One missed transfer, found from the plate</h2>',
         f'<p>{esc(m["plan_line"])}</p>',
         '<div class="plates">',
         '<figure class="plate" style="margin:0">' + plate_svg(m["plate_expected"], vmax, title="planned plate")
         + '<figcaption>Planned read plate (no fault)</figcaption></figure>',
         '<figure class="plate" style="margin:0">' + plate_svg(m["plate_observed"], vmax, truth=m["affected"],
                                                               flagged=m["flagged"], title="simulated plate")
         + f'<figcaption>Simulated run, seed {m["seed"]}, one missed transfer</figcaption></figure>',
         '</div>', _key()]
    s.append(f'<p><b>Injected</b> (hidden from the check): {esc(fault["where"])}.</p>')
    changed = ", ".join(m["affected"]) or "none (the miss landed where the dye is too pale to see)"
    flagged = ", ".join(m["flagged"]) or "none"
    s.append(f'<p><b>Changed wells</b>: {esc(changed)}. <b>Flagged</b>: {esc(flagged)}. '
             f'<b>Score</b>: precision {fmt(sc["precision"])}, recall {fmt(sc["recall"])}, F1 {fmt(sc["f1"])}.</p>')
    s.append(f'<p class="small">The check sees only what the cameras and a reader would see: each well against the '
             f'median of its column (all 8 rows carry the same series), and each well\'s volume against the plan. '
             f'Why it flagged: {esc(m["rationale"])}.</p>')
    sw = m.get("sweep")
    if sw:
        rows = "".join(
            f'<tr><td>{esc(k.replace("_", " "))}</td><td class="n">{v["n"]}</td><td class="n">{v["perfect"]}</td>'
            f'<td class="n">{fmt(v["mean_f1"])}</td><td class="n">{v["invisible"]}</td></tr>'
            for k, v in sw["by_step"].items())
        s.append(f'<p>Over {sw["n"]} seeded runs with one random missed transfer each, and {sw["clean_n"]} clean '
                 f'runs:</p><table><tr><th>Step that missed</th><th class="n">Runs</th>'
                 f'<th class="n">Every changed well flagged, no extras</th><th class="n">Mean F1</th>'
                 f'<th class="n">Miss not visible</th></tr>{rows}'
                 f'<tr><td>no fault (clean runs)</td><td class="n">{sw["clean_n"]}</td>'
                 f'<td class="n">{sw["clean_n"] - sw["clean_fp"]}</td><td class="n">-</td><td class="n">-</td></tr>'
                 f'</table><p class="small">"Not visible": the miss landed at the pale end of the series, where '
                 f'the change is smaller than 5 times the reader noise. Measure the detection limit of the camera '
                 f'with a physical dye standard.</p>')
    return "".join(s)


def _bench(b: dict | None) -> str:
    s = ['<h2>2. Model comparison: genuine response or handling error?</h2>']
    if not b:
        s.append('<p>Not run in this report. <code>python -m flexbench bench</code> runs it.</p>')
        return "".join(s)
    summ = b["summary"]
    s.append(f'<p>{summ["n_cases"]} held-out simulated cases ({esc(", ".join(ASSAY_LABEL[a] for a in b["assays"]))}; '
             f'seeds {esc(", ".join(str(x) for x in b["seeds"]))}). Each case is one plate: plate map, '
             f'camera volumes, robot log and reader export. Half carry a hidden handling error matched to a genuine '
             f'response that gives a similar pooled curve. Every policy gets the same packets and one extra '
             f'experiment: repeat one well, or test one new concentration.</p>')
    head = ('<tr><th>Policy</th><th>Version</th><th class="n">Call right</th><th class="n">Wells (F1)</th>'
            '<th class="n">Next experiment</th><th class="n">Curve recovered</th><th class="n">Overall</th>'
            '<th class="n">Median latency</th><th class="n">Cost</th></tr>')
    rows = []
    for name, p in summ["policies"].items():
        label = b["labels"].get(name, name)
        lat = p["latency_median_s"]
        lat_s = "-" if lat is None else (f"{lat * 1000:.1f} ms" if lat < 1 else f"{lat:.1f} s")
        cost = "-" if p["cost_usd_total"] is None else f"${p['cost_usd_total']:.2f}"
        ver = p["version"] or "-"       # a model that named no model: no name
        rows.append(f'<tr{" class=muted" if name == "oracle" else ""}><td>{esc(label)}</td><td>{esc(ver)}</td>'
                    f'<td class="n">{fmt(p["fault_call"])}</td><td class="n">{fmt(p["localization"])}</td>'
                    f'<td class="n">{fmt(p["next_choice"])}</td><td class="n">{fmt(p["recovery"])}</td>'
                    f'<td class="n"><b>{fmt(p["overall"])}</b></td><td class="n">{lat_s}</td>'
                    f'<td class="n">{cost}</td></tr>')
    for name, label in b.get("not_run", {}).items():
        rows.append(f'<tr class="muted"><td>{esc(label)}</td><td>not run yet</td>'
                    + '<td class="n">-</td>' * 7 + '</tr>')
    s.append('<table>' + head + "".join(rows) + '</table>')
    s.append('<p class="small">Overall = mean of call right, next experiment and curve recovered. Curve recovered: '
             'after the policy\'s exclusions and its one extra well, the focal compound\'s EC50 lands within 0.5 log '
             'units and its Emax (relative to the reference agonist) within 0.2 of the truth; half credit for one of '
             'the two. These are functional potency and efficacy, not binding affinity. The oracle reads the hidden '
             'cause and only marks the ceiling.</p>')
    pols = list(summ["policies"])
    head = '<tr><th>Case (pairs)</th><th>Cause</th>' + "".join(
        f'<th class="n">{esc(b["labels"].get(p, p))}</th>' for p in pols) + '</tr>'
    rows = []
    for k in PAIR_ORDER:
        if k not in summ["by_kind"]:
            continue
        v = summ["by_kind"][k]
        rows.append(f'<tr><td>{esc(KIND_LABEL[k])}</td><td>{"handling error" if k.startswith("fault") else "genuine"}'
                    f'</td>' + "".join(f'<td class="n">{fmt(v.get(p))}</td>' for p in pols) + '</tr>')
    s.append('<p>Overall score by case:</p><table>' + head + "".join(rows) + '</table>')
    return "".join(s)


def _sim_to_real(sr: dict) -> str:
    s = ['<h2>3. Sim to real (dyed water first)</h2>']
    s.append('<p>' + esc(sr["status"]) + '</p>')
    head = ('<tr><th>What</th><th>Predicted (simulation)</th><th>Observed (robot)</th><th>Difference</th>'
            '<th>How it is measured</th></tr>')
    rows = "".join(f'<tr><td>{esc(r["what"])}</td><td>{esc(r["predicted"])}</td><td>{esc(r.get("observed") or "-")}'
                   f'</td><td>{esc(r.get("diff") or "-")}</td><td class="small">{esc(r["how"])}</td></tr>'
                   for r in sr["rows"])
    s.append('<table>' + head + rows + '</table>')
    s.append('<p class="small">Water results and biology results are kept apart: nothing measured with dyed '
             'water is reported as an assay result.</p>')
    return "".join(s)


def _failed(items: list[str]) -> str:
    s = ['<h2>4. Failed runs</h2>']
    s.append('<ul>' + "".join(f'<li>{esc(x)}</li>' for x in items) + '</ul>' if items else '<p>None.</p>')
    return "".join(s)


def _next(items: list[str]) -> str:
    return '<h2>5. Next experiment</h2><ul>' + "".join(f'<li>{x}</li>' for x in items) + '</ul>'


def _protocols(protos: list[dict]) -> str:
    if not protos:
        return ""
    head = ('<tr><th>File</th><th>Assay</th><th>Plate</th><th>Pipette</th><th class="n">Motion</th>'
            '<th>opentrons_simulate</th><th>Plan checks</th></tr>')
    rows = []
    for p in protos:
        chk = "pass" if not p["blocking"] else "BLOCKED: " + "; ".join(p["blocking"])
        if p["warnings"]:
            chk += " (warning: " + "; ".join(p["warnings"]) + ")"
        rows.append(f'<tr><td><code>{esc(p["file"])}</code></td><td>{esc(ASSAY_LABEL.get(p["assay"], p["assay"]))}'
                    f'{esc(" " + p["part"]) if p.get("part") else ""}</td><td>{esc(p["fmt"])}-well</td>'
                    f'<td>{esc(p["pipette_name"])}</td><td class="n">{minutes(p["seconds"])}</td>'
                    f'<td>{esc(p["ot_sim"])}</td><td class="small">{esc(chk)}</td></tr>')
    return ('<h2>Protocols (Opentrons App, Flex, API 2.20)</h2><table>' + head + "".join(rows) + '</table>'
            '<p class="small">Motion time comes from flexbench\'s timing model; the robot\'s own run log replaces it '
            'after a real run. Off-deck incubations are pauses and are not counted.</p>')


def _sources(assays) -> str:
    items = []
    for a in assays:
        k = vendor.KITS.get(a)
        if not k or not k.get("url"):
            continue
        items.append(f'<li>{esc(ASSAY_LABEL[a])}: {esc(k["kit"])}. {esc(k["manual"])}. '
                     f'<a href="{esc(k["url"])}" style="color:#111">{esc(k["url"][:70])}...</a></li>')
    items.append('<li>Opentrons Flex Python Protocol API 2.20 (runtime parameters, push-out, low-volume mode).</li>')
    items.append('<li>PyLabRobot Opentrons Flex driver (pylabrobot.opentrons.Flex), for driving the same steps '
                 'without the App.</li>')
    return '<h2>Sources</h2><ul class="small">' + "".join(items) + '</ul>'


def render(data: dict) -> str:
    title = "Flex assay bench"
    parts = [f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{esc(title)}</title>'
             f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head><body><main>',
             f'<h1>{esc(title)}</h1>',
             f'<p class="sub">Opentrons Flex. Compound prep and serial dilution, then IP-One, cAMP and beta-arrestin. '
             f'Can a model tell a genuine dose response from a handling error, and pick the most informative next '
             f'experiment?</p>',
             f'<p><span class="tag{" warn" if not data.get("real") else ""}">'
             f'{"simulated" if not data.get("real") else "simulated + 1 real water run"}</span>'
             f'<span class="small">flexbench {esc(data["version"])}, {esc(data["generated"])}. '
             f'{esc(data.get("status_line", ""))}</span></p>']
    parts.append(_milestone(data["milestone"]))
    parts.append(_bench(data.get("bench")))
    parts.append(_sim_to_real(data["sim_to_real"]))
    parts.append(_failed(data.get("failed", [])))
    parts.append(_next(data.get("next", [])))
    parts.append(_protocols(data.get("protocols", [])))
    parts.append(_sources(data.get("source_assays", ["ip1", "camp_gs", "camp_gi", "barr"])))
    parts.append('</main></body></html>')
    # source stays ASCII; the page shows the micro sign
    return "\n".join(parts).replace(" uL", " &micro;L")
