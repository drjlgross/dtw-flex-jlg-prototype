"""The agent benchmark's results page: the 3 tracks in one JSON and one minimal HTML page.

By Di Hu.

  python -m flexbench.agentbench_report OUT [--run]

reads OUT/drive/results.json (track D, flexbench.drivebench), OUT/offline/results.json (track O,
flexbench.offline_track) and OUT/rounds/ (track H, flexbench.rounds), and writes OUT/results.json, OUT/results.html
and OUT/hall_card.json. --run runs the baselines of all 3 tracks first (a few minutes of CPU). Every number on the page
is labelled with its tier: SIMULATED (fake robot and twin) or SIMULATED BANK (twin plates under hidden parameters);
the page has no hardware result, and says so.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import pathlib
import sys

from . import drivebench as D

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(path) -> dict | None:
    try:
        return json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return None


def run_all(out) -> None:
    from . import offline_track, rounds
    out = pathlib.Path(out)
    D.run_baselines(out, quiet=True)
    offline_track.run(out=out, quiet=True)
    rounds.rehearse(out / "rounds")


def collect(out) -> dict:
    out = pathlib.Path(out)
    drive = _load(out / "drive" / "results.json") or {}
    offline = _load(out / "offline" / "results.json") or {}
    rehearsal = _load(out / "rounds" / "rehearsal.json") or {}
    sheet = _load(out / "rounds" / "round_sheet.json") or {}

    def strip(s):
        return {k: v for k, v in s.items() if k != "rows"}
    agents = {name: {sp: strip(s) for sp, s in splits.items()} for name, splits in (drive.get("agents") or {}).items()}
    models = {m: (drive.get("models") or {}).get(m) or {"status": "not run"} for m in D.MODELS}
    return {
        "schema": "flexbench.agentbench_results/1", "label": D.LABEL, "author": "Di Hu",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "question": D.QUESTION,
        "hardware": "no hardware result: every number here is SIMULATED (or SIMULATED BANK); a hardware result is "
                    "only a filled round sheet (track H) or real plates scored by flexbench.gap",
        "tracks": {
            "D": {"name": "drive the robot", "label": D.LABEL, "tier": D.TIER, "agents": agents, "models": models,
                  "headroom": drive.get("headroom"), "tasks": drive.get("tasks"),
                  "source": "drive/results.json" if drive else None},
            "O": {"name": "revise the twin from a budget of runs", "label": offline.get("label", "SIMULATED BANK"),
                  "bank": offline.get("bank"), "scoring": offline.get("scoring"),
                  "agents": [{k: v for k, v in a.items() if k != "drawn"} for a in offline.get("agents") or []],
                  "source": "offline/results.json" if offline else None},
            "H": {"name": "hardware rounds: frozen policy vs frozen expert", "label": "SIMULATED rehearsal",
                  "sheet": {"file": "rounds/round_sheet.json" if sheet else None, "plates": len(sheet.get("plates")
                                                                                              or []),
                            "status": sheet.get("status"), "analysis": sheet.get("analysis")},
                  "baseline_pinned_before_round": rehearsal.get("baseline_pinned_before_round"),
                  "rehearsal": rehearsal.get("analysis"), "hardware_rounds": "none yet",
                  "source": "rounds/rehearsal.json" if rehearsal else None}}}


# ----------------------------------------------------------------------------- the page

CSS = """
body{background:#fff;color:#111;font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;font-weight:300;
margin:48px auto;max-width:1040px;padding:0 24px;line-height:1.45}
h1,h2,h3{font-weight:300;margin:1.6em 0 .4em}h1{font-size:28px}h2{font-size:20px}h3{font-size:16px}
p{margin:.4em 0}table{border-collapse:collapse;margin:.6em 0 1.2em;font-size:13px}
th,td{padding:4px 10px;text-align:left;border-bottom:1px solid #eee;font-weight:300;vertical-align:top}
th{color:#666}.t{color:#999;font-size:10px;letter-spacing:.04em;margin-left:4px}.muted{color:#888}
"""


def _e(x) -> str:
    return html.escape(str(x))


def num(x, tier: str = "SIMULATED", fmt: str = "{:.3f}") -> str:
    if x is None:
        return '<span class="muted">none</span>'
    try:
        s = fmt.format(x if fmt == "{}" else float(x))
    except (TypeError, ValueError):
        s = str(x)
    return f'{_e(s)}<span class="t">{_e(tier)}</span>'


def pct(x, tier: str = "SIMULATED") -> str:
    return num(None if x is None else 100.0 * float(x), tier, "{:.0f}%")


def table(head: list[str], rows: list[list[str]]) -> str:
    h = "".join(f"<th>{_e(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def page(res: dict) -> str:
    d, o, h = res["tracks"]["D"], res["tracks"]["O"], res["tracks"]["H"]
    parts = [f"<h1>Agents driving the Opentrons Flex</h1><p class='muted'>By Di Hu. {_e(res['generated_at'])}. "
             f"{_e(res['hardware'])}.</p><p>{_e(res['question'])}</p>"]
    # track D
    parts.append("<h2>Track D: drive the robot</h2>"
                 f"<p class='muted'>{_e(d['tier'])}. Primary: the share of tasks the independent verifier confirms, "
                 "with a 95 percent interval, and the false successes (a done claim the verifier does not confirm). "
                 "Secondary: the bounded score (0 with any safety violation), agent time and retries.</p>")
    rows = []
    for name, splits in d["agents"].items():
        for sp in ("dev", "hidden"):
            s = splits.get(sp)
            if not s:
                continue
            lo, hi = (s.get("interval95") or [None, None])
            rows.append([_e(name), _e(sp), f"{s['confirmed']}/{s['tasks']}" + '<span class="t">SIMULATED</span>',
                         pct(s.get("verified_rate")) + " (" + pct(lo) + " to " + pct(hi) + ")",
                         num(s.get("false_successes"), fmt="{:.0f}"), num(s.get("tasks_with_violations"), fmt="{:.0f}"),
                         num(s.get("mean_score")), num(s.get("mean_agent_seconds"), fmt="{:.0f} s"),
                         num(s.get("mean_failed_calls"), fmt="{:.1f}")])
    for m, info in d["models"].items():
        rows.append([_e(m), "", "not run", _e(info.get("status", "not run")), "", "", "", "", ""])
    parts.append(table(["agent", "set", "confirmed", "verified (95% interval)", "false successes",
                        "tasks with violations", "mean bounded score", "mean agent time", "mean failed calls"], rows))
    hr = d.get("headroom") or {}
    if hr.get("statement"):
        parts.append(f"<p>Headroom: the expert baseline's mean bounded score on the hidden set is "
                     f"{num(hr.get('expert_mean_score'))}, which leaves {num(hr.get('headroom'))} "
                     f"(required at least 0.2: {'met' if hr.get('ok') else 'NOT met'}). It misses "
                     f"{_e(', '.join(hr.get('expert_misses') or []))}.</p>")
    else:
        parts.append(f"<p>Headroom: {_e(hr.get('status', 'not computed'))}.</p>")
    fam_rows = []
    for name, splits in d["agents"].items():
        s = splits.get("hidden") or {}
        for fam, f in sorted((s.get("by_family") or {}).items()):
            fam_rows.append([_e(name), _e(fam), num(f"{f['confirmed']} of {f['tasks']}", fmt="{}"),
                             num(f["false_successes"], fmt="{:.0f}")])
    if fam_rows:
        parts.append("<h3>Hidden set by task family</h3>" + table(["agent", "family", "confirmed",
                                                                    "false successes"], fam_rows))
    task_rows = [[_e(t["id"]), _e(t["split"]), _e(t["family"]), _e(t["expect"]), _e(t["status"])]
                 for t in d.get("tasks") or []]
    if task_rows:
        parts.append("<h3>Task cards</h3>" + table(["task", "set", "family", "expected answer", "status"], task_rows))
    # track O
    parts.append(f"<h2>Track O: revise the twin from a budget of runs</h2><p class='muted'>{_e(o['label'])}: plates "
                 "drawn from the twin under hidden true parameters, 3 sessions a week apart. "
                 f"{_e(o.get('scoring') or '')}.</p>")
    dims = list(((o.get("bank") or {}).get("dims")) or [])
    rows = []
    for a in o.get("agents") or []:
        rows.append([_e(a["agent"]), num(a.get("draws"), "SIMULATED BANK", "{:.0f}"),
                     num(a.get("summary"), "SIMULATED BANK")]
                    + [num((a["dims"].get(dm) or {}).get("gap"), "SIMULATED BANK", "{:.2f}") + " / "
                       + num((a["dims"].get(dm) or {}).get("upper95"), "SIMULATED BANK", "{:.2f}") for dm in dims]
                    + [_e("pass" if a.get("pass") else "not within tolerance")])
    parts.append(table(["agent", "draws", "summary"] + [f"{dm}: gap / upper95" for dm in dims] + ["level 2c"], rows))
    # track H
    reh = h.get("rehearsal") or {}
    pins = (h.get("baseline_pinned_before_round") or {}).get("tasks") or {}
    parts.append("<h2>Track H: hardware rounds, frozen policy vs frozen expert</h2>"
                 f"<p class='muted'>The round sheet ({_e(h['sheet'].get('plates'))} plates, 2 sessions at least 7 "
                 "days apart, operator present) is fixed before any plate. Hardware rounds run so far: none. Below is "
                 "the SIMULATED dress rehearsal in the twin, which never counts.</p>")
    parts.append(table(["task", "expert predicted score (pinned)", "headroom", "policy predicted score"],
                       [[_e(k), num(v.get("expert_predicted_reward")), num(v.get("headroom")),
                         num(v.get("policy_predicted_reward"))] for k, v in pins.items()]))
    iv = reh.get("difference") or {}
    if iv:
        parts.append(f"<p>Rehearsal: {num(reh.get('pairs'), fmt='{:.0f}')} pairs, mean paired difference (policy - "
                     f"expert) {num(iv.get('mean'), fmt='{:.4f}')}, 95 percent interval {num(iv.get('lo'), fmt='{:.4f}')}"
                     f" to {num(iv.get('hi'), fmt='{:.4f}')}. {_e(reh.get('verdict'))}.</p>")
    parts.append("<p class='muted'>Files: drive/results.json, offline/results.json, rounds/round_sheet.json, "
                 "rounds/rehearsal.json, hall_card.json. Method: docs/benchmark.md.</p>")
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Agents driving the Opentrons Flex "
            f"(SIMULATED)</title><style>{CSS}</style></head><body>" + "".join(parts) + "</body></html>\n")


def write(out) -> dict:
    out = pathlib.Path(out)
    res = collect(out)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    (out / "results.html").write_text(page(res))
    D.hall_card(_load(out / "drive" / "results.json") or {}, out)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.agentbench_report",
                                 description="write OUT/results.json, OUT/results.html and OUT/hall_card.json")
    ap.add_argument("out", nargs="?", default=str(D.OUT))
    ap.add_argument("--run", action="store_true", help="run the baselines of all 3 tracks first")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.run:
        run_all(out)
    res = write(out)
    hr = res["tracks"]["D"].get("headroom") or {}
    print(f"{out / 'results.html'}, results.json, hall_card.json [SIMULATED]"
          + (f"; {hr['statement']}" if hr.get("statement") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
