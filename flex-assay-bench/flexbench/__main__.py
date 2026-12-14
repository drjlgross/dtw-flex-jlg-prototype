"""flexbench command line.

  python -m flexbench milestone      dye dilution sim + one injected missed transfer + scored HTML report
  python -m flexbench render-all     write every protocol into protocols/ and check each with opentrons_simulate
  python -m flexbench plan ip1       print one plan's layout, loads and checks
  python -m flexbench bench          all assays, held-out cases, every policy (and any model commands)
  python -m flexbench ingest         after the real dye run: run log + plate values -> sim-to-real report
  python -m flexbench robot status   Flex HTTP API: status, runs, watch, pull (read-only); upload, start, pause, stop
  python -m flexbench twin           export the digital twin's data (twin/data/*.json)
  python -m flexbench engine-check   each protocol through the Opentrons engine vs what the twin replays
  python -m flexbench mcp            agent tools over MCP on stdio (fake robot unless --allow-host)
  python -m flexbench go issue       the operator's go token for 1 run of 1 protocol file on 1 robot
  python -m flexbench drivebench     agent benchmark: agents drive the Flex (also offline-track, rounds, report)
  python -m flexbench lhpolicy       liquid-handling RL policy: train, eval, propose (SIMULATED)

Modules with their own commands:
  python -m flexbench.benchsheet     100 uL dye example -> bench/thursday_dye_run.html
  python -m flexbench.photo          top-down plate photo -> Well,value CSV for ingest
  python -m flexbench.plr_flex       run a plan through PyLabRobot (untested on hardware)
  python -m flexbench.claude_policy  a Claude model as a benchmark policy (JSON on stdin and stdout)
  python -m flexbench.openai_policy  an OpenAI model (Astra 6.2) as a benchmark policy, same prompt and schema
  python -m flexbench.bench_report   results page of a bench run -> OUT/bench/results.html
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import time

from . import __version__, bench, dyecheck, ingest, protocols, report
from .design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _rel(path) -> str:
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def _models(specs: list[str]) -> dict[str, str]:
    out = {}
    for s in specs or []:
        name, _, cmd = s.partition("=")
        if not cmd:
            sys.exit(f"--model wants name=command, got {s!r}")
        out[name.strip()] = cmd.strip()
    return out


def _plan_line(plan: dict) -> str:
    d = plan["dilution"]
    p = ingest.predicted(plan)
    head = (f"Plan: {p['n_levels']}-point, {d['fold']:g}-fold serial dilution of food dye in water, "
            f"{p['top_fraction']:g} to {p['bottom_fraction']:.2g} of the dye stock, in 8 replicate rows (one per "
            f"nozzle), water blank in column 12, {p['read_volume_uL']:g} uL in every well. ")
    if plan["config"].get("dye_layout") == "plate":
        how = ("Diluted straight in the 96-well plate: needs only a 12-well reservoir (water, dye, an empty "
               "waste trough) and one 96-well plate. ")
    else:
        how = "Diluted in a 2 mL deep-well plate, then stamped into a flat 96-well read plate. "
    return (head + how + f"{sum(plan['tip_columns'].values())} tip columns, "
            f"{plan['robot_seconds_nominal'] / 60:.1f} min of motion (timing model). The protocol file and this "
            f"simulation run the same steps.")


def _bench_block(assays, seeds, models, out_dir, fmt="96"):
    t0 = time.time()
    cases_ = bench.make_cases(assays, seeds, fmt=fmt)
    rows = bench.run(cases_, models=models)
    # its own folder: OUT/bench belongs to `bench` runs (rows.jsonl, scores.jsonl, summary.json)
    bench.save(out_dir / "milestone_bench", cases_, rows)
    summ = bench.summarize(rows)
    labels = {k: v["label"] for k, v in bench.BUILTIN.items()}
    labels.update({k: bench.PLANNED_MODELS.get(k, k) for k in models})
    not_run = {k: v for k, v in bench.PLANNED_MODELS.items() if k not in models}
    print(f"  bench: {summ['n_cases']} cases, {len(summ['policies'])} policies, {time.time() - t0:.1f} s")
    return {"summary": summ, "assays": list(assays), "seeds": list(seeds), "labels": labels, "not_run": not_run}


def _failed(milestone: dict, protos: list[dict], bench_b: dict | None) -> list[str]:
    out = ["The physical dye run for this example is pending."]
    for p in protos:
        if p.get("ot_ok") is False:
            out.append(f"opentrons_simulate failed on {pathlib.Path(p['file']).name}: {p['ot_sim']}")
        if p["blocking"]:
            out.append(f"{pathlib.Path(p['file']).name}: plan checks blocked it ({'; '.join(p['blocking'])})")
    if bench_b:
        for name, p in bench_b["summary"]["policies"].items():
            if p["invalid"]:
                out.append(f"{bench_b['labels'].get(name, name)}: {p['invalid']} unparseable or invalid answers")
    sw = milestone.get("sweep") or {}
    inv = sum(v["invisible"] for v in sw.get("by_step", {}).values())
    if inv:
        out.append(f"Dye check: {inv} of {sw['n']} injected misses changed no well enough to see (pale end of "
                   f"the series). Not a crash, a limit of a camera-only check.")
    return out


def _next_steps(plan: dict, proto_name: str) -> list[str]:
    in_plate = plan["config"].get("dye_layout") == "plate"
    labware = ("the NEST 12-well reservoir and the Corning 360 uL flat 96-well plate" if in_plate else
               "the NEST 12-well reservoir, the NEST 2 mL deep-well plate and the Corning 360 uL flat plate")
    return [
        f'For the model comparison, follow the <a href="{report.COMPARISON_GUIDE}">comparison guide '
        '(80 &micro;L per well)</a>.',
        f"For this repository's <b>100 &micro;L dye example</b>, use <code>protocols/{proto_name}</code> "
        "and film the plate from above and from the side. Before starting, confirm the 8-channel "
        f"1000 uL pipette and its mount, 200 uL filter tips, {labware} (if yours differ, the load names change), "
        "and both camera views. Bench sheet: <code>bench/thursday_dye_run.html</code>.",
        "After the 100 &micro;L example, download its run log and photograph its plate beside the hand-made standard. "
        f"<code>python -m flexbench ingest --layout {plan['config']['dye_layout']} --run-log RUN.json --plate plate.csv --standard standard.csv</code> "
        "fills section 3.",
        "For the simulated assay cases, compare Claude Opus 5.5 and Astra 6.2 with "
        "<code>python -m flexbench bench --model NAME=COMMAND</code> (needs API access; each model's version, "
        "latency and cost are recorded).",
        "Cell assays come after the water run passes. Their results are reported apart from the water results.",
    ]


def cmd_milestone(a) -> int:
    t0 = time.time()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = build(Config(assay="dye", dye_layout=a.layout))
    proto_name = "dye_96_p1000.py" if a.layout == "plate" else "dye_96_p1000_deepwell.py"
    print(f"1/4 dye protocol ({'in the 96-well plate' if a.layout == 'plate' else 'deep-well, then stamp'})")
    proto = protocols.write_protocol(plan, out / "protocols" / proto_name, ot_sim=not a.no_ot_sim)
    proto["file"] = _rel(proto["file"])
    print(f"  {proto['file']}: opentrons_simulate {proto['ot_sim']}")
    print(f"2/4 simulate with one missed transfer (seed {a.seed})")
    case = dyecheck.make_dye_case(plan, a.seed, step=a.step)
    found = dyecheck.find_fault(plan, case["reads"], case["camera"])
    sc = dyecheck.score_dye(case, found)
    print(f"  injected: {case['fault']['where']}")
    print(f"  changed wells: {case['affected'] or 'none visible'}")
    print(f"  flagged:       {found['suspect_wells'] or 'none'}")
    print(f"  score: precision {sc['precision']}, recall {sc['recall']}, F1 {sc['f1']}")
    sweep = dyecheck.sweep(plan, n=a.sweep, clean_n=a.sweep) if a.sweep else None
    milestone = {"seed": a.seed, "fault": case["fault"], "affected": case["affected"],
                 "flagged": found["suspect_wells"], "rationale": found["rationale"], "score": sc,
                 "plate_expected": {w: r["abs"] for w, r in case["clean_reads"].items()},
                 "plate_observed": {w: r["abs"] for w, r in case["reads"].items()},
                 "sweep": sweep, "plan_line": _plan_line(plan)}
    (out / "milestone.json").write_text(json.dumps({k: v for k, v in milestone.items()}, indent=1, default=str))
    b = None
    if not a.no_bench:
        print("3/4 model comparison (simulated cases)")
        b = _bench_block(a.bench_assays.split(","), [int(x) for x in a.bench_seeds.split(",")], _models(a.model), out)
        for name, p in b["summary"]["policies"].items():
            print(f"  {name:10s} overall {p['overall']:.2f}  call {p['fault_call']:.2f}  next {p['next_choice']:.2f}"
                  f"  recovery {p['recovery']:.2f}")
    print("4/4 report")
    data = {"version": __version__, "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "status_line": "No robot has run these protocols yet.",
            "milestone": milestone, "bench": b, "sim_to_real": {
                "status": "Predicted values for this repository's 100 uL dye example. The observed column fills in after "
                          "the run (python -m flexbench ingest).", "rows": ingest.rows(plan)},
            "protocols": [proto], "next": _next_steps(plan, proto_name)}
    data["failed"] = _failed(milestone, [proto], b)
    data["source_assays"] = sorted({*a.bench_assays.split(",")}, key=["ip1", "camp_gs", "camp_gi", "barr"].index) \
        if not a.no_bench else []
    path = out / "report.html"
    path.write_text(report.render(data))
    print(f"report: {path}  ({time.time() - t0:.1f} s)")
    return 0 if sc["f1"] > 0 or not case["affected"] else 1


def cmd_render_all(a) -> int:
    res = protocols.render_all(pathlib.Path(a.out), ot_sim=not a.no_ot_sim)
    for r in res:
        r["file"] = _rel(r["file"])
    bad = 0
    for r in res:
        flag = "ok " if r["ot_ok"] and not r["blocking"] else "BAD"
        bad += flag == "BAD"
        print(f"{flag} {pathlib.Path(r['file']).name:28s} {r['seconds'] / 60:5.1f} min  {r['ot_sim']}"
              + (f"  BLOCKED: {r['blocking']}" if r["blocking"] else "")
              + (f"  warn: {r['warnings']}" if r["warnings"] else ""))
    (pathlib.Path(a.out) / "manifest.json").write_text(json.dumps(res, indent=1))
    return 1 if bad else 0


def cmd_plan(a) -> int:
    plan = build(Config(assay=a.assay, fmt=a.fmt, pipette=a.pipette))
    if a.json:
        print(json.dumps(plan, indent=1, default=str))
        return 0
    d = plan["dilution"]
    print(f"{plan['assay']} {plan['fmt']}-well, {plan['pipette']}: {plan['kit']['kit']}")
    print(f"  manual: {plan['kit']['manual']}")
    print(f"  target: {plan['target'].get('receptor')}; cells: {plan['target'].get('cells')}; "
          f"reference: {plan['target'].get('reference')}")
    print(f"  dilution: {d['fold']:g}-fold, diluent {d['diluent_uL']:g} uL, carry {d['carry_uL']:g} uL, "
          f"prep {d['prep_volume_uL']:g} uL (stock {d['stock_uL']:g} + buffer {d['buffer_uL']:g})")
    print(f"  deck: {plan['deck']}")
    for w, r in plan["reservoir"].items():
        print(f"  reservoir {w}: {r['contents']} -- {r['load_uL']:g} uL")
    for w, v in plan["source_load_uL"].items():
        print(f"  source {w}: {v:g} uL")
    print(f"  tips: {plan['tip_columns']}; motion {plan['robot_seconds_nominal'] / 60:.1f} min")
    for c in plan["checks"]:
        print(f"  [{'ok' if c['ok'] else c.get('level', 'fail').upper()}] {c['name']}: {c['detail']}")
    return 0 if all(c["ok"] or c.get("level") == "warn" for c in plan["checks"]) else 1


def cmd_bench(a) -> int:
    models = _models(a.model)
    assays, seeds = a.assays.split(","), [int(x) for x in a.seeds.split(",")]
    if a.jobs < 1 or a.repeats < 1:
        sys.exit("--jobs and --repeats must be at least 1")
    if a.max_cost is not None and not (a.max_cost >= 0 and math.isfinite(a.max_cost)):
        sys.exit("--max-cost must be a dollar amount of 0 or more")
    if a.estimate:          # sizes and prices the run; starts no command and sends nothing
        if not models:
            sys.exit("--estimate needs at least one --model name=command")
        cases_ = bench.make_cases(assays, seeds)
        print(bench.format_estimate(bench.estimate(cases_, models, repeats=a.repeats)))
        return 0
    if a.retry_invalid and not a.resume:
        sys.exit("--retry-invalid works only with --resume: it asks again calls already in OUT/bench/rows.jsonl")
    try:
        bench.check_commands(models, keys=not a.resume)     # a resume checks keys once the rows are read back
    except ValueError as e:
        sys.exit(f"bench: {e}")
    t0 = time.time()
    out = pathlib.Path(a.out)
    rows_path = out / "bench" / "rows.jsonl"

    def say(line: str) -> None:
        print(line, flush=True)

    lock = bench.RunLock(rows_path, notice=say)
    try:
        lock.acquire()          # one run per folder, held through save(); --estimate never takes it
    except bench.RunLocked as e:
        sys.exit(f"bench: {e}")
    try:
        cases_ = bench.make_cases(assays, seeds)
        try:
            rows = bench.run(cases_, models=models, jobs=a.jobs, repeats=a.repeats, rows_path=rows_path,
                             resume=a.resume, max_cost_usd=a.max_cost, log=say, retry_invalid=a.retry_invalid)
        except KeyboardInterrupt:
            left = (f" (leave {rows_path.stem}.pending there: the next run puts back the old rows it points to)"
                    if bench.pending_text(rows_path) is not None else "")
            print(f"\nstopped: the finished rows are in {_rel(rows_path)}; run the same command with --resume "
                  f"to go on{left}")
            return 130
        except bench.ApiKeyError as e:      # a resume: a model with calls left has no key it can send
            sys.exit(f"bench: {e}")
        summ = bench.summarize(rows)
        run_info = {"models": list(models), "jobs": a.jobs, "repeats": a.repeats, "max_cost_usd": a.max_cost,
                    "resumed_model_rows": rows.resumed, "skipped": rows.skipped, "rows_file": "rows.jsonl",
                    "retry_invalid": a.retry_invalid, "retried_model_rows": rows.retried,
                    "replaced_rows_file": rows.replaced_file, "replaced_cost_usd": rows.replaced_cost_usd,
                    "stale_model_rows": rows.stale, "kept_by_cost_cap": rows.kept}
        bench.save(out / "bench", cases_, rows, summary={**summ, "run": run_info})
    finally:
        lock.release()          # also on Ctrl-C
    print(f"  bench: {summ['n_cases']} cases, {len(summ['policies'])} policies, {time.time() - t0:.1f} s; "
          f"rows in {_rel(rows_path)}")
    print(json.dumps(summ["policies"], indent=1))
    if rows.skipped:
        print(f"skipped {len(rows.skipped)} model calls: cost cap ${a.max_cost:g} reached. The same command "
              "with --resume and a higher --max-cost (or none) makes them:")
        for s in rows.skipped[:20]:
            print(f"  {s['policy']} {s['case_id']} repeat {s['repeat']}")
        if len(rows.skipped) > 20:
            print(f"  ... and {len(rows.skipped) - 20} more (all in {_rel(out / 'bench' / 'summary.json')})")
    if rows.kept:
        print(f"the cost cap kept {len(rows.kept)} model calls from being asked again; their old rows stand. The "
              "same command with a higher --max-cost (or none) asks them")
    return 0


def cmd_ingest(a) -> int:
    plan = build(Config(assay="dye", dye_layout=a.layout))
    log = ingest.parse_run_log(pathlib.Path(a.run_log)) if a.run_log else None
    dil = None
    if a.plate and a.standard:
        dil = ingest.dilution_vs_plan(plan, ingest.read_plate_csv(pathlib.Path(a.plate)),
                                      ingest.read_plate_csv(pathlib.Path(a.standard)))
    rows = ingest.rows(plan, run_log=log, dil=dil)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim_to_real.json").write_text(json.dumps({"run_log": log, "dilution": dil, "rows": rows}, indent=1))
    for r in rows:
        print(f"{r['what']:40s} predicted {r['predicted']:45s} observed {r.get('observed') or '-'}")
    if log and log["failed"]:
        print("failed commands:", *log["failed"], sep="\n  ")
    return 0


def cmd_twin(a) -> int:
    from . import geometry, layout_search, twin
    out = pathlib.Path(a.out)
    entries = twin.export_all(out)                  # the replays and flow.json
    geometry.export_geometry(out / "geometry.json")
    layout_search.export_layout(out / "layout.json")
    print(f"twin data: {len(entries)} protocols, material flow, geometry ledger and deck layout -> {_rel(out)}")
    return 0


def cmd_engine_check(a) -> int:
    from . import engine
    t0 = time.time()
    rows = engine.check_all(pathlib.Path(a.dir), lift_mm=a.lift, only=a.only)
    if not rows:
        print(f"no protocol matches {a.only!r}")
        return 1
    for r in rows:
        lift = f", heights +{r['lift_mm']:g} mm: {'match' if not r['lift_diffs'] else 'DIFFER'}" if r["lift_mm"] else ""
        print(f"{'ok ' if r['ok'] else 'BAD'} {r['protocol']:28s} {r['engine_commands']:4d} engine commands, "
              f"{r['engine_strokes']:4d} vs {r['twin_strokes']:4d} strokes, {len(r['diffs'])} differ{lift}; "
              f"step comments {'in order' if r['groups_match'] else 'OUT OF ORDER'}; "
              f"run log splits into {len(r['ingest_steps'])} step{'' if len(r['ingest_steps']) == 1 else 's'}"
              f"{'' if r['ingest_ok'] else ' (NOT the plan steps)'}")
        for d in (r["diffs"] + r["lift_diffs"])[:5]:
            print(f"      stroke {d['index']}: engine {d['engine']}  twin {d['twin']}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(rows, indent=1, default=list))
    bad = sum(not r["ok"] for r in rows)
    print(f"{len(rows) - bad} of {len(rows)} protocols: the twin replays the engine's commands ({time.time() - t0:.0f} s)")
    return 1 if bad else 0


# python -m flexbench NAME ... hands the rest of the line to that module's own command line
FORWARD = {
    "drivebench": ("drivebench", "agent benchmark, Track D: agents drive the Flex (SIMULATED until hardware)"),
    "offline-track": ("offline_track", "agent benchmark, Track O: revise the twin from a bank of runs"),
    "rounds": ("rounds", "agent benchmark, Track H: hardware round sheets and their scoring"),
    "report": ("agentbench_report", "agent benchmark results page and hall card (out/agentbench)"),
    "lhpolicy": ("lhpolicy", "liquid-handling RL policy: train, eval, propose (SIMULATED)"),
    "mcp": ("mcp_server", "agent tools over MCP on stdio (the fake robot unless --allow-host)"),
}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in FORWARD:
        import importlib
        return importlib.import_module(f"flexbench.{FORWARD[argv[0]][0]}").main(argv[1:])
    ap = argparse.ArgumentParser(prog="flexbench", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, (_mod, text) in FORWARD.items():
        sub.add_parser(name, help=f"{text}; python -m flexbench {name} --help", add_help=False)
    m = sub.add_parser("milestone", help="dye sim + one missed transfer + scored report")
    m.add_argument("--seed", type=int, default=2026)
    m.add_argument("--layout", choices=["plate", "deep_well"], default="plate",
                   help="plate: dilute in the 96-well plate (default); deep_well: deep-well plate, then stamp")
    m.add_argument("--step", choices=["diluent", "compound_prep", "serial_dilution", "stamp"], default="serial_dilution",
                   help="step the injected miss comes from (default: serial_dilution)")
    m.add_argument("--sweep", type=int, default=200, help="seeded runs for the detection rate (0 to skip)")
    m.add_argument("--out", default=str(ROOT / "out"))
    m.add_argument("--no-ot-sim", action="store_true", help="skip opentrons_simulate")
    m.add_argument("--no-bench", action="store_true", help="skip the model comparison")
    m.add_argument("--bench-assays", default="ip1")
    m.add_argument("--bench-seeds", default="101,102")
    m.add_argument("--model", action="append", help="name=command; the command reads a case on stdin")
    m.set_defaults(fn=cmd_milestone)
    r = sub.add_parser("render-all", help="write every protocol and run opentrons_simulate on each")
    r.add_argument("--out", default=str(ROOT / "protocols"))
    r.add_argument("--no-ot-sim", action="store_true")
    r.set_defaults(fn=cmd_render_all)
    p = sub.add_parser("plan", help="print one plan")
    p.add_argument("assay", choices=["dye", "ip1", "camp_gs", "camp_gi", "barr"])
    p.add_argument("--fmt", default="96", choices=["96", "384"])
    p.add_argument("--pipette", default="p1000", choices=["p1000", "p50"])
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_plan)
    b = sub.add_parser("bench", help="held-out cases, every policy")
    b.add_argument("--assays", default=",".join(bench.CASE_ASSAYS))
    b.add_argument("--seeds", default=",".join(str(s) for s in bench.HELD_OUT_SEEDS))
    b.add_argument("--model", action="append",
                   help="name=command; the command reads a case on stdin. A command that runs python -m "
                        "flexbench.claude_policy or flexbench.openai_policy itself, without --dry-run, needs "
                        "ANTHROPIC_API_KEY or OPENAI_API_KEY set, with no line break, space, tab, other control "
                        "character or non-ASCII character inside: the run stops before any call otherwise (with "
                        "--resume, only for a model with calls left)")
    b.add_argument("--jobs", type=int, default=1, metavar="N", help="model calls at once (default 1)")
    b.add_argument("--repeats", type=int, default=1, metavar="K",
                   help="ask each model every case K times (default 1); model answers vary")
    b.add_argument("--resume", action="store_true",
                   help="go on from OUT/bench/rows.jsonl: calls already there are not made again, unless the "
                        "packet a row answered has changed (that call is asked again)")
    b.add_argument("--retry-invalid", action="store_true",
                   help=f"with --resume: also ask again the model calls that got no answer ({bench.NO_ANSWER_CAUSES}); "
                        "their old rows move to rows.replaced-DATE-TIME.jsonl, and a call the cost cap keeps from "
                        "being asked keeps its old row. A model's own invalid answer stands")
    b.add_argument("--max-cost", type=float, metavar="USD",
                   help="start no new model call once the finished ones cost this much (running calls finish)")
    b.add_argument("--estimate", action="store_true",
                   help="print requests, tokens and dollars for each --model, then exit; sends nothing")
    b.add_argument("--out", default=str(ROOT / "out"),
                   help="run folder (default: out); a run holds OUT/bench/run.lock until it ends, so a second "
                        "run on the same folder stops before any call: give every run its own")
    b.set_defaults(fn=cmd_bench)
    i = sub.add_parser("ingest", help="real dye run -> sim-to-real comparison")
    i.add_argument("--run-log", help="run log JSON downloaded from the Opentrons App")
    i.add_argument("--plate", help="CSV Well,value for the read plate")
    i.add_argument("--standard", help="CSV Well,value for the hand-made standard (A1..H1)")
    i.add_argument("--layout", choices=["plate", "deep_well"], default="plate")
    i.add_argument("--out", default=str(ROOT / "out"))
    i.set_defaults(fn=cmd_ingest)
    t = sub.add_parser("twin", help="export the digital twin's data (twin/data/*.json)")
    t.add_argument("--out", default=str(ROOT / "twin" / "data"))
    t.set_defaults(fn=cmd_twin)
    e = sub.add_parser("engine-check", help="each protocol through the Opentrons engine vs what the twin replays")
    e.add_argument("--dir", default=str(ROOT / "protocols"), help="folder of rendered protocols (default: protocols/)")
    e.add_argument("--lift", type=float, default=1.5, help="also check with Raise heights set to this (mm; 0 to skip)")
    e.add_argument("--only", help="only protocol files whose name contains this, e.g. dye")
    e.add_argument("--json", help="also write the rows to this JSON file")
    e.set_defaults(fn=cmd_engine_check)
    from . import go, robot    # Flex HTTP API commands and the operator's go tokens
    robot.add_parser(sub)
    go.add_parser(sub)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
