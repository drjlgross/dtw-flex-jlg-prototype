"""The follow-up report: software replay, actual execution and QC, as 3 sections with their own verdicts.

What it is: a reader of one campaign folder's records that writes step-01/report.json and
step-01/report.txt, both rewritten atomically on every run.
1. SOFTWARE REPLAY, records only: the decision, the resolved follow-up, the plan checks, the engine record and
   the tip wells, each bound by sha256 to the files it names (resolved.json also by its tag, which tag_of gives
   again). PASS, FAIL, or NOT DONE while a record is missing.
2. ACTUAL EXECUTION, from the journal and the pulled run log only: the robot, the uploads, every dispatch and how
   it closed, the run and its log. OPEN, NOT RUN, FAKE ROBOT (no verdict), NOT PULLED, FAIL, PASS (practice) or
   PASS (real).
3. QC, from the follow-up reader intake (step-01/intake.json, measured, over step-01/FIXTURE_intake.json):
   coverage, plate and run ids, the plate metrics against QC_LIMITS, the condition bridged onto the main plate's
   scale and the main curve refitted with it. FIXTURE (no verdict), NO DATA, FAIL or PASS. PASS needs measured
   data from a started, succeeded real run on a robot that is not the fake, every record QC reads bound to the
   others (records bound), and every limit held.
With fixture evidence every report.txt line starts "[FIXTURE] ".
What it is not: no robot traffic, no plan, no decision; no record but its own 2 files changes. QC_LIMITS are
software defaults (open question 1).

  python -m flexbench.followup_report --dir D        exit 0: written, whatever the verdicts; 2: refused
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import pathlib
import re
import statistics

from . import analyze, ingest
from . import followup_plan as fp
from .followup_io import (FIXTURE_NOTE, JOURNAL, SCHEMAS, Refusal, evidence_of, fixture_markers, journal_read,
                          journal_state, labeled, load_campaign, now, read_json, reads_of, refused, sha256_file,
                          step_dir, step_lock, unbuildable, write_replace)
from .robot import TERMINAL, offset_slot

QC_LIMITS = {"ratio_cv_max": 0.10, "std_pair_cv_max": 0.10, "z_prime_min": 0.5, "donor_only_max_frac": 0.10,
             "std_neg_max_frac": 0.10, "std_ic50_fold_max": 2.0, "window_ratio_min": 0.5, "window_ratio_max": 2.0}
CV_GROUPS = ("vehicle", "reference_bridge", "condition")
RANGE_Q = (0.05, 0.95)      # a bridge group's mean lies between IC5 and IC95 of its plate's standard curve
CLIP_NM = 1e5               # analyze.responses clips the inverted standard curve here (and at 0)
PLATEAU = 0.9               # (F - V_fu) / (R_fu - V_fu) at or above this: a plateau condition
ZERO_SHARE = 0.10           # a vehicle group fails on 0-clipped wells only above this share of its wells
POTENCY_FOLD, POTENCY_SHARE = 1.4, 0.05     # the caveat: a 1.4-fold potency change moves the value over 5 percent
_POTENCY = "assumes the follow-up cells have the main plate's potency; not checked on this plate"
_TUBE_F = "the value assumes tube F's concentration, which no well on the plate checks"
_SECTIONS = (("software_replay", "SOFTWARE REPLAY"), ("execution", "ACTUAL EXECUTION"), ("qc", "QC"))
_NS = "No report was written. Nothing was sent to the robot."


# ------------------------------------------------------------------ inputs
def _rec(root: pathlib.Path, rel: str, parse: bool = True) -> dict | None:
    """{"file", "path", "sha256", "data"} of a campaign file, or None when it is not there."""
    path = root / rel
    if not rel or not path.is_file():
        return None
    out = {"file": rel, "path": path, "sha256": sha256_file(path)}
    if parse:
        out["data"] = read_json(path)
    return out


def _log(root: pathlib.Path, rel: str) -> dict | None:
    """A pulled run log's record; a log that is no clean JSON object keeps data None and the error, for section 2."""
    try:
        return _rec(root, rel)
    except Refusal as e:
        rec = _rec(root, rel, parse=False)
        return rec and {**rec, "data": None, "error": e.msg}


def _name(x) -> str:
    return pathlib.PurePath(str(x)).name        # records name files beside them, never a path elsewhere


def _intake(root: pathlib.Path) -> dict | None:
    measured, fixture = _rec(root, "step-01/intake.json"), _rec(root, "step-01/FIXTURE_intake.json")
    if measured:
        marks = fixture_markers(measured["data"])
        if marks:
            raise Refusal("intake_label_conflict", f"{measured['path']} is named as measured data but carries FIXTURE "
                                                   f"markers ({', '.join(marks[:3])}); measured reads go there, "
                                                   f"fixture reads stay in FIXTURE_intake.json. {_NS}")
        return measured
    if fixture and not fixture_markers(fixture["data"]):
        raise Refusal("intake_label_conflict", f"{fixture['path']} is named FIXTURE but carries no FIXTURE marker; "
                                               f"measured reads go to step-01/intake.json. {_NS}")
    return fixture


def load_inputs(root) -> dict:
    """Every record by path and sha256 (None when absent), the journal rows and the follow-up intake: step-01/
    intake.json (measured: no fixture marker) over step-01/FIXTURE_intake.json (markers required)."""
    root = pathlib.Path(root)
    camp = load_campaign(root)
    main = camp.get("main") or {}
    inp = {"root": root, "campaign": camp, "main_plan": _rec(root, str((main.get("plan") or {}).get("file") or "")),
           "main_intake": _rec(root, str((main.get("intake") or {}).get("file") or ""))}
    for key, name in (("packet", "packet.json"), ("decision", "decision.json"), ("resolved", "resolved.json"),
                      ("plan", "plan.json"), ("engine", "engine_check.json")):
        inp[key] = _rec(root, f"step-01/{name}", parse=key != "packet")
    proto = (_data(inp, "resolved") or {}).get("protocol_file")
    inp["protocol"] = _rec(root, f"step-01/{_name(proto)}", parse=False) if proto else None
    ana = (_data(inp, "engine") or {}).get("analysis_file")
    inp["analysis"] = _rec(root, f"step-01/{_name(ana)}", parse=False) if ana else None
    (rows, bad), jr = journal_read(step_dir(root, 1)), _rec(root, f"step-01/{JOURNAL}", parse=False)
    inp["journal"] = {"file": f"step-01/{JOURNAL}", "sha256": jr and jr["sha256"], "rows": rows, "unreadable": bad}
    inp["run_logs"] = {r.get("run_id"): _log(root, f"step-01/runs/{_name(r['file'])}") for r in rows
                       if r.get("event") == "pulled" and r.get("file")}     # the newest pull of a run wins
    inp["intake"] = _intake(root)
    return inp


def _data(inp: dict, key: str) -> dict | None:
    return inp[key]["data"] if inp.get(key) else None


def _sha(inp: dict, key: str) -> str | None:
    return inp[key]["sha256"] if inp.get(key) else None


def _evidence(inp: dict) -> str:
    objs = [(inp["campaign"].get("main") or {}).get("intake") or {}]
    objs += [inp[k]["data"] for k in ("main_intake", "decision", "resolved") if inp[k]]
    if inp["intake"]:
        objs += [inp["intake"]["data"], {"file": inp["intake"]["file"]}]
    return evidence_of(*objs)


# ------------------------------------------------------------------ small helpers
def _check(name: str, ok, detail: str) -> dict:
    return {"name": name, "ok": ok, "detail": detail}


def _g(x, fmt: str = ".6g") -> str:
    return "-" if x is None else format(x, fmt) if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _s(sha) -> str:
    return sha[:12] if isinstance(sha, str) else "-"


def _v(x) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def _at(x, *keys):
    """x[k1][k2]..., or None where a level is missing or no dict."""
    for k in keys:
        x = x.get(k) if isinstance(x, dict) else None
    return x


def _condition(c: dict) -> str:
    if c.get("kind") == "repeat":
        return f"repeat {c.get('well')} at {_g(c.get('final_uM'))} uM {c.get('compound')}"
    asked = c.get("final_uM_asked")
    return (f"new concentration {_g(c.get('final_uM'))} uM {c.get('compound')}"
            + (f" (asked {_g(asked)})" if asked not in (None, c.get("final_uM")) else ""))


def _picks(plan: dict | None) -> list | None:
    try:
        return fp.expected_picks(plan) if plan else None
    except (KeyError, TypeError, IndexError):
        return None


# ------------------------------------------------------------------ 1. software replay
def software_section(inp: dict) -> dict:
    """Records only; never says a robot ran. FAIL beats NOT DONE, which beats PASS."""
    D, R, P, E = (_data(inp, k) for k in ("decision", "resolved", "plan", "engine"))
    checks: list[dict] = []

    def todo(name: str, rel: str, cmd: str) -> None:
        checks.append(_check(name, None, f"{rel} is missing (python -m flexbench.followup {cmd})"))

    if D is None:
        todo("decision", "step-01/decision.json", "decide")
    else:
        ch, pol, ins, why = (D.get(k) or {} for k in ("chosen", "policy", "inputs", "refusal"))
        built = bool(D.get("buildable") and ch)
        checks.append(_check("decision", built, f"{_condition(ch)} ({pol.get('name')} policy, {pol.get('version')}): "
                                                f"{ch.get('why')}" if built else
                             f"NOT buildable [{why.get('code')}]: {why.get('msg')}"))
        want = [(ins.get("plan") or {}).get("sha256"), (ins.get("intake") or {}).get("sha256"),
                (D.get("packet") or {}).get("sha256")]
        have, prompt = [_sha(inp, k) for k in ("main_plan", "main_intake", "packet")], D.get("prompt_sha256")
        off = [f"{n} {_s(h) if h else 'missing'} (recorded {_s(w)})" for n, h, w in zip(
            ("main plan", "main intake", "packet.json"), have, want) if h is None or h != w]
        checks.append(_check("decision inputs", not off, (
            f"main plan {_s(have[0])}, main intake {_s(have[1])}, packet.json {_s(have[2])} (packet_sha "
            f"{(D.get('packet') or {}).get('packet_sha')}) are the bytes the decision recorded" if not off else
            f"NOT the bytes the decision recorded: {', '.join(off)}")
            + f"; prompt {_s(prompt) if prompt else 'none (builtin policy)'}"))
    if R is None and D is not None and not D.get("buildable"):     # prepare refuses it; say why and the way on
        checks.append(_check("resolved", None, "none: " + (unbuildable(inp["root"], inp["campaign"]) or
                                                           "this campaign's decision builds no follow-up")))
    elif R is None:
        todo("resolved", "step-01/resolved.json", "prepare")
    else:
        tag, own, ptag = R.get("tag"), fp.tag_of(R), _at(P, "followup", "tag")
        off = [msg for msg, bad in (
            ("it names another decision.json", _at(R, "decision", "sha256") != _sha(inp, "decision")),
            ("it names another main plan", _at(R, "main_plan", "sha256") != _sha(inp, "main_plan")),
            (f"its fields give tag {own}, so it was edited after prepare", tag != own),
            ("its protocol file or name lacks the tag", not fp.names_ok(R)),
            (f"plan.json carries tag {ptag}", P is not None and ptag != tag)) if bad]
        br, tubes, t = R.get("bridge") or {}, R.get("tubes") or {}, R.get("tips") or {}
        checks.append(_check("resolved", not off, f"tag {tag}: {_condition(R.get('condition') or {})} beside the "
                                                  f"{_g(br.get('final_uM'))} uM bridge (main anchors "
                                                  f"{', '.join(br.get('main_anchor_wells') or []) or 'none left'})"
                                                  + (f"; NOT bound: {'; '.join(off)}" if off else "")))
        steps = [s for x in tubes.values() for s in x.get("steps") or []]
        recipe = "; ".join(f"tube {k} {_g(x.get('target_mM'))} mM: " + " then ".join(
            f"{_g(s.get('take_uL'))} + {_g(s.get('dmso_uL'))} uL DMSO" for s in x.get("steps") or [])
            for k, x in tubes.items())
        checks.append(_check("hand steps", bool(steps) and all(abs(s.get("error", 1.0)) <= fp.MAX_ERR for s in steps),
                             f"{recipe}; master {_g(R.get('master_need_uL'))} uL"))
        av, src, prep = R.get("available") or [], R.get("source") or {}, R.get("prep") or {}
        short = [str(a.get("where")) for a in av if not a.get("ok")]
        checks.append(_check("volumes", bool(av) and not short,
                             f"source {src.get('slot')} column {src.get('column')} at {_g(src.get('load_uL'))} uL per "
                             f"well, prep {prep.get('slot')} column {prep.get('column')}; {len(av) - len(short)} of "
                             f"{len(av)} hand-loaded sources keep their dead volume"
                             + (f"; short: {', '.join(short)}" if short else "")))
        racks = ", ".join(f"{r.get('tips')} in {r.get('slot')} from column {r.get('start_column')} "
                          f"({r.get('columns_needed')} column{'' if r.get('columns_needed') == 1 else 's'})"
                          for r in t.get("racks") or [])
        checks.append(_check("tips", bool(t.get("racks")), f"{t.get('mode')} ("
                             f"{'seen' if t.get('observed') else 'from the plan, not seen'}): {racks}; clear "
                             f"{', '.join(t.get('remove_slots') or []) or 'no slot'}"))
    if P is None:
        todo("plan", "step-01/plan.json", "prepare")
    else:
        f, cs, t = P.get("followup") or {}, P.get("checks") or [], (R or {}).get("tips") or {}
        n_ok = sum(bool(c.get("ok")) for c in cs)
        bound = (R is not None and f.get("tag") == R.get("tag") and f.get("decision_sha256") == _sha(inp, "decision")
                 and f.get("main_plan_sha256") == _sha(inp, "main_plan") and P.get("tip_start") == t.get("tip_start")
                 and [r.get("slot") for r in P.get("tip_racks") or []] == [r.get("slot") for r in t.get("racks") or []])
        checks.append(_check("plan", bound and bool(cs) and n_ok == len(cs),
                             f"{n_ok} of {len(cs)} plan checks ok; {len(P.get('ops') or [])} ops; "
                             f"{len(P.get('assay_map') or {})} reader wells"
                             + ("" if bound else "; NOT bound to resolved.json, the decision and the main plan")))
    pr, e, tips = inp["protocol"], (E or {}).get("engine") or {}, (E or {}).get("tips") or {}
    if pr is None:
        todo("protocol", f"step-01/{_name((R or {}).get('protocol_file') or 'followup_*.py')}", "prepare")
    elif E is None:
        checks.append(_check("protocol", None, f"{_name(pr['file'])} ({_s(pr['sha256'])}) has no engine record yet"))
    else:
        same = ((E.get("protocol_file"), E.get("protocol_sha256")) == (_name(pr["file"]), pr["sha256"])
                and E.get("plan_sha256") == _sha(inp, "plan") and (R is None or E.get("tag") == R.get("tag"))
                and (not E.get("analysis_file") or E.get("analysis_sha256") == _sha(inp, "analysis")))
        checks.append(_check("protocol", same, f"{E.get('protocol_file')} ({_s(E.get('protocol_sha256'))}, the "
                                               f"operator OK code) and plan {_s(E.get('plan_sha256'))} " + (
                                                   "are the files on disk" if same else
                                                   "are NOT the files on disk: run check again")))
    first = next((r for r in inp["journal"]["rows"] if r.get("event") == "upload_sent"), None)
    if first is not None:           # a step is frozen at its first upload: these bytes went to the robot
        now = {"protocol_sha256": (pr or {}).get("sha256"), "plan_sha256": _sha(inp, "plan")}
        off = [f"{n} {_s(now[k])} (first upload {_s(first.get(k))})" for n, k in (
            ("protocol", "protocol_sha256"), ("plan.json", "plan_sha256")) if first.get(k) and first[k] != now[k]]
        checks.append(_check("frozen", not off, "the protocol and plan.json are the bytes of this step's first upload"
                             if not off else f"NOT the bytes of this step's first upload: {', '.join(off)}; the step "
                                             "is frozen there, so put those files back (followup check refuses a "
                                             "frozen step whose files changed)"))
    if E is None:
        todo("engine", "step-01/engine_check.json", "check")
        todo("tip wells", "step-01/engine_check.json", "check")
    else:
        detail = (f"opentrons {E.get('opentrons')} could not analyze the protocol: {str(e['error'])[-200:]}"
                  if "error" in e else
                  f"opentrons {E.get('opentrons')}: {_g(e.get('engine_commands'))} commands, "
                  f"{_g(e.get('engine_strokes'))} strokes vs {_g(e.get('twin_strokes'))} in the twin, "
                  f"{_g(e.get('n_groups'))} groups, lift "
                  f"{_g(e.get('lift_mm'))} mm pass {'yes' if not e.get('lift_diffs') else 'NO'}, ingest "
                  f"{'ok' if e.get('ingest_ok') else 'NOT ok'}")
        checks.append(_check("engine", E.get("ok") is True and e.get("ok") is True, detail))
        got, want = tips.get("engine") or [], _picks(P)
        checks.append(_check("tip wells", tips.get("ok") is True and got == want,
                             f"{len(got)} engine pickUpTip wells vs {len(want or [])} expected from plan.json: "
                             + " ".join(f"{s}:{w}" for s, w in got[:12])))
    verdict = ("FAIL" if any(c["ok"] is False for c in checks) else
               "NOT DONE" if any(c["ok"] is None for c in checks) else "PASS")
    return {"verdict": verdict, "findings": [], "checks": checks}


# ------------------------------------------------------------------ 2. actual execution
def _robot(rb: dict | None) -> tuple[dict | None, str]:
    if not rb:
        return None, "robot      none yet: nothing was uploaded"
    ident = {"name": rb.get("name"), "serial": rb.get("robot_serial"), "model": rb.get("robot_model"),
             "base": rb.get("base"), "fake": bool(rb.get("fake"))}
    return ident, (f"robot      \"{ident['name']}\" (serial {ident['serial']}, {ident['model']}) at {ident['base']}"
                   + (": the FAKE robot of the offline demo and tests, so no verdict" if ident["fake"] else ""))


def _sent(inp: dict, run: dict | None) -> dict:
    """The start_sent row of run's dispatch."""
    if not run:
        return {}
    return next((r for r in inp["journal"]["rows"] if r.get("event") == "start_sent"
                 and r.get("dispatch_id") == run.get("dispatch_id")), {})


def _offset_keys(offsets) -> set:
    return {(o.get("definitionUri"), o["slot"] if "slot" in o else offset_slot(o)) for o in offsets or []
            if isinstance(o, dict)}


def execution_section(inp: dict) -> dict:
    """From the journal and the pulled run log only, plus the engine record's pipetting count."""
    j, eng, res = inp["journal"], _data(inp, "engine") or {}, _data(inp, "resolved") or {}
    rows, st = j["rows"], journal_state(j["rows"])

    def events(name: str) -> list[dict]:
        return [r for r in rows if r.get("event") == name]

    sent = {r.get("dispatch_id"): r for r in events("start_sent")}
    back, closed = ({r.get("dispatch_id"): r for r in events(n)} for n in ("start_returned", "reconciled"))
    started = st["started"]
    run = st["spent_by"] or (started[-1] if started else None)      # the run that spent the decision reads first
    s = _sent(inp, run)
    robot, line = _robot(s.get("robot") or next((r.get("robot") for r in events("upload_sent")), None))
    ups = events("upload_returned")
    good = [u for u in ups if u.get("rc") == 0 and u.get("verified") is True]
    findings = [line, f"uploads    {len(ups)} returned, {len(good)} verified" + (
        f": protocol {good[-1].get('protocol_id')} holds bytes {_s(good[-1].get('protocol_sha256'))}" if good else "")]
    for did, x in sent.items():
        r, c = back.get(did), closed.get(did)
        made = f", created run {r['created_run_id']}" if r and r.get("created_run_id") else ""
        out = (f"robot start rc {r.get('rc')}{made}" if r else
               "robot start's outcome never recorded (interrupted: no start_returned)")
        how = ("still OPEN: reconcile first" if c is None else f"closed with no run, by {c.get('by')}"
               if not c.get("run_id") else f"reconciled by {c.get('by')}: run {c['run_id']} ({c.get('status')} then, "
                                           f"{'started' if c.get('started_at') else 'never started'})")
        findings.append(f"dispatch   {did} ({x.get('mode')}) sent {x.get('at')}: {out}; {how}")
    real = list(dict.fromkeys(r["run_id"] for r in started if r.get("mode") == "real"))
    others = [i for i in dict.fromkeys(x.get("id") for r in rows for x in r.get("step_runs") or []
                                       if isinstance(x, dict) and x.get("started_at"))
              if i not in st["known_runs"] and not st["open"]]          # an open dispatch's run is not reconciled yet
    findings += [f"outside    run {i} of this protocol started outside followup_run dispatch (a journaled look saw "
                 "it): nothing records such a run, and the campaign ended there" for i in others]
    checks: list[dict] = []
    sec = {"verdict": None, "robot": robot, "run": None, "findings": findings, "checks": checks}
    if j["unreadable"]:
        checks.append(_check("journal", False, f"{j['unreadable']} unreadable line(s) in {JOURNAL} (a torn write or a "
                                               "hand edit): inspect it by hand; nothing is guessed"))
        return {**sec, "verdict": "FAIL"}
    if st["open"]:
        return {**sec, "verdict": "OPEN", "findings": findings + ["a dispatch is OPEN: python -m flexbench.followup_run"
                                                                   " reconcile first"]}
    if run is None:
        return {**sec, "verdict": "FAIL" if others else "NOT RUN", "findings": findings + [
            "no started run is reconciled in this journal (a run started outside followup_run dispatch is never "
            "recorded)"]}
    rid, mode = run.get("run_id"), run.get("mode")
    if real or others:              # one decision, one started real run, and no run outside dispatch
        checks.append(_check("played once", len(real) <= 1 and not others, (
            f"the decision played {len(real)} times ({', '.join(real)}); this section reads run {rid}" if len(real) > 1
            else f"run {', '.join(others)} of this protocol also started, outside followup_run dispatch" if others
            else f"the decision played once, in run {real[0]}")))
    pulled = [p for p in st["pulled"] if p.get("run_id") == rid]
    p, log = (pulled[-1] if pulled else None), inp["run_logs"].get(rid)
    info = {"id": rid, "mode": mode, "status": run.get("status"), "started_at": run.get("started_at"),
            "reconciled_by": run.get("by")}
    ended = False
    if p is None or log is None:
        checks.append(_check("run log", None, f"run {rid} is not pulled (python -m flexbench.followup_run pull)"))
    elif log["data"] is None:
        checks.append(_check("run log", False, f"{log['file']} ({_s(log['sha256'])}) cannot be read: {log['error']}"))
    else:
        doc = log["data"]
        data, proto, pulled_ok = doc.get("data") or {}, doc.get("protocol") or {}, doc.get("pulled") or {}
        params = {q.get("variableName"): q.get("value") for q in data.get("runTimeParameters") or []}
        cmds = (doc.get("commands") or {}).get("data") or []
        pip = sum(c.get("commandType") in ("aspirate", "dispense") and c.get("status") == "succeeded" for c in cmds)
        try:
            parsed = ingest.parse_run_log(log["path"])
        except (ValueError, KeyError, TypeError) as err:
            parsed = {"failed": [f"the log could not be read ({err})"], "per_step": {}}
        info.update(status=data.get("status"), created_at=data.get("createdAt"), completed_at=data.get("completedAt"),
                    started_at=data.get("startedAt") or run.get("started_at"), parameters=params,
                    offsets=len(data.get("labwareOffsets") or []), failed_commands=parsed["failed"],
                    pipetting_commands=pip, expected_pipetting_commands=eng.get("pipetting_commands"),
                    per_step_s=parsed["per_step"], log={"file": log["file"], "sha256": log["sha256"],
                                                        "complete": pulled_ok.get("complete")})
        ended = data.get("status") in TERMINAL and p.get("complete") is True and pulled_ok.get("complete") is True
        intact = log["sha256"] == p.get("sha256")
        name = proto.get("name") or (proto.get("metadata") or {}).get("protocolName") or ""
        files = [f.get("name") for f in proto.get("files") or [] if f.get("role") == "main"]
        diff = [f"{k} {_v(params.get(k))} (start_sent {_v(v)})" for src in ("lpc_parameters", "expected_parameters")
                for k, v in (s.get(src) or {}).items() if params.get(k) != v]
        if mode == "real" and params.get("dry_run") is not False:
            diff.append(f"dry_run {_v(params.get('dry_run'))} in a real run")
        want = s.get("lpc_offsets")             # the LPC run's offsets dispatch copied: (definitionUri, slot)
        short = sorted(_offset_keys(want) - _offset_keys(data.get("labwareOffsets")), key=str) if want is not None \
            else []
        findings += [f"run        {rid} ({mode}): {data.get('status')}; created {data.get('createdAt')}, started "
                     f"{info['started_at']}, completed {data.get('completedAt')}",
                     "parameters " + (", ".join(f"{k} {_v(v)}" for k, v in params.items()) or "none")
                     + f"; {info['offsets']} labware offsets",
                     "seconds    " + (", ".join(f"{k} {v:g}" for k, v in parsed["per_step"].items()) or "none")
                     + " (per step, from the run log)"]
        checks.append(_check("run log", intact and (ended or None),
                             f"{log['file']} ({_s(log['sha256'])}): " + (
                                 "the run ended and the log is complete" if ended else
                                 "the run had not ended or the log is incomplete: pull again once it has ended")
                             + ("" if intact else "; NOT the bytes the journal recorded")))
    outside = (run.get("seen") or {}).get("made_by_robot_start") is False
    if ended:                       # the run's own checks, once it has ended and its log is complete
        checks += [
            _check("status", data.get("status") == "succeeded", f"the run ended {data.get('status')}"),
            _check("protocol", data.get("protocolId") == s.get("protocol_id") and bool(res.get("tag"))
                   and res.get("tag") in name and files == [res.get("protocol_file")],
                   f"protocol {data.get('protocolId')} \"{name}\" ({', '.join(map(str, files)) or 'no file'})"),
            _check("bytes", bool(s.get("protocol_sha256")) and s.get("protocol_sha256") == eng.get("protocol_sha256")
                   == _sha(inp, "protocol"), f"start_sent protocol {_s(s.get('protocol_sha256'))} vs the "
                                             f"engine-checked {_s(eng.get('protocol_sha256'))}"),
            _check("failed commands", not parsed["failed"], f"{len(parsed['failed'])} failed"
                   + (f": {'; '.join(parsed['failed'][:3])}" if parsed["failed"] else "")),
            _check("pipetting", pip == eng.get("pipetting_commands"), f"{pip} of {_g(eng.get('pipetting_commands'))} "
                                                                     "aspirate and dispense commands (engine record)"),
            _check("parameters", not diff, "as start_sent journaled them" if not diff else ", ".join(diff)),
            _check("offsets", want is not None and not short, f"{info['offsets']} labware offsets in the run" + (
                f", none missing of the {len(want)} from LPC run {s.get('offsets_from_run')}" if want is not None
                and not short else f"; missing {', '.join(f'{u} in {sl}' for u, sl in short)} of LPC run "
                                   f"{s.get('offsets_from_run')}" if short else
                "; start_sent journaled no LPC offsets to compare")),
            _check("dispatch", not outside, f"run {rid} went through followup_run dispatch {run.get('dispatch_id')}"
                   if not outside else f"dispatch {run.get('dispatch_id')}'s records do not name run {rid} ("
                   f"{run.get('by')}): nothing shows that its operator OK, mount, lift and Skip pauses checks came "
                   "before it started")]
    verdict = ("FAKE ROBOT (no verdict)" if robot and robot["fake"] else
               "FAIL" if any(c["ok"] is False for c in checks) else
               "NOT PULLED" if any(c["ok"] is None for c in checks) else f"PASS ({mode})")
    return {**sec, "verdict": verdict, "run": info, "findings": findings}


# ------------------------------------------------------------------ 3. QC
def _mean(xs: list) -> float | None:
    return statistics.mean(xs) if xs else None


def _cv(xs: list) -> float | None:
    return statistics.stdev(xs) / statistics.mean(xs) if len(xs) > 1 and statistics.mean(xs) > 0 else None


def qc_metrics(fu_plan: dict, fu_reads: dict, main_info: dict) -> dict:
    """The follow-up plate on the 665/620 ratio: CV per group and per standard pair, Z' (vehicle vs reference
    bridge), donor-only / vehicle, buffer-only / Std0; its standard curve and IC50 fold vs the main plate's."""
    _, info = analyze.responses(fu_plan, fu_reads)
    ratio, am = info.get("ratio") or {}, fu_plan.get("assay_map") or {}

    def vals(pick) -> list:
        return [ratio[w] for w, m in am.items() if w in ratio and math.isfinite(ratio[w]) and pick(m)]

    grp = {g: vals(lambda m, g=g: m.get("group") == g) for g in fp.GROUPS}
    pairs: dict = {}
    for w, m in am.items():
        if m.get("kind") == "standard" and w in ratio:
            pairs.setdefault(m.get("final_nM"), []).append(ratio[w])
    veh, ref = grp["vehicle"], grp["reference_bridge"]
    sc, msc = info.get("standard_curve") or {}, (main_info or {}).get("standard_curve") or {}
    a, b, gap = sc.get("ic50_nM"), msc.get("ic50_nM"), abs((_mean(ref) or 0.0) - (_mean(veh) or 0.0))
    std0, neg = pairs.get(0.0) or [], vals(lambda m: m.get("kind") == "std_neg_control")
    return {"std_curve_ok": bool(sc.get("ok")), "std_ic50_nM": a, "main_std_curve_ok": bool(msc.get("ok")),
            "main_std_ic50_nM": b, "std_ic50_fold": max(a / b, b / a) if sc.get("ok") and msc.get("ok") else None,
            "ratio_cv": {g: _cv(grp[g]) for g in CV_GROUPS},
            "std_pair_cv_max": max((c for c in map(_cv, pairs.values()) if c is not None), default=None),
            "z_prime": 1 - 3 * (statistics.stdev(veh) + statistics.stdev(ref)) / gap
            if len(veh) > 1 and len(ref) > 1 and gap > 0 else None,
            "donor_only_frac": _mean(grp["donor_only"]) / _mean(veh) if grp["donor_only"] and veh else None,
            "std_neg_frac": _mean(neg) / _mean(std0) if neg and std0 else None}


def _decision(decision: dict) -> dict:
    return decision["decision"] if isinstance(decision.get("decision"), dict) else decision


def _span(sc: dict, groups: dict, vehicles=()) -> dict:
    """IC5..IC95 of standard curve sc (IC_q = IC50 x (q / (1 - q))^(1 / hill)) and each group (name -> responses) whose
    mean lies outside it or that holds a clipped well, as "name mean (n clipped)". A well at CLIP_NM counts in every
    group; a well at 0 counts in every group but a vehicle (vehicles: their names), which counts its 0 wells only
    above ZERO_SHARE of them (a basal vehicle near the curve top inverts to 0 now and then; its mean still counts)."""
    lo, hi = (sc["ic50_nM"] * (q / (1.0 - q)) ** (1.0 / sc["hill"]) for q in RANGE_Q)
    out = []
    for g, xs in groups.items():
        m, top, zero = _mean(xs), sum(x >= CLIP_NM for x in xs), sum(x <= 0.0 for x in xs)
        clipped = top + (zero if g not in vehicles or zero > ZERO_SHARE * len(xs) else 0)
        if m is not None and (clipped or not lo <= m <= hi):
            out.append(f"{g} {m:.1f}" + (f" ({clipped} clipped)" if clipped else ""))
    return {"ic5_nM": lo, "ic95_nM": hi, "out": out}


def _terms(xs: list, g: float) -> tuple[list, list, list]:
    """The delta-method terms of the bridged value over its 5 groups (V_main, the anchors, V_fu, R_fu, F): the
    derivatives, the standard errors of the means and the wells per group (1 anchor: R_fu's CV and wells)."""
    (vm, rm, vf, rf, f), sd = map(_mean, xs), [statistics.stdev(x) if len(x) > 1 else None for x in xs]
    n = [len(x) for x in xs]
    if sd[1] is None:
        sd[1], n[1] = sd[3] / rf * rm, n[3]
    w = rm - vm
    d = [1 - g, g, w * (f - rf) / (rf - vf) ** 2, -w * (f - vf) / (rf - vf) ** 2, w / (rf - vf)]
    return d, [s / math.sqrt(len(x)) for s, x in zip(sd, xs)], n


def _interval(xs: list, g: float) -> dict | None:
    """About 95 percent of the bridged value from the spread of its 5 groups, first order (delta method), with a t
    quantile at the Welch-Satterthwaite degrees of freedom of the 5 terms (few wells per group: 1.96 covers about 85
    percent). With 1 anchor, that well's spread is R_fu's CV, and its degrees of freedom R_fu's."""
    from scipy.stats import t as student
    if not xs[1] or any(len(x) < 2 for i, x in enumerate(xs) if i != 1):
        return None
    d, se, n = _terms(xs, g)
    c = [a * b for a, b in zip(d, se)]
    var, den = sum(x * x for x in c), sum(x ** 4 / (k - 1) for x, k in zip(c, n))
    df = var * var / den if den > 0 else math.inf
    q = float(student.ppf(0.975, df)) if math.isfinite(df) else 1.959964
    return {"half_width_IP1_nM": q * math.sqrt(var), "anchors": len(xs[1]), "df": df, "t": q}


def _g_se(xs: list) -> float | None:
    """The standard error of g = (F - V_fu) / (R_fu - V_fu) from the follow-up wells' spread (delta method)."""
    if any(len(x) < 2 for x in xs[2:]):
        return None
    (vf, rf, f), se = map(_mean, xs[2:]), [statistics.stdev(x) / math.sqrt(len(x)) for x in xs[2:]]
    d = ((f - rf) / (rf - vf) ** 2, -(f - vf) / (rf - vf) ** 2, 1 / (rf - vf))
    return math.sqrt(sum((a * b) ** 2 for a, b in zip(d, se)))


def bridge(main_plan, main_resp, decision, fu_plan, fu_resp, bridge_uM, *, main_curve_ok=True, fu_curve_ok=True,
           main_curve=None, fu_curve=None) -> dict:
    """The condition on the main plate's scale: y = V_main + (F - V_fu) / (R_fu - V_fu) x (R_main - V_main),
    R_main from the main plate's clean dose wells at bridge_uM (no suspect or excluded well). value None with a
    reason: std_curve_failed, no_clean_anchor, missing_wells (a group with no response), out_of_range (given both
    plates' standard curves: a bridge group outside IC5..IC95 of its own plate's curve, or clipped) or no_window."""
    d = _decision(decision)
    drop = {str(w).strip().upper() for k in ("suspect_wells", "exclude_wells") for w in d.get(k) or []}
    anchors = fp.bridge_anchors(main_plan, d, bridge_uM)
    veh = [w for w, m in main_plan["assay_map"].items() if m.get("kind") == "vehicle" and w in main_resp
           and w not in drop]
    groups = {"main vehicle": [main_resp[w] for w in veh], "main anchors": [main_resp[w] for w in anchors
                                                                            if w in main_resp],
              **{f"follow-up {g.replace('_', ' ')}": [fu_resp[w] for w, m in fu_plan["assay_map"].items()
                                                      if m.get("group") == g and w in fu_resp] for g in CV_GROUPS}}
    xs = list(groups.values())
    vm, rm, vf, rf, f = map(_mean, xs)
    out = {"value_IP1_nM": None, "anchors": anchors, "main_vehicle": vm, "main_reference": rm, "fu_vehicle": vf,
           "fu_reference": rf, "fu_condition": f, "window_ratio": None, "reason": None, "range": None,
           "fraction_of_window": None, "fraction_se": None, "potency_checked": False, "interval": None}
    if not (main_curve_ok and fu_curve_ok):
        return {**out, "reason": "std_curve_failed"}
    if main_curve and fu_curve:
        names, veh = list(groups), ("main vehicle", "follow-up vehicle")
        out["range"] = {"main": _span(main_curve, {k: groups[k] for k in names[:2]}, veh),
                        "followup": _span(fu_curve, {k: groups[k] for k in names[2:]}, veh)}
    if None not in (vf, rf, f) and rf > vf:     # the follow-up plate alone: measured whatever the range says
        out.update(fraction_of_window=(f - vf) / (rf - vf), fraction_se=_g_se(xs))
    if rm is None:
        return {**out, "reason": "no_clean_anchor"}
    if None in (vm, vf, rf, f):
        return {**out, "reason": "missing_wells"}
    if rf > vf and rm > vm:         # SCI-R4-1: the window too, before the range decides
        out["window_ratio"] = (rf - vf) / (rm - vm)
    if out["range"] and (out["range"]["main"]["out"] or out["range"]["followup"]["out"]):
        return {**out, "reason": "out_of_range"}
    if rf <= vf or rm <= vm:
        return {**out, "reason": "no_window"}
    g = out["fraction_of_window"]
    return {**out, "value_IP1_nM": vm + g * (rm - vm), "interval": _interval(xs, g)}


def refit(main_plan, main_resp, decision, chosen, y) -> dict:
    """The main curve refitted with the bridged value as score.apply_decision does with a fresh well: a repeat
    replaces its well's response and the well leaves exclude; a new concentration adds (the built final_uM, y)."""
    d, ref = _decision(decision), chosen.get("compound") or main_plan["target"]["reference"]
    ex = d.get("exclude_wells")         # as score._wells reads it: a list of well names, else none
    exclude = set(ex) if isinstance(ex, (list, tuple)) and all(isinstance(w, str) for w in ex) else set()
    out = {"kind": chosen.get("kind"), "y": y, "exclude": None, "after": None,
           "before": analyze.summarize(main_plan, main_resp)["fits"].get(ref)}
    if y is None:
        return out
    resp, extra = dict(main_resp), []
    if chosen.get("kind") == "repeat":
        resp[chosen["well"]] = y
        exclude.discard(chosen["well"])
    else:
        extra.append((float(chosen["final_uM"]), y))
    after = analyze.summarize(main_plan, resp, exclude=exclude, extra_by_compound={ref: extra})["fits"].get(ref)
    return {**out, "exclude": sorted(exclude), "after": after}


def _unbound(inp: dict, sent: dict | None = None) -> list[str]:
    """Each record QC reads that the others do not name, as a phrase naming it; [] when all are bound. The main plan
    and intake: campaign.json and decision.json inputs; decision.json: resolved.json and plan.json; resolved.json:
    its own tag (tag_of) and plan.json's; plan.json: the engine record's plan_sha256 and, for a reconciled run, its
    start_sent's (the plan frozen at upload), so plan.json edited after the run and checked again is not bound."""
    camp, D, R, P = inp["campaign"], *(_data(inp, k) for k in ("decision", "resolved", "plan"))
    E, plan_sha = _data(inp, "engine"), _sha(inp, "plan")
    ran = [n for n, v, use in (("the engine record", (E or {}).get("plan_sha256"), E is not None),
                               ("the run's start_sent", (sent or {}).get("plan_sha256"), sent is not None))
           if use and v != plan_sha]
    names = {"main_plan": f"the main plan {_at(camp, 'main', 'plan', 'file')}",
             "main_intake": f"the main intake {_at(camp, 'main', 'intake', 'file')}",
             **{k: f"step-01/{k}.json" for k in ("decision", "resolved", "plan")}}
    gone = [n for k, n in names.items() if not inp.get(k)]
    if gone:
        return [f"{', '.join(gone)} missing"]
    out = [f"{names['main_' + k]} is not the one campaign.json and decision.json name" for k in ("plan", "intake")
           if not _sha(inp, "main_" + k) == _at(camp, "main", k, "sha256") == _at(D, "inputs", k, "sha256")]
    if not _sha(inp, "decision") == _at(R, "decision", "sha256") == _at(P, "followup", "decision_sha256"):
        out.append("step-01/decision.json is not the one resolved.json and plan.json name")
    if R.get("tag") != fp.tag_of(R):
        out.append(f"step-01/resolved.json was edited after prepare (its fields give tag {fp.tag_of(R)})")
    if R.get("tag") != _at(P, "followup", "tag"):
        out.append(f"step-01/plan.json carries tag {_at(P, 'followup', 'tag')}, resolved.json {R.get('tag')}")
    if ran:
        out.append(f"step-01/plan.json ({_s(plan_sha)}) is not the plan {' and '.join(ran)} recorded")
    return out


def _limit(name: str, v, lo: str | None = None, hi: str | None = None) -> dict:
    lim = QC_LIMITS
    ok = v is not None and (lo is None or v >= lim[lo]) and (hi is None or v <= lim[hi])
    span = (f"{lim[lo]:g} to {lim[hi]:g}" if lo and hi else f"at least {lim[lo]:g}" if lo else f"at most {lim[hi]:g}")
    return _check(name, ok, f"{_g(v, '.3g')} ({span})" if v is not None else f"not measured ({span})")


def qc_section(inp: dict, execution: dict) -> dict:
    """NO DATA without a follow-up intake; FIXTURE (no verdict) with fixture evidence (everything still
    shown); else PASS when every check holds, records bound among them, FAIL with the failed checks listed."""
    fi, run = inp["intake"], execution.get("run") or {}
    sec = {"verdict": "NO DATA", "intake": None, "limits": dict(QC_LIMITS), "metrics": None, "bridge": None,
           "refit": None, "findings": [], "checks": []}
    if fi is None:
        sec["findings"].append(
            "no follow-up reader intake: FIXTURE reads become step-01/FIXTURE_intake.json (python -m "
            "flexbench.followup fixture --plan step-01/plan.json --out step-01 --seed <n>)"
            if _evidence(inp) == "fixture" else
            "no follow-up reader intake: read both NEW plates of the real run, then python -m flexbench.reader_packet "
            f"--plan step-01/plan.json ... --run-id {run.get('id')} --out step-01/intake.json"
            if run.get("mode") == "real" else
            "no follow-up reader intake: the reads of a reconciled REAL run become step-01/intake.json (python -m "
            "flexbench.reader_packet --plan step-01/plan.json ... --run-id <that run>); a practice run's give none")
        return sec
    data, mi = fi["data"], _data(inp, "main_intake") or {}
    P, D, R = (_data(inp, k) for k in ("plan", "decision", "resolved"))
    camp_intake = (inp["campaign"].get("main") or {}).get("intake") or {}
    ev = {"main intake": evidence_of(camp_intake, mi), "decision": evidence_of(D) if D else "missing",
          "follow-up intake": evidence_of(data, {"file": fi["file"]})}
    counts, prov, ids = (data.get(k) or {} for k in ("planned_well_counts", "plan_provenance", "physical_plate_ids"))
    mids, run_id = mi.get("physical_plate_ids") or {}, run.get("id")
    got_id, plan_sha = (data.get("run_ids") or {}).get("assay"), _sha(inp, "plan")
    n_plan = len((P or {}).get("assay_map") or {})
    rows = inp["journal"]["rows"]
    reconciled = next((r for r in journal_state(rows)["runs"] if r.get("run_id") == run_id), None)
    practice = {r.get("run_id") for r in journal_state(rows)["runs"] if r.get("mode") == "practice"}
    reused = sorted({str(v) for v in ids.values()} & {str(v) for v in mids.values()})
    unbound = _unbound(inp, _sent(inp, reconciled) if reconciled else None)
    redo = (f"; {got_id} is the reconciled PRACTICE run: move {fi['file']} aside and make it again from the real run's "
            f"reads with --run-id {run_id}" if got_id in practice and got_id != run_id and run_id else "")
    sec["intake"] = {"file": fi["file"], "sha256": fi["sha256"], "evidence": ev["follow-up intake"],
                     "complete": data.get("complete"), "recorded": counts.get("recorded"),
                     "expected": data.get("expected_wells"), "physical_plate_ids": ids, "run_ids": data.get("run_ids"),
                     "plan_sha256": prov.get("sha256")}
    checks = sec["checks"] = [
        _check("evidence", all(v == "measured" for v in ev.values()), ", ".join(f"{k} {v}" for k, v in ev.items())),
        _check("records bound", not unbound, "; ".join(unbound) if unbound else
               f"every record QC reads is the one the others name (sha256, tag {_at(R, 'tag')})"),
        _check("execution", execution.get("verdict") == "PASS (real)",
               f"section 2 is {execution.get('verdict')}; a QC verdict needs PASS (real)"),
        _check("run id", bool(run_id) and got_id == run_id,
               f"intake run {got_id} vs reconciled run {run_id or 'none'}{redo}"),
        _check("plan", prov.get("mode") == "archived_plan" and plan_sha is not None and prov.get("sha256") == plan_sha,
               f"intake made from plan {_s(prov.get('sha256'))}; step-01/plan.json is {_s(plan_sha)}"),
        _check("coverage", data.get("complete") is True
               and counts.get("recorded") == data.get("expected_wells") == n_plan,
               f"{counts.get('recorded')} of {data.get('expected_wells')} planned wells recorded (the follow-up plan "
               f"has {n_plan})"),
        _check("plates", len({str(v) for v in ids.values()}) == 2 and not reused,
               f"{ids.get('assay')}, {ids.get('standards')} vs main {mids.get('assay')}, {mids.get('standards')}: "
               + ("NEW plates" if not reused else f"{', '.join(reused)} reused"))]
    m = b = r = None
    try:
        if P is None or D is None or not inp["main_plan"] or not mi:
            raise Refusal("missing", "the follow-up plan, the decision or the main plate's records are missing")
        main_plan, top = inp["main_plan"]["data"], ((R or P.get("followup") or {}).get("bridge") or {}).get("final_uM")
        mresp, minfo = analyze.responses(main_plan, reads_of(mi))
        freads = reads_of(data)
        m, (fresp, finfo) = qc_metrics(P, freads, minfo), analyze.responses(P, freads)
        b = bridge(main_plan, mresp, D.get("decision") or {}, P, fresp, float(top),
                   main_curve_ok=m["main_std_curve_ok"], fu_curve_ok=m["std_curve_ok"],
                   main_curve=minfo.get("standard_curve"), fu_curve=finfo.get("standard_curve"))
        m["window_ratio"], why = b["window_ratio"], b["reason"]
        if D.get("chosen"):
            r = refit(main_plan, mresp, D.get("decision") or {}, D["chosen"], b["value_IP1_nM"])
    except (Refusal, KeyError, TypeError, ValueError, ArithmeticError) as e:
        why = f"not computed: {e.msg if isinstance(e, Refusal) else type(e).__name__ + ' ' + str(e)}"
    mm, cvs = m or {}, (m or {}).get("ratio_cv") or {}
    checks += [_limit(f"ratio CV {g.replace('_', ' ')}", cvs.get(g), hi="ratio_cv_max") for g in CV_GROUPS]
    checks += [_limit("standard pairs CV", mm.get("std_pair_cv_max"), hi="std_pair_cv_max"),
               _limit("Z' (ratio, vehicle vs reference bridge)", mm.get("z_prime"), lo="z_prime_min"),
               _limit("donor-only / vehicle", mm.get("donor_only_frac"), hi="donor_only_max_frac"),
               _limit("buffer-only / Std0", mm.get("std_neg_frac"), hi="std_neg_max_frac"),
               _limit("standard IC50 fold vs main", mm.get("std_ic50_fold"), hi="std_ic50_fold_max"),
               _limit("window vs main", mm.get("window_ratio"), lo="window_ratio_min", hi="window_ratio_max")]
    y, rng = (b or {}).get("value_IP1_nM"), (b or {}).get("range")
    checks.append(_check("bridge in range", bool(rng) and not rng["main"]["out"] and not rng["followup"]["out"], (
        "; ".join(f"{k} plate IC5-IC95 {x['ic5_nM']:.1f}-{x['ic95_nM']:.1f} nM: " + (
            "outside or clipped: " + ", ".join(x["out"]) if x["out"] else "its bridge groups inside")
            for k, x in (("main", rng["main"]), ("follow-up", rng["followup"]))) if rng else
        f"not checked ({why or 'no standard curve'})")))
    g, se = (b or {}).get("fraction_of_window"), (b or {}).get("fraction_se")
    cap = 1 + max(0.05, 3 * se) if se is not None else 1.05       # a sound plate gives g near 1 at most (SCI-R4-2)
    checks.append(_check("condition vs reference bridge", g is not None and g <= cap, (
        f"condition at {g:.2f} of the follow-up window, at most {cap:.2f} (1 + max(0.05, 3 SE))" if g <= cap else
        f"condition at {g:.2f} of the follow-up window, above {cap:.2f} (1 + max(0.05, 3 SE)): tubes R and F swapped, "
        "tube R diluted or missing, or the reference not at plateau on this plate") if g is not None else
        f"not measured ({why or 'no window'})"))
    checks.append(_check("bridged value", y is not None,
                         f"{_g(y, '.1f')} IP1 nM" if y is not None else f"none ({why})"))
    sec["findings"] = [f"intake     {fi['file']} ({ev['follow-up intake']}, {_s(fi['sha256'])}): "
                       f"{counts.get('recorded')} of {data.get('expected_wells')} wells recorded"]
    if m:
        sec["findings"].append(f"standards  curve {'ok' if m['std_curve_ok'] else 'FAILED'}, IC50 "
                               f"{_g(m['std_ic50_nM'], '.1f')} nM vs main {_g(m['main_std_ic50_nM'], '.1f')} nM")
    hill = ((r or {}).get("before") or {}).get("hill")
    shift = (abs(hill) * g * (1 - g) * math.log(POTENCY_FOLD) * (b["main_reference"] - b["main_vehicle"])
             if y is not None and g is not None and isinstance(hill, (int, float)) else None)     # SCI-R4-5
    off = shift is not None and shift > POTENCY_SHARE * abs(y)
    caveat = (f"{_POTENCY} (a {POTENCY_FOLD:g}-fold potency change between days moves this value about {shift:.0f} "
              f"IP1 nM, {100 * shift / abs(y):.0f} percent)" if off else "")
    if b:
        b["potency_shift_IP1_nM"] = shift
        ci = b["interval"]
        sec["findings"].append(
            f"bridge     {_g(y, '.1f')} IP1 nM on the main plate's scale" + (
                f" (+-{ci['half_width_IP1_nM']:.1f}, about 95 percent from the wells' spread"
                + (", 1 anchor: its spread taken from the follow-up reference bridge" if ci["anchors"] == 1 else "")
                + ")" if ci else "") + f" (anchors {', '.join(b['anchors']) or 'none'}: "
            f"main vehicle {_g(b['main_vehicle'], '.1f')}, reference {_g(b['main_reference'], '.1f')}; follow-up "
            f"vehicle {_g(b['fu_vehicle'], '.1f')}, reference {_g(b['fu_reference'], '.1f')}, condition "
            f"{_g(b['fu_condition'], '.1f')}; window {_g(b['window_ratio'], '.2f')})" + (f"; {why}" if why else "")
            + (f"; {caveat}" if off else "") + (f"; {_TUBE_F}" if y is not None else ""))
    if r and r["after"]:
        before, after = r["before"] or {}, r["after"]
        sec["findings"].append(f"refit      EC50 {_g(before.get('ec50_uM'), '.4g')} -> "
                               f"{_g(after.get('ec50_uM'), '.4g')} uM, top {_g(before.get('top'), '.1f')} -> "
                               f"{_g(after.get('top'), '.1f')} IP1 nM, with the bridged value "
                               f"({_condition(D.get('chosen') or {})})" + (f"; {caveat}" if off else ""))
    sec.update(metrics=m, bridge=b, refit=r, verdict="FIXTURE (no verdict)" if _evidence(inp) == "fixture" else
               "PASS" if all(c["ok"] for c in checks) else "FAIL")
    return sec


# ------------------------------------------------------------------ report
def build_report(root) -> dict:
    inp = load_inputs(root)
    ev, res, fi = _evidence(inp), _data(inp, "resolved") or {}, inp["intake"]
    execution = execution_section(inp)
    log = inp["run_logs"].get((execution.get("run") or {}).get("id"))
    return {"schema": SCHEMAS["report"], "evidence": ev, "label": FIXTURE_NOTE if ev == "fixture" else None,
            "tag": res.get("tag"), "written_at": now(), "purpose": inp["campaign"].get("purpose"),
            "inputs": {**{k: _sha(inp, key) for k, key in (
                ("main_plan", "main_plan"), ("main_intake", "main_intake"), ("decision", "decision"),
                ("resolved", "resolved"), ("plan", "plan"), ("protocol", "protocol"), ("engine_check", "engine"))},
                "journal": inp["journal"]["sha256"], "run_log": log["sha256"] if log else None,
                "intake": {"file": fi["file"], "sha256": fi["sha256"]} if fi else None},
            "software_replay": software_section(inp), "execution": execution, "qc": qc_section(inp, execution)}


def report_text(rep: dict) -> str:
    """Plain text, one finding per line, the 3 numbered sections; every line labeled with the evidence."""
    ev, ins = rep.get("evidence"), rep.get("inputs") or {}
    lines = [f"flexbench follow-up report {rep.get('tag') or '(no follow-up prepared yet)'}: {rep.get('purpose')} "
             f"campaign, evidence {ev}, written {rep.get('written_at')}"]
    lines += [f"label      {rep['label']}"] if rep.get("label") else []
    lines.append("inputs     " + ", ".join(f"{k} {_s(v if isinstance(v, str) or v is None else v.get('sha256'))}"
                                           for k, v in ins.items()))
    for n, (key, title) in enumerate(_SECTIONS, start=1):
        sec = rep[key]
        lines += [f"{n}. {title}: {sec['verdict']}", *("  " + f for f in sec.get("findings") or []),
                  *(f"  {'ok      ' if c['ok'] else 'NOT DONE' if c['ok'] is None else 'NOT OK  '} {c['name']}: "
                    f"{c['detail']}" for c in sec.get("checks") or [])]
    return "".join(labeled(ln.encode("ascii", "backslashreplace").decode("ascii"), ev) + "\n" for ln in lines)


def _clean(x):
    """JSON-safe: a NaN or infinite float becomes null (report.json is written with allow_nan=False)."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


@contextlib.contextmanager
def _locked(sdir: pathlib.Path):
    from . import bench             # step_lock gives a bench.RunLock; bench loads cases and scores, so only here
    lock = step_lock(sdir)
    try:
        lock.acquire()
    except bench.RunLocked as e:
        pid = re.search(r"\(pid (\d+)\)", str(e))
        held = f"held by pid {pid.group(1)}, another command for this step" if pid else f"not available ({e})"
        raise Refusal("locked", f"{lock.path} is {held}; run the report when it has ended. {_NS}") from None
    try:
        yield
    finally:
        lock.release()


def write_report(root) -> tuple[pathlib.Path, pathlib.Path]:
    """build_report under the step lock, then report.json and report.txt (each written to .part, then replaced)."""
    root = pathlib.Path(root)
    load_campaign(root)             # a folder that is no campaign is refused before step-01 is made
    sdir = step_dir(root, 1)
    sdir.mkdir(parents=True, exist_ok=True)
    with _locked(sdir):
        rep = build_report(root)
        write_replace(sdir / "report.json", _clean(rep))
        write_replace(sdir / "report.txt", report_text(rep))
    return sdir / "report.json", sdir / "report.txt"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.followup_report", description=__doc__.split("\n\n")[0])
    ap.add_argument("--dir", type=pathlib.Path, required=True, help="the campaign folder")
    a = ap.parse_args(argv)
    try:
        _, txt = write_report(a.dir)
    except Refusal as e:
        return refused(e)
    print(txt.read_text(encoding="ascii"), end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
