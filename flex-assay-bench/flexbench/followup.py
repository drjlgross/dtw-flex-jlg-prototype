"""Plan-side commands of the one-step follow-up: a labeled fixture, the campaign folder, the decision, the protocol.

What it is: the campaign I/O around followup_plan. fixture writes FIXTURE-labeled
simulated reader counts (a CSV, its write-once manifest, the reader intake). init archives the main plan that ran
and its complete intake, made with --plan from those bytes, in a new campaign folder. decide shows one policy the
archived plate in the bench's packet fields and records its choice and why, write-once and bound by sha256 to the
plan, the intake and the exact packet. prepare writes resolved.json, plan.json, the protocol and deck.txt, again
and again until an upload is journaled. check runs the Opentrons engine and the tip-well check: engine_check.json.
What it is not: no robot traffic (followup_run), no report (followup_report). An external policy is refused on
measured evidence: the shared SYSTEM_PROMPT tells the model the run is simulated.

  python -m flexbench.followup fixture --plan PLAN --out DIR --seed N [--fault-well W] [--cells-scale X] [--run-id ID]
  python -m flexbench.followup init --dir D --plan PLAN --intake INTAKE --purpose demo|experiment [--main-log LOG]
  python -m flexbench.followup decide --dir D [--policy baseline|naive | --policy-cmd CMD] [--timeout S]
  python -m flexbench.followup prepare --dir D [--tips fresh|operator|run-log|plan] [--tip-start t50=A2:5,...]
                                       [--master-uL N]
  python -m flexbench.followup check --dir D
Exit 0: done (fixture complete, decision buildable, engine and tip wells ok); 1: written but incomplete, not
buildable or not ok; 2: refused ("REFUSED [code]: ...") or a usage error.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import pathlib
import re
import shlex

from . import __version__, analyze, bench, cases, policies, reader_packet
from . import followup_plan as fp
from . import labware as L
from .decision_prompt import SCHEMA_TEXT, SYSTEM_PROMPT, PolicyError, assert_no_hidden, validate_decision
from .followup_io import (FIXTURE_NOTE, PURPOSES, SCHEMAS, Refusal, evidence_of, journal_read, journal_state, labeled,
                          load_campaign, main_values, new_campaign, now, read_json, reads_of, refused, run_params,
                          sha256_file, step_dir, step_lock, unbuildable, write_once, write_replace)
from .sim import Sim, nominal_run

# copied verbatim from cases.make_case (tests/test_followup.py compares them)
QUESTION = ("Is the focal compound's dose response genuine, or did a handling error cause it? "
            "Name the affected wells if any. Then choose ONE extra experiment: repeat one "
            "well (fresh preparation of that well's concentration), or test the focal compound "
            "at one new final concentration.")
LAYOUT = ("Dilution plate rows A-D = compounds 1-4 (series 1), rows E-H = the same compounds "
          "(series 2, an independent dilution). Assay column c comes from dilution column c. "
          "Column 1 = vehicle.")
ANSWER_FORMAT = {"call": "genuine | handling_error", "suspect_wells": ["B11"], "exclude_wells": ["B11"],
                 "next": {"type": "repeat", "well": "B11"}, "next_alt": {"type": "new_concentration", "final_uM": 30.0},
                 "rationale": "one or two sentences"}
SIM_PHARMACOLOGY = {"ec50_uM": 0.05, "emax": 1.0, "hill": 1.0}      # the fixture's reference agonist

_NS = "Nothing was sent to the robot."
_SIM_HEAD = "# SIMULATED reader export. flexbench.\n"
_TIPS = ("fresh", "operator", "run-log", "plan")
_START = re.compile(r"(t50|t200|t1000)=([A-D][1-4]):(\d{1,2})")


def _say(*lines: str, evidence: str) -> None:
    for line in lines:
        print(labeled(line, evidence).encode("ascii", "backslashreplace").decode("ascii"), flush=True)


def _once(path: pathlib.Path, data) -> str:
    """write_once, except that a file already holding exactly these bytes (an interrupted run's) is kept."""
    data = data.encode("utf-8") if isinstance(data, str) else data
    if path.is_file() and path.read_bytes() == data:
        return hashlib.sha256(data).hexdigest()
    return write_once(path, data)


def _run_file(run_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", run_id) + ".json"     # robot.pull_run's file name


def _plan_source(path: pathlib.Path) -> tuple[dict, dict]:
    try:
        return reader_packet.plan_source(path)
    except FileNotFoundError:
        raise Refusal("missing", f"{path} is missing. {_NS}") from None
    except (OSError, ValueError) as e:
        raise Refusal("bad_json", f"{path} is not an archived flexbench.plan/1 ({e}). {_NS}") from None


@contextlib.contextmanager
def _locked(sdir: pathlib.Path):
    try:
        lock = step_lock(sdir).acquire()
    except bench.RunLocked as e:        # its text speaks of bench runs: only the holder's pid is kept
        pid = re.search(r"\(pid (\d+)\)", str(e))
        why = f"another follow-up command holds it (pid {pid.group(1)})" if pid else str(e)
        raise Refusal("locked", f"{sdir / 'run.lock'} cannot be taken: {why}. Run this command when that one has "
                                f"ended. {_NS}") from None
    try:
        yield
    finally:
        lock.release()


# ----------------------------------------------------------------------------- fixture

def _fault(plan: dict, ref: str, well: str) -> dict:
    w = str(well).strip().upper()
    m, group = (plan.get("assay_map") or {}).get(w) or {}, None
    if "followup" not in plan and m.get("kind") == "dose" and m.get("compound") == ref:
        group = next((op["id"] for op in plan["ops"] if op["op"] == "group" and op["step"] == "compound"
                      and op["transfers"][0]["src"]["col"] == int(w[1:])), None)
    if group is None:
        raise Refusal("fixture_bad", f"--fault-well {well}: a fault goes on a dose well of the reference {ref} in a "
                                     f"main plan. {_NS}")
    return {"type": "missed_transfer", "group": group, "transfer": 0, "channel": L.ROWS.index(w[0]), "well": w}


def make_fixture(plan_path, out_dir, seed, fault_well=None, cells_scale=1.0, run_id=None) -> dict:
    """Simulated reader counts of one plan, labeled FIXTURE in the data itself: the CSV with a label
    column on every row, its write-once manifest and the reader intake made from it, FIXTURE- plate and run ids."""
    plan_path, out = pathlib.Path(plan_path), pathlib.Path(out_dir)
    plan, prov = _plan_source(plan_path)
    if plan["assay"] not in ("ip1", "camp_gs", "camp_gi") or plan["fmt"] != "96":
        raise Refusal("not_built", f"the fixture writes 620/665 counts of 96-well HTRF plans, not {plan['assay']} "
                                   f"{plan['fmt']}. {_NS}")
    sha8, ref = prov["sha256"][:8], plan["target"]["reference"]
    run_id = f"FIXTURE-RUN-{sha8}" if run_id is None else str(run_id)
    if not run_id.startswith("FIXTURE-") or not (math.isfinite(cells_scale) and cells_scale > 0):
        raise Refusal("fixture_bad", f"run id {run_id!r}, cells scale {cells_scale!r}: a fixture run id starts with "
                                     f"FIXTURE- and the cells scale is above 0. {_NS}")
    faults = [] if fault_well is None else [_fault(plan, ref, fault_well)]
    ids, stem = {"assay": f"FIXTURE-ASSAY-{sha8}", "standards": f"FIXTURE-STD-{sha8}"}, f"FIXTURE_reads_{sha8}_s{seed}"
    paths = {"csv": out / f"{stem}.csv", "manifest": out / f"{stem}.manifest.json",
             "intake": out / "FIXTURE_intake.json"}
    here = [p.name for p in paths.values() if p.exists()]
    if here:
        raise Refusal("exists", f"{out} holds fixture files already ({', '.join(here)}); a fixture is written once. "
                                f"{_NS}")
    sim_plan, pharmacology = copy.deepcopy(plan), {ref: dict(SIM_PHARMACOLOGY)}
    sim_plan["volumes_uL"]["cells"] = plan["volumes_uL"]["cells"] / cells_scale     # Sim's cell fraction: plate effect
    reads = Sim(sim_plan, seed=seed, faults=faults).run().reader(pharmacology)
    buf = io.StringIO()
    rows = csv.writer(buf, lineterminator="\n")
    rows.writerow(["plate_id", "well", "620", "665", "label"])
    for key, r in reads.items():
        role, well = ("standards", key.split(":", 1)[1]) if key.startswith("standards:") else ("assay", key)
        rows.writerow([ids[role], well, r["620"], r["665"], FIXTURE_NOTE])
    csv_sha = write_once(paths["csv"], buf.getvalue())
    try:
        intake = reader_packet.packet(plan_path, [paths["csv"]], assay_plate_id=ids["assay"],
                                      standards_plate_id=ids["standards"], run_id=run_id)
    except (OSError, ValueError, KeyError) as e:
        paths["csv"].unlink(missing_ok=True)
        raise Refusal("fixture_bad", f"the fixture's reader intake failed ({e}); no file was kept. {_NS}") from None
    write_once(paths["manifest"], {
        "schema": SCHEMAS["fixture"], "label": FIXTURE_NOTE, "csv": {"file": paths["csv"].name, "sha256": csv_sha},
        "plan": {"file": plan_path.name, "sha256": prov["sha256"]}, "physical_plate_ids": ids, "run_id": run_id,
        "seed": seed, "cells_scale": cells_scale, "faults": faults, "simulated_pharmacology": pharmacology,
        "generator": "python -m flexbench.followup fixture", "flexbench_version": __version__})
    write_once(paths["intake"], intake)
    _say(f"fixture   {out}: {paths['csv'].name}, {paths['manifest'].name}, {paths['intake'].name}",
         f"coverage  {intake['planned_well_counts']['recorded']} of {intake['expected_wells']} planned wells recorded"
         + ("" if intake["complete"] else ": NOT complete"), evidence="fixture")
    return {**{k: str(p) for k, p in paths.items()}, "complete": intake["complete"]}


# ----------------------------------------------------------------------------- campaign and decision

def init(root, plan_path, intake_path, purpose, main_log=None) -> dict:
    """A new campaign folder: the archived main plan that ran, its complete reader intake made with
    --plan from those plan bytes and, optionally, the main run's pulled log. campaign.json is written last."""
    root, plan_path, intake_path = pathlib.Path(root), pathlib.Path(plan_path), pathlib.Path(intake_path)
    if (root / "campaign.json").exists():
        raise Refusal("exists", f"{root / 'campaign.json'} exists already; a campaign folder is made once. {_NS}")
    if purpose not in PURPOSES:
        raise Refusal("bad_campaign", f"purpose {purpose!r} is not one of {', '.join(PURPOSES)}. {_NS}")
    plan, prov = _plan_source(plan_path)
    ref, intake = fp.reference_only(plan), read_json(intake_path)
    made = intake.get("plan_provenance") or {}
    if intake.get("schema") != "flexbench.reader_packet/1":
        raise Refusal("bad_json", f"{intake_path} is not a flexbench.reader_packet/1 intake. {_NS}")
    if made.get("mode") != "archived_plan":
        raise Refusal("intake_not_archived", f"{intake_path} was made from a {made.get('mode')} design, not from the "
                                             f"archived plan: make the intake with --plan PATH. {_NS}")
    if made.get("sha256") != prov["sha256"]:
        raise Refusal("intake_plan_mismatch", f"{intake_path} was made from plan bytes {str(made.get('sha256'))[:12]}, "
                                              f"not from {plan_path} ({prov['sha256'][:12]}). {_NS}")
    if intake.get("complete") is not True:
        raise Refusal("intake_incomplete", f"{intake_path} is not complete ({intake.get('planned_well_counts')}); only "
                                           f"a complete intake starts a campaign. {_NS}")
    ev, run_id = evidence_of(intake, {"file": intake_path.name}), (intake.get("run_ids") or {}).get("assay")
    if main_log is not None:
        log_id = (read_json(main_log).get("data") or {}).get("id")
        if not run_id or log_id != run_id:
            raise Refusal("main_log_mismatch", f"{main_log} is the log of run {log_id}, not of the intake's run "
                                               f"{run_id}. {_NS}")
    s0 = step_dir(root, 0)
    name, other = ("FIXTURE_intake.json", "intake.json") if ev == "fixture" else ("intake.json", "FIXTURE_intake.json")
    if (s0 / other).exists():
        raise Refusal("exists", f"{s0 / other} exists already; a campaign holds one main intake. {_NS}")
    plan_sha, intake_sha = _once(s0 / "plan.json", plan_path.read_bytes()), _once(s0 / name, intake_path.read_bytes())
    log = None
    if main_log is not None:
        f = f"step-00/runs/{_run_file(run_id)}"
        log = {"file": f, "sha256": _once(root / f, pathlib.Path(main_log).read_bytes()), "run_id": run_id}
    camp = {"schema": SCHEMAS["campaign"], "purpose": purpose, "created_at": now(), "flexbench_version": __version__,
            "assay": plan["assay"], "fmt": plan["fmt"], "reference": ref,
            "main": {"plan": {"file": "step-00/plan.json", "source_name": plan_path.name, "sha256": plan_sha},
                     "intake": {"file": f"step-00/{name}", "sha256": intake_sha, "evidence": ev,
                                "physical_plate_ids": intake.get("physical_plate_ids"),
                                "run_ids": intake.get("run_ids")},
                     "run_log": log}}
    write_once(root / "campaign.json", camp)
    _say(f"campaign  {root} ({purpose}, evidence {ev}): {ref} only, main plan {plan_sha[:12]} ({plan_path.name}), "
         f"run {run_id}" + (", with its pulled log" if log else ""),
         f"next      python -m flexbench.followup decide --dir {root}", evidence=ev)
    return camp


def _main_inputs(root: pathlib.Path, camp: dict) -> tuple[dict, dict, dict, str]:
    """The archived main plan and intake, each checked against the sha256 campaign.json recorded at init."""
    try:
        m = camp["main"]
        files = {k: (root / m[k]["file"], m[k]["sha256"]) for k in ("plan", "intake")}
    except (KeyError, TypeError):
        raise Refusal("bad_campaign", f"{root / 'campaign.json'} names no main plan and intake. {_NS}") from None
    for path, sha in files.values():
        if sha256_file(path) != sha:
            raise Refusal("bad_campaign", f"{path} differs from the sha256 campaign.json recorded at init; the records "
                                          f"are bound by sha256, so start a new campaign folder. {_NS}")
    main, intake = read_json(files["plan"][0]), read_json(files["intake"][0])
    inputs = {"plan": {"file": m["plan"]["file"], "sha256": m["plan"]["sha256"]},
              "intake": {"file": m["intake"]["file"], "sha256": m["intake"]["sha256"],
                         "complete": intake.get("complete"), "physical_plate_ids": intake.get("physical_plate_ids"),
                         "run_ids": intake.get("run_ids")}}
    return main, intake, inputs, evidence_of(m, intake)


def _packet(main: dict, intake: dict, intake_sha: str, evidence: str) -> dict:
    ref, reads = fp.reference_only(main), reads_of(intake)
    resp, info = analyze.responses(main, reads)
    fits, cam = analyze.summarize(main, resp)["fits"], nominal_run(main).camera()
    export = cases.reader_csv(main, reads)
    if evidence == "measured":          # the same rows; the bench's "# SIMULATED" header would be wrong
        export = f"# MEASURED reader export (intake {intake_sha[:12]}). flexbench.\n" + export.removeprefix(_SIM_HEAD)
    packet = {"assay": main["assay"], "format": main["fmt"], "kit": main["kit"], "target": main["target"],
              "focal_compound": ref, "reference_compound": ref, "question": QUESTION, "layout": LAYOUT,
              "plate_map": main["assay_map"],
              "expected_volume_uL": {"assay": cam.get(main["plate_lw"], {}), "dilution": cam.get("deep96", {})},
              "camera_volume_uL": {"assay": {}, "dilution": {}}, "robot_log": [], "reader_export_csv": export,
              "derived": {"response_units": "IP1 nM", "response": {w: round(v, 4) for w, v in resp.items()},
                          "fits": fits, "standard_curve": info.get("standard_curve")},
              "answer_format": copy.deepcopy(ANSWER_FORMAT)}
    assert_no_hidden(packet)
    return packet


def decision_packet(root) -> tuple[dict, dict]:
    """(packet, inputs) from step-00 only: the bench's packet fields (cases.make_case minus case_id) for the archived
    plate. No camera at the run site and no robot log: the plan and the reader intake are the evidence."""
    root = pathlib.Path(root)
    main, intake, inputs, ev = _main_inputs(root, load_campaign(root))
    return _packet(main, intake, inputs["intake"]["sha256"], ev), inputs


def decide(root, policy="baseline", policy_cmd=None, timeout=600.0) -> dict:
    """One policy picks the one extra experiment; the record keeps its answer, why, the exact packet and the input
    hashes. A choice the follow-up cannot build is recorded too, with buildable false and the refusal."""
    root = pathlib.Path(root)
    camp, sdir = load_campaign(root), step_dir(root, 1)
    if (sdir / "decision.json").exists():
        raise Refusal("exists", f"{sdir / 'decision.json'} exists already: one decision per campaign folder; for "
                                f"another decision, {new_campaign(root, camp)}. {_NS}")
    main, intake, inputs, ev = _main_inputs(root, camp)
    if policy_cmd is not None and ev == "measured":
        raise Refusal("policy_simulated_only", "an external policy reads the shared SYSTEM_PROMPT, which says the run "
                                               "is simulated; on measured evidence use --policy baseline or naive. "
                                               f"Nothing was written. {_NS}")
    try:
        runnable = policy_cmd is None or bool(shlex.split(policy_cmd))
    except ValueError:                  # an unclosed quote
        runnable = False
    if not runnable:
        raise Refusal("decision_invalid", f"--policy-cmd {policy_cmd!r} is no command line: nothing ran and nothing "
                                          f"was written. {_NS}")
    packet = _packet(main, intake, inputs["intake"]["sha256"], ev)
    text, psha = json.dumps(packet, indent=1, allow_nan=False) + "\n", bench.packet_sha(packet)     # what it saw
    if policy_cmd is not None:
        raw = policies.external(policy_cmd, packet, timeout)
        model = raw.get("model")
        pol = {"name": "external", "kind": "external", "version": model if isinstance(model, str) else "unknown",
               "cmd": policy_cmd}
        prompt = hashlib.sha256((SYSTEM_PROMPT + SCHEMA_TEXT).encode("utf-8")).hexdigest()
    elif policy in ("baseline", "naive"):
        raw, prompt = getattr(policies, policy)(packet), None
        pol = {"name": policy, "kind": "builtin", "version": bench.BUILTIN[policy]["version"], "cmd": None}
    else:
        raise ValueError(f"policy {policy!r}: the builtin policies here are baseline and naive")
    try:
        decision = validate_decision(raw)
    except PolicyError as e:
        print(f"policy answer: {json.dumps(raw, default=str)[:2000]}", flush=True)
        raise Refusal("decision_invalid", f"the {pol['name']} policy's answer is not a decision ({e}); nothing was "
                                          f"written, and decide can run again. {_NS}") from None
    try:
        chosen, refusal = fp.choose(main, decision), None
    except Refusal as e:
        chosen, refusal = None, {"code": e.code, "msg": e.msg}
    rec = {"schema": SCHEMAS["decision"], "step": 1, "evidence": ev, "label": FIXTURE_NOTE if ev == "fixture" else None,
           "created_at": now(), "flexbench_version": __version__, "inputs": inputs,
           "packet": {"file": "step-01/packet.json", "sha256": _once(sdir / "packet.json", text), "packet_sha": psha},
           "policy": pol, "prompt_sha256": prompt, "decision": decision, "chosen": chosen,
           "buildable": refusal is None, "refusal": refusal}
    write_once(sdir / "decision.json", rec)
    built = (f"{chosen['kind']} {chosen['final_uM']:g} uM {chosen['compound']}, buildable" if chosen
             else f"NOT BUILDABLE [{refusal['code']}]: {refusal['msg']}")
    _say(f"decision  {decision['call']}, next {json.dumps(decision['next'])} ({pol['name']} policy)",
         f"why       {decision['rationale']}", f"follow-up {built}", f"record    {sdir / 'decision.json'}",
         f"next      python -m flexbench.followup prepare --dir {shlex.quote(str(root))}" if chosen else
         f"next      {new_campaign(root, camp)} (this decision builds no follow-up)", evidence=ev)
    return rec


# ----------------------------------------------------------------------------- follow-up files

def _main_log(root: pathlib.Path, camp: dict, intake: dict, need: str = "--tips run-log needs") -> dict:
    """The main run's pulled log for --tips run-log, or for its App values: step-00/runs/<intake run id>.json."""
    run_id = (intake.get("run_ids") or {}).get("assay") or ""
    path, rec = step_dir(root, 0) / "runs" / _run_file(run_id), camp["main"].get("run_log") or {}
    if not run_id or not path.is_file():
        raise Refusal("tips_no_log", f"{need} the main run's pulled log {path} (init --main-log puts it there). {_NS}")
    if rec and sha256_file(path) != rec.get("sha256"):
        raise Refusal("bad_campaign", f"{path} differs from the sha256 campaign.json recorded at init. {_NS}")
    doc = read_json(path)
    if (doc.get("data") or {}).get("id") != run_id:
        raise Refusal("main_log_mismatch", f"{path} is not the log of the intake's run {run_id}. {_NS}")
    return doc


def _tip_start(text: str) -> dict:
    """--tip-start t50=A2:5,t200=C1:2,t1000=C3:2 -> {"t50": ("A2", 5), ...}."""
    out: dict = {}
    for part in filter(None, (p.strip() for p in str(text).split(","))):
        m = _START.fullmatch(part)
        if not m or m.group(1) in out:
            raise Refusal("tips_bad_start", f"--tip-start {text!r}: write SIZE=SLOT:COLUMN once per tip size, for "
                                            f"example t50=A2:5,t200=C1:2,t1000=C3:2. {_NS}")
        out[m.group(1)] = (m.group(2), int(m.group(3)))
    return out


def _decision_record(path: pathlib.Path, main: dict, inputs: dict) -> dict:
    """decision.json as decide wrote it for this campaign: its shape (bad_json), the inputs prepare derives now and,
    when buildable, chosen equal to choose() on its decision again (bad_campaign)."""
    rec, none = read_json(path), type(None)
    new = new_campaign(path.parent.parent, load_campaign(path.parent.parent))
    new = new[0].upper() + new[1:]
    built = rec.get("buildable") is True            # decide writes chosen or refusal, never both
    shape = {"inputs": dict, "decision": dict, "buildable": bool, "policy": dict, "label": (str, none),
             "chosen": dict if built else none, "refusal": none if built else dict}
    bad = [k for k, t in shape.items() if not isinstance(rec.get(k), t)]
    try:
        decision = None if bad else validate_decision(rec["decision"])
    except PolicyError as e:
        bad.append(f"decision ({e})")
    if bad:
        raise Refusal("bad_json", f"{path} is not a decision record as decide writes it (wrong or missing: "
                                  f"{', '.join(bad)}). {new}. {_NS}")
    if rec.get("schema") != SCHEMAS["decision"] or rec["inputs"] != inputs:
        raise Refusal("bad_campaign", f"{path} was not decided on this campaign's main plan and intake: its inputs "
                                      f"differ. {new}. {_NS}")
    if rec["buildable"]:
        try:
            again = fp.choose(main, decision)
        except Refusal as e:
            again = f"choose refuses it now [{e.code}]"
        if again != rec["chosen"]:
            diff = again if isinstance(again, str) else "differs in " + ", ".join(
                k for k in sorted({*again, *rec["chosen"]}) if again.get(k) != rec["chosen"].get(k))
            raise Refusal("bad_campaign", f"{path} records a chosen condition its own decision does not give again "
                                          f"({diff}). {new}. {_NS}")
    return rec


def prepare(root, tips="fresh", starts=None, master_uL=None) -> dict:
    """Resolve the follow-up and write resolved.json, plan.json, the protocol and deck.txt: again and
    again until an upload is journaled, then frozen. A stale engine record goes. Returns the resolved record."""
    root = pathlib.Path(root)
    camp, sdir, mode = load_campaign(root), step_dir(root, 1), str(tips).replace("-", "_")
    if starts is not None and mode != "operator":
        raise Refusal("tips_bad_start", f"--tip-start goes with --tips operator only, not --tips {tips}. {_NS}")
    main, intake, inputs, _ = _main_inputs(root, camp)
    rec = _decision_record(sdir / "decision.json", main, inputs)        # before anything is built
    dec_sha = sha256_file(sdir / "decision.json")
    with _locked(sdir):
        rows, bad = journal_read(sdir)
        if journal_state(rows)["frozen"] or bad:
            what = "an upload or an unreadable line" if bad else "an upload"
            raise Refusal("frozen", f"{sdir / 'dispatch.jsonl'} holds {what}: the follow-up files stay as they went to "
                                    f"the robot. {_NS}")
        doc = _main_log(root, camp, intake) if mode == "run_log" else None
        nope = unbuildable(root, camp)          # why, and the way on (resolve would refuse it too)
        if nope:
            raise Refusal("decision_unbuildable", f"{nope[0].upper()}{nope[1:]}. {_NS}")
        # the main run's App values, from the log init recorded; its lift sets the troughs
        log = _main_log(root, camp, intake, "campaign.json records") if camp["main"].get("run_log") else {}
        params = run_params(log)
        resolved, plan = fp.resolve(main, rec, mode, main_plan_sha256=inputs["plan"]["sha256"],
                                    decision_sha256=dec_sha, starts=starts, main_doc=doc, master_uL=master_uL,
                                    lift_mm=float(params.get("lift_mm") or 0.0))
        try:
            old = read_json(sdir / "resolved.json").get("protocol_file")
        except Refusal:
            old = None
        proto = sdir / resolved["protocol_file"]
        proto_sha = write_replace(proto, fp.render_followup(plan, resolved))
        write_replace(sdir / "deck.txt", fp.deck_sheet(resolved, plan, root, operator_ok=proto_sha[:12],
                                                       main_values=main_values(params)))
        plan_sha = write_replace(sdir / "plan.json", plan)
        write_replace(sdir / "resolved.json", resolved)       # last: it names the files above
        if isinstance(old, str) and old != proto.name and re.fullmatch(r"followup_[\w.-]+\.py", old):
            (sdir / old).unlink(missing_ok=True)
        try:
            eng = read_json(sdir / "engine_check.json")
        except Refusal:
            eng = {}
        if (eng.get("protocol_file"), eng.get("protocol_sha256"), eng.get("plan_sha256")) != (proto.name, proto_sha,
                                                                                             plan_sha):
            for stale in ("engine_check.json", "engine_analysis.json"):
                (sdir / stale).unlink(missing_ok=True)
    t = resolved["tips"]
    racks = ", ".join(f"{r['tips']} in {r['slot']} from column {r['start_column']}" for r in t["racks"])
    _say(f"tag          {resolved['tag']}", f"protocol     {proto}",
         f"operator OK  {proto_sha[:12]} (dispatch --operator-ok, once check passes)",
         f"deck sheet   {sdir / 'deck.txt'}",
         f"tips         {t['mode']}: {racks}; clear {', '.join(t['remove_slots']) or 'no slot'}",
         f"next         python -m flexbench.followup check --dir {root}", evidence=resolved["evidence"])
    return resolved


def check(root) -> dict:
    """engine_record of the prepared protocol: engine.check as written and at lift 1.5 mm, the engine's
    tip wells against expected_picks, the analysis kept beside it as engine_analysis.json -> engine_check.json."""
    root = pathlib.Path(root)
    camp = load_campaign(root)
    sdir = step_dir(root, 1)
    with _locked(sdir):
        nope = None if (sdir / "resolved.json").exists() else unbuildable(root, camp)
        if nope:
            raise Refusal("decision_unbuildable", f"{nope[0].upper()}{nope[1:]}. {_NS}")
        res, tag = read_json(sdir / "resolved.json"), (read_json(sdir / "plan.json").get("followup") or {}).get("tag")
        proto = sdir / str(res.get("protocol_file"))
        if tag != res.get("tag") or not proto.is_file():
            raise Refusal("missing", f"step-01 holds no complete prepare (resolved.json tag {res.get('tag')}, "
                                     f"plan.json tag {tag}, {proto.name} {'present' if proto.is_file() else 'missing'}"
                                     f"): run prepare again. {_NS}")
        first = next((r for r in journal_read(sdir)[0] if r.get("event") == "upload_sent"), {})
        off = [f"{p.name} (sha256 {str(first[k])[:12]} then, {sha256_file(p)[:12]} now)" for p, k in (
            (proto, "protocol_sha256"), (sdir / "plan.json", "plan_sha256")) if first.get(k)
            and first[k] != sha256_file(p)]
        if off:                     # the engine record stays the one of the bytes that went to the robot
            raise Refusal("frozen", f"{' and '.join(off)} changed after this step's first upload: a step is frozen at "
                                    f"its first upload, so check keeps the engine record of those bytes. Put them "
                                    f"back, or {new_campaign(root, camp)}. {_NS}")
        rec = fp.engine_record(proto, sdir / "plan.json", analysis_out=sdir / "engine_analysis.json")
        if not rec.get("analysis_file"):
            (sdir / "engine_analysis.json").unlink(missing_ok=True)     # no analysis behind this record
        write_replace(sdir / "engine_check.json", rec)
    e, t = rec["engine"], rec["tips"]
    if "error" in e:
        lines = [f"engine     NOT ok: opentrons could not analyze {proto.name} ({e['error'][-300:]})"]
    else:
        lines = [f"engine     {'ok' if e['ok'] else 'NOT ok'}: {e['engine_commands']} commands, {e['engine_strokes']} "
                 f"strokes vs {e['twin_strokes']} in the twin, {e['n_groups']} groups, lift {e['lift_mm']} mm pass "
                 f"{not e['lift_diffs']}",
                 f"tip wells  {'ok' if t['ok'] else 'NOT ok'}: {len(t['engine'])} engine picks vs {len(t['expected'])} "
                 f"expected; {rec['pipetting_commands']} aspirate and dispense commands"]
    d = shlex.quote(str(root))
    nxt = (f"set the deck by {sdir / 'deck.txt'}, then python -m flexbench.followup_run upload --dir {d} --host "
           "<robot IP> --mode practice" if rec["ok"] else "fix what the record names, then prepare and check again")
    _say(*lines, f"record     {sdir / 'engine_check.json'}: {'OK' if rec['ok'] else 'NOT OK'}", f"next       {nxt}",
         evidence=res.get("evidence"))
    return rec


# ----------------------------------------------------------------------------- CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.followup", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    p = {name: sub.add_parser(name, help=text) for name, text in (
        ("fixture", "FIXTURE-labeled simulated reader counts of a plan, with their reader intake"),
        ("init", "a new campaign folder from the archived main plan and its reader intake"),
        ("decide", "one policy picks the one extra experiment; the record keeps why"),
        ("prepare", "resolve the follow-up: resolved.json, plan.json, protocol, deck.txt"),
        ("check", "Opentrons engine and tip-well check of the protocol: engine_check.json"))}
    p["fixture"].add_argument("--plan", type=pathlib.Path, required=True)
    p["fixture"].add_argument("--out", type=pathlib.Path, required=True)
    p["fixture"].add_argument("--seed", type=int, required=True)
    p["fixture"].add_argument("--fault-well", help="a missed compound stroke into this reference dose well")
    p["fixture"].add_argument("--cells-scale", type=float, default=1.0, help="cell amount relative to the plan")
    p["fixture"].add_argument("--run-id", help="the fixture run id, starting with FIXTURE-")
    for name in ("init", "decide", "prepare", "check"):
        p[name].add_argument("--dir", type=pathlib.Path, required=True, help="the campaign folder")
    p["init"].add_argument("--plan", type=pathlib.Path, required=True, help="the archived plan that actually ran")
    p["init"].add_argument("--intake", type=pathlib.Path, required=True, help="its reader intake, made with --plan")
    p["init"].add_argument("--purpose", choices=PURPOSES, required=True)
    p["init"].add_argument("--main-log", type=pathlib.Path, help="the main run's log from robot pull")
    who = p["decide"].add_mutually_exclusive_group()
    who.add_argument("--policy", choices=("baseline", "naive"), default="baseline")
    who.add_argument("--policy-cmd", help="an external policy: packet JSON on stdin, decision JSON on stdout")
    p["decide"].add_argument("--timeout", type=float, default=600.0)
    p["prepare"].add_argument("--tips", choices=_TIPS, default="fresh")
    p["prepare"].add_argument("--tip-start", help="with --tips operator: t50=A2:5,t200=C1:2,t1000=C3:2")
    p["prepare"].add_argument("--master-uL", dest="master_uL", type=float, help="master stock at hand (uL)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fixture":
            return 0 if make_fixture(a.plan, a.out, a.seed, a.fault_well, a.cells_scale, a.run_id)["complete"] else 1
        if a.cmd == "init":
            init(a.dir, a.plan, a.intake, a.purpose, a.main_log)
        elif a.cmd == "decide":
            return 0 if decide(a.dir, a.policy, a.policy_cmd, a.timeout)["buildable"] else 1
        elif a.cmd == "prepare":
            prepare(a.dir, a.tips, None if a.tip_start is None else _tip_start(a.tip_start), a.master_uL)
        else:
            return 0 if check(a.dir)["ok"] else 1
        return 0
    except Refusal as e:
        return refused(e)


if __name__ == "__main__":
    raise SystemExit(main())
