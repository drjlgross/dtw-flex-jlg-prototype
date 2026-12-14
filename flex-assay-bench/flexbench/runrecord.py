"""One run record for the twin and the robot, in the same form (schema flexbench.runrecord/1).

By Di Hu. The twin and the instrument each write 1 run record in the same form, joined by a step key
that is the same in both. This module makes those records and joins them.

A record is a JSON document:
- label: SIMULATED (the twin, the engine analysis), FAKE ROBOT (fakeflex.FakeFlex) or ROBOT. A FAKE ROBOT or
  SIMULATED record is never evidence of a hardware result.
- source and raw_files [{path, sha256, bytes, what}]: the raw files the record was made from. A record without raw
  files, or whose raw files changed since, does not count (counts False, with the reasons in not_counting_because).
- header: instrument identity (maker, model, robot_model, serial, name, robot_software, system_version, firmware,
  pipettes, gripper, modules: "unknown" where nothing was read), driver and twin (flexbench git describe, opentrons
  version), configuration (run-time parameters, labware offsets, mode), layout (deck slots), labware, tips and
  liquids (each with a lot field, "unknown" until someone fills it in), room (temperature, humidity), operator, and
  the pass criterion set before the run ({text, fixed_at, sha256}; the hash shows a later edit).
- steps: every command, timestamped, with its return code (rc 0 succeeded, the error code of a failed command, None
  when it did not finish) and a step key that is the same for the twin and the robot:
      "<group>:<ordinal>:<type>"
  group is the plan op id (gNNN: the simulator's params.group, the robot's "gNNN step: note" comment before the
  strokes), ordinal counts the liquid-handling commands of that group from 1, and type is pickUpTip, aspirate,
  dispense or dropTip. A twin mix counts as its aspirate and dispense pairs, as the engine sends a mix. Pauses are
  "pause:<n>" (a "[skip pauses]" comment is a pause too). Loads, homing, moves to the trash and recovery (fixit)
  commands have no key.
- traffic: the HTTP requests behind the record (a Toolbox session), or the simulator's event stream file.
- outcome: measured [{quantity, units, method, uncertainty, values, source_files}] for the robot (an independent
  measurement, such as a plate read), predicted (same form, the same units) for the twin.

Converters: from_sim (the twin), from_engine_analysis (opentrons analyze), from_robot_log (robot.pull_run's file or
the App's "Download run log"), from_toolbox_session (agent_tools.Toolbox's records folder). join() pairs the twin's
steps with the robot's by key and reports what does not match.
"""
from __future__ import annotations

import ast
import datetime as dt
import functools
import hashlib
import importlib.metadata
import json
import pathlib
import subprocess

from . import labware as L
from .followup_io import FAKE_MARK
from .ingest import GROUP_RE, _commands, read_plate_csv

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCHEMA = "flexbench.runrecord/1"
JOIN_SCHEMA = "flexbench.runrecord-join/1"
LABELS = ("SIMULATED", "FAKE ROBOT", "ROBOT")
TERMINAL = ("succeeded", "failed", "stopped")       # robot.TERMINAL
UNKNOWN = "unknown"
STROKES = {"pickUpTip": "pickUpTip", "aspirate": "aspirate", "dispense": "dispense", "dropTipInPlace": "dropTip",
           "dropTip": "dropTip"}
PAUSES = ("waitForResume", "pause")
SKIP_PAUSE = "[skip pauses] "
ND = 3                                  # decimals compared (uL, mm, uL/s), as engine.py


# ------------------------------------------------------------------ small helpers
def _now() -> str:
    """UTC now to the millisecond, as the tools' clock: a criterion fixed a moment before a record is made must not
    look later than it."""
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def _ts(x) -> float | None:
    if x in (None, ""):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    return dt.datetime.fromisoformat(str(x).replace("Z", "+00:00")).timestamp()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raw_file(path, what: str) -> dict:
    """A raw file entry: path, sha256, size and what it holds."""
    p = pathlib.Path(path)
    data = p.read_bytes()
    return {"path": str(p), "sha256": sha256_bytes(data), "bytes": len(data), "what": what}


@functools.lru_cache(maxsize=1)
def git_describe() -> str:
    """flexbench's commit, as `git describe --always --dirty --tags`; "unknown" outside a git checkout."""
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--tags"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else UNKNOWN


def opentrons_version() -> str:
    try:
        return importlib.metadata.version("opentrons")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def software(kind: str) -> dict:
    """driver or twin identity for the header."""
    if kind == "driver":
        return {"flexbench": git_describe(), "opentrons": opentrons_version(),
                "client": "flexbench.robot over the robot-server HTTP API (Opentrons-Version 3)"}
    return {"flexbench": git_describe(), "opentrons": opentrons_version(),
            "simulator": "flexbench.sim, nominal (no pipetting noise), the protocol's plan"}


def pass_criterion(text: str, fixed_at: str | None = None) -> dict:
    """The pass criterion, fixed before the run: text, when, and a hash of both (a later edit shows in check())."""
    fixed_at = fixed_at or _now()
    return {"text": text, "fixed_at": fixed_at, "sha256": _criterion_hash(text, fixed_at)}


def _criterion_hash(text: str, fixed_at: str) -> str:
    return sha256_bytes(json.dumps({"text": text, "fixed_at": fixed_at}, sort_keys=True).encode())


def outcome_entry(quantity: str, units: str, values: dict, method: str, uncertainty, source_files: list | None = None,
                  ) -> dict:
    return {"quantity": quantity, "units": units, "method": method, "uncertainty": uncertainty,
            "values": values, "source_files": source_files or []}


def measured_from_plate_csv(path, quantity: str, units: str, method: str, uncertainty) -> dict:
    """A measured outcome from a per-well plate table (ingest.read_plate_csv shapes), with the CSV as raw file."""
    return outcome_entry(quantity, units, read_plate_csv(pathlib.Path(path)), method, uncertainty,
                         [raw_file(path, "plate reading (CSV)")])


def attach_measured(record: dict, entry: dict) -> dict:
    """Add an independent measurement to a robot record (its source files join the raw files)."""
    record["outcome"]["measured"].append(entry)
    have = {r["path"] for r in record["raw_files"]}
    record["raw_files"] += [f for f in entry.get("source_files") or [] if f["path"] not in have]
    return check(record)


# ------------------------------------------------------------------ header parts
def instrument(health: dict | None = None, instruments: list | None = None, modules: list | None = None,
               planned_pipette: str | None = None) -> dict:
    """Instrument identity from GET /health, /instruments and /modules; "unknown" for every field not read."""
    h = health or {}
    model = h.get("robot_model")
    kind = {"OT-3 Standard": "Flex", "OT-2 Standard": "OT-2"}.get(model, UNKNOWN) if model else None
    out = {"maker": "Opentrons", "model": kind or ("Flex (as planned)" if planned_pipette else UNKNOWN),
           "robot_model": model or UNKNOWN, "serial": h.get("robot_serial") or UNKNOWN,
           "name": h.get("name") or UNKNOWN,
           "robot_software": h.get("api_version") or UNKNOWN, "system_version": h.get("system_version") or UNKNOWN,
           "firmware": h.get("fw_version") or UNKNOWN, "pipettes": UNKNOWN, "gripper": UNKNOWN,
           "modules": UNKNOWN if modules is None else [
               {k: m.get(k) for k in ("moduleModel", "serialNumber", "firmwareVersion", "hardwareRevision")}
               for m in modules]}
    if instruments is not None:
        pips = [{"mount": i.get("mount"), "name": i.get("instrumentName"), "model": i.get("instrumentModel"),
                 "serial": i.get("serialNumber"), "firmware": (i.get("firmwareVersion") or UNKNOWN)}
                for i in instruments if i.get("instrumentType") == "pipette"]
        grip = [i for i in instruments if i.get("instrumentType") == "gripper"]
        out["pipettes"] = pips
        out["gripper"] = {"model": grip[0].get("instrumentModel"), "serial": grip[0].get("serialNumber")} if grip \
            else "none attached"
    elif planned_pipette:
        out["pipettes"] = [{"mount": UNKNOWN, "name": planned_pipette, "model": "as planned", "serial": UNKNOWN}]
    return out


def read_constants(source: str) -> dict:
    """The top-level constants of a protocol's text, read as literals (the code is not run): metadata, requirements,
    PIPETTE, LABWARE, TIPRACKS, LIQUIDS, FLOW, OPS (from its json.loads text) and the like; {} if it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return {}
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name, val = node.targets[0].id, node.value
        try:
            if isinstance(val, ast.Call) and getattr(val.func, "attr", "") == "loads" and len(val.args) == 1:
                out[name] = json.loads(ast.literal_eval(val.args[0]))      # OPS = json.loads(r"""...""")
            else:
                out[name] = ast.literal_eval(val)
        except (ValueError, TypeError, SyntaxError):
            pass
    return out


def protocol_constants(protocol_file) -> dict:
    """read_constants of a flexbench protocol file; {} for no file or a file without LABWARE and TIPRACKS."""
    if not protocol_file:
        return {}
    try:
        k = read_constants(pathlib.Path(protocol_file).read_text())
    except (OSError, UnicodeDecodeError):
        return {}
    return k if {"LABWARE", "TIPRACKS"} <= set(k) else {}


def protocol_roles(protocol_file) -> tuple[dict, dict]:
    """(loadName, slot) -> role from a flexbench protocol's LABWARE and TIPRACKS, and role -> label; empty without."""
    k = protocol_constants(protocol_file)
    if not k:
        return {}, {}
    roles = {(ln, slot): r for r, (ln, slot, _label) in k["LABWARE"].items()}
    for row in k["TIPRACKS"]:                      # (family, loadName, slot), or lhproto's (loadName, slot)
        fam, ln, slot = row if len(row) == 3 else ("tips", *row)
        roles[(ln, slot)] = fam
    labels = {r: label for r, (_ln, _slot, label) in k["LABWARE"].items()}
    return roles, labels


@functools.lru_cache(maxsize=64)
def _depths(definition_uri: str) -> tuple:
    """Well depths of a maker labware definition ("opentrons/<loadName>/<version>"), from opentrons_shared_data."""
    try:
        ns, load_name, version = definition_uri.split("/")
        if ns != "opentrons":
            return ()
        from opentrons_shared_data.labware import load_definition
        wells = load_definition(load_name, int(version))["wells"]
    except Exception:            # not a maker definition, or the package is missing: heights stay unknown
        return ()
    return tuple((w, float(d["depth"])) for w, d in wells.items())


def _height(loc: dict, depth: float | None) -> float | None:
    """Height above the well bottom of an engine well location; None when the well's depth is not known."""
    off = float((loc.get("offset") or {}).get("z", 0.0))
    origin = loc.get("origin", "top")
    if origin == "bottom":
        return off
    if origin == "top" and depth is not None:
        return depth + off
    return None


# ------------------------------------------------------------------ steps
def _rc(status, error) -> int | None:
    if status == "succeeded":
        return 0
    if status == "failed":
        code = str((error or {}).get("errorCode") or "")
        return int(code) if code.isdigit() else 1
    return None


def _error(error) -> dict | None:
    if not error:
        return None
    return {k: error.get(k) for k in ("errorType", "errorCode", "detail", "isDefined")}


def _row(i: int, c: dict) -> dict:
    return {"i": i, "key": None, "type": None, "group": None, "ordinal": None, "commandType": c.get("commandType"),
            "status": c.get("status"), "rc": _rc(c.get("status"), c.get("error")), "error": _error(c.get("error")),
            "intent": c.get("intent"), "id": c.get("id"), "started_at": c.get("startedAt"),
            "completed_at": c.get("completedAt"), "t0_s": None, "t1_s": None, "labware": None, "well": None,
            "volume_uL": None, "flow_uL_s": None, "z_mm": None, "push_out_uL": None, "message": None}


def at_load(labware: list, cmds: list) -> list:
    """The labware list with each labware where it was loaded. A run's (or an analysis's) list gives where each one
    is now, so a labware the gripper moved would show at its last place; moved_to keeps that. Each labware is matched
    to its loadLabware command by the command's result (an engine analysis) or else by load order within its load
    name (a pulled run log has no command results)."""
    by_id, by_name = {}, {}
    for c in cmds or []:
        if c.get("commandType") != "loadLabware":
            continue
        p, res = c.get("params") or {}, c.get("result") or {}
        if res.get("labwareId"):
            by_id[res["labwareId"]] = p.get("location")
        else:
            by_name.setdefault(p.get("loadName"), []).append(p.get("location"))
    out = []
    for lw in labware or []:
        loc = by_id.get(lw.get("id"))
        if loc is None and by_name.get(lw.get("loadName")):
            loc = by_name[lw.get("loadName")].pop(0)
        if not isinstance(loc, dict) or loc == lw.get("location"):
            out.append(lw)
            continue
        now = lw.get("location")
        if isinstance(now, dict):
            now = now.get("slotName") or now
        out.append({**lw, "location": loc, "moved_to": now})
    return out


def steps_from_commands(cmds: list, labware: list, protocol_file=None, timed: bool = True) -> list[dict]:
    """Robot or engine commands as record steps. labware: the run's (or the analysis's) labware list, which names
    each labwareId; protocol_file (a flexbench protocol) turns names into the plan's roles (res12, plate96, t200)."""
    roles, _labels = protocol_roles(protocol_file)
    labware = at_load(labware, cmds)
    names, depth = {}, {}
    for lw in labware or []:
        slot = (lw.get("location") or {}).get("slotName")
        names[lw.get("id")] = roles.get((lw.get("loadName"), slot)) or f"{lw.get('loadName')}@{slot or '?'}"
        depth[lw.get("id")] = dict(_depths(str(lw.get("definitionUri") or "")))
    for c in cmds:               # labware loaded by a command whose result is kept (an engine analysis)
        res = c.get("result") or {}
        if c.get("commandType") == "loadLabware" and res.get("labwareId") and res["labwareId"] not in names:
            p = c.get("params") or {}
            slot = (p.get("location") or {}).get("slotName")
            names[res["labwareId"]] = roles.get((p.get("loadName"), slot)) or f"{p.get('loadName')}@{slot or '?'}"
            depth[res["labwareId"]] = {w: float(d["depth"]) for w, d in
                                       ((res.get("definition") or {}).get("wells") or {}).items()}
    starts = [_ts(c.get("startedAt")) for c in cmds if c.get("startedAt")]
    origin = min(starts) if starts and timed else None
    rows, group, ordinal, pauses = [], None, 0, 0
    for i, c in enumerate(cmds):
        t, p = c.get("commandType"), c.get("params") or {}
        row = _row(i, c)
        if origin is not None:
            a, b = _ts(c.get("startedAt")), _ts(c.get("completedAt"))
            row["t0_s"] = round(a - origin, 3) if a is not None else None
            row["t1_s"] = round(b - origin, 3) if b is not None else None
        if t == "comment":
            msg = str(p.get("message") or "")
            row["message"] = msg
            m = GROUP_RE.match(msg)
            if m:
                group, ordinal = m.group(1), 0
                row["group"] = group
            elif msg.startswith(SKIP_PAUSE):
                pauses += 1
                row.update(key=f"pause:{pauses}", type="pause", message=msg[len(SKIP_PAUSE):])
        elif t in PAUSES:
            pauses += 1
            row.update(key=f"pause:{pauses}", type="pause", message=p.get("message"))
        elif t in STROKES and c.get("intent") != "fixit":
            typ = STROKES[t]
            row["type"] = typ
            if group is not None:
                ordinal += 1
                row.update(key=f"{group}:{ordinal}:{typ}", group=group, ordinal=ordinal)
            lid = p.get("labwareId")
            if typ != "dropTip":
                row.update(labware=names.get(lid, lid), well=p.get("wellName"))
            if typ in ("aspirate", "dispense"):
                z = _height(p.get("wellLocation") or {}, (depth.get(lid) or {}).get(p.get("wellName")))
                row.update(volume_uL=_num(p.get("volume")), flow_uL_s=_num(p.get("flowRate")),
                           z_mm=None if z is None else round(z, ND))
                if typ == "dispense":
                    row["push_out_uL"] = _num(p.get("pushOut"))
        elif t in STROKES:       # a recovery (fixit) stroke: kept, no key
            row["type"] = STROKES[t]
        rows.append(row)
    return rows


def _num(x):
    return None if x is None else round(float(x), ND)


def steps_from_sim(events: list, lift_mm: float = 0.0) -> list[dict]:
    """The simulator's events as record steps (a mix expands into its aspirate and dispense pairs); every aspirate
    and dispense height raised by lift_mm, as the protocols' "Raise heights (mm)" parameter does."""
    rows, group, ordinal, pauses = [], None, 0, 0
    for e in events:
        t, p = e["commandType"], e["params"]
        t0, t1 = float(e["startedAt"]), float(e["completedAt"])
        if p.get("group") and p["group"] != group:
            group, ordinal = p["group"], 0
        if t == "mix":
            well = L.target_well(p["labware"], p["column"], p.get("off", 0))
            n = 2 * int(p["repetitions"])
            for j in range(n):
                ordinal += 1
                typ = "aspirate" if j % 2 == 0 else "dispense"
                row = _row(len(rows), {"commandType": typ, "status": e.get("status", "succeeded")})
                row.update(key=f"{group}:{ordinal}:{typ}", type=typ, group=group, ordinal=ordinal, mix=True,
                           labware=p["labware"], well=well, volume_uL=_num(p["volume"]),
                           t0_s=round(t0 + (t1 - t0) * j / n, 3), t1_s=round(t0 + (t1 - t0) * (j + 1) / n, 3),
                           id=e.get("id"))
                rows.append(row)
            continue
        row = _row(len(rows), {"commandType": t, "status": e.get("status", "succeeded"), "id": e.get("id")})
        row.update(t0_s=round(t0, 3), t1_s=round(t1, 3))
        if t == "waitForResume":
            pauses += 1
            row.update(key=f"pause:{pauses}", type="pause", message=p.get("message"))
        elif t in STROKES:
            typ = STROKES[t]
            ordinal += 1
            row.update(key=f"{group}:{ordinal}:{typ}", type=typ, group=group, ordinal=ordinal)
            if typ == "pickUpTip":
                row["labware"] = p.get("tipRack")
            elif typ in ("aspirate", "dispense"):
                row.update(labware=p["labware"], well=p["wellName"], volume_uL=_num(p["volume"]),
                           flow_uL_s=_num(p["flowRate"]), z_mm=_num(float(p["z"]) + lift_mm))
                if typ == "dispense":
                    row["push_out_uL"] = _num(p.get("pushOut") or 0.0)
        rows.append(row)
    return rows


# ------------------------------------------------------------------ records
def _record(label: str, source: dict, header: dict, steps: list, timing: str, raw_files: list,
            traffic=None) -> dict:
    if label not in LABELS:
        raise ValueError(f"label {label!r} is not one of {LABELS}")
    rec = {"schema": SCHEMA, "label": label, "created_at": _now(), "source": source, "raw_files": raw_files,
           "header": header, "timing": timing, "steps": steps, "traffic": traffic,
           "outcome": {"measured": [], "predicted": []},
           "evidence": {"ROBOT": "hardware run", "FAKE ROBOT": "fake robot: not a hardware run",
                        "SIMULATED": "simulation: not a hardware run"}[label]}
    return check(rec)


def _header(inst: dict, *, configuration: dict, layout: dict, labware: list, tips: list, liquids: list,
            operator: str | None, criterion: dict | None) -> dict:
    return {"instrument": inst, "driver": software("driver"), "twin": software("twin"),
            "configuration": configuration, "layout": layout, "labware": labware, "tips": tips, "liquids": liquids,
            "room": {"temperature_C": UNKNOWN, "humidity_pct": UNKNOWN}, "operator": operator or UNKNOWN,
            "pass_criterion": criterion}


def _loads_from_labware(labware: list, protocol_file=None) -> tuple[dict, list, list]:
    roles, labels = protocol_roles(protocol_file)
    layout, lws, tips = {}, [], []
    for lw in labware or []:
        slot = (lw.get("location") or {}).get("slotName")
        role = roles.get((lw.get("loadName"), slot))
        entry = {"role": role or UNKNOWN, "loadName": lw.get("loadName"), "slot": slot or UNKNOWN,
                 "definitionUri": lw.get("definitionUri"), "lot": UNKNOWN}
        if lw.get("moved_to"):
            entry["moved_to"] = lw["moved_to"]
        (tips if "tiprack" in str(lw.get("loadName")) else lws).append(entry)
        if slot:
            shown = f"tips {role}" if role and entry in tips else role
            layout[slot] = labels.get(role) or shown or lw.get("loadName")
    return layout, lws, tips


def _liquids_from_commands(cmds: list, labware: list, protocol_file=None) -> list:
    roles, _ = protocol_roles(protocol_file)
    names = {lw.get("id"): roles.get((lw.get("loadName"), (lw.get("location") or {}).get("slotName")))
             or lw.get("loadName") for lw in labware or []}
    out = []
    for c in cmds:
        if c.get("commandType") == "loadLiquid":
            p = c.get("params") or {}
            for well, vol in (p.get("volumeByWell") or {}).items():
                out.append({"labware": names.get(p.get("labwareId"), p.get("labwareId")), "well": well,
                            "liquid_id": p.get("liquidId"), "volume_uL": vol, "lot": UNKNOWN})
    return out


def _liquid_names(liquids: list, analysis_liquids: list) -> list:
    by_id = {x.get("id"): x.get("displayName") for x in analysis_liquids or []}
    for x in liquids:
        x["name"] = by_id.get(x.pop("liquid_id", None), UNKNOWN)
    return liquids


def from_engine_analysis(analysis, protocol_file=None) -> dict:
    """The engine's commands (opentrons analyze, or GET /protocols/<id>/analyses/<id>) as a SIMULATED record: the
    commands the robot would be sent, with no timing and no outcome."""
    raw = []
    if isinstance(analysis, (str, pathlib.Path)):
        raw = [raw_file(analysis, "engine analysis (opentrons analyze JSON)")]
        analysis = json.loads(pathlib.Path(analysis).read_text())
    cmds = analysis.get("commands") or []
    labware = at_load(analysis.get("labware") or [], cmds)
    layout, lws, tips = _loads_from_labware(labware, protocol_file)
    pips = analysis.get("pipettes") or []
    inst = instrument(planned_pipette=", ".join(f"{p.get('pipetteName')} on {p.get('mount')}" for p in pips) or None)
    header = _header(inst, configuration={"runtime_parameters": {p.get("variableName"): p.get("value") for p in
                                                                analysis.get("runTimeParameters") or []},
                                          "labware_offsets": [], "mode": None,
                                          "protocol_file": str(protocol_file) if protocol_file else None},
                     layout=layout, labware=lws, tips=tips,
                     liquids=_liquid_names(_liquids_from_commands(cmds, labware, protocol_file),
                                           analysis.get("liquids")),
                     operator=None, criterion=None)
    source = {"kind": "engine analysis", "by": f"opentrons analyze (opentrons {opentrons_version()})",
              "stand_in": analysis.get("flexbench_stand_in")}
    return _record("SIMULATED", source, header, steps_from_commands(cmds, labware, protocol_file, timed=False),
                   "none (engine analysis: no timing)", raw)


def from_sim(plan: dict, days=None, protocol_file=None, raw_dir=None, criterion: dict | None = None,
             operator: str | None = None, twin_file=None, lift_mm: float = 0.0) -> dict:
    """The twin's record of a plan: the nominal simulator's events as steps (timing model), and the predicted plate
    (volume in uL per well; for the dye run also the fraction of the dye stock). raw_dir: the event stream is written
    there as the record's raw file (without it the record does not count); twin_file: a twin replay JSON to list."""
    from .sim import Sim
    sim = Sim(plan, seed=0, nominal=True).run(days=days)
    raw = []
    if raw_dir is not None:
        raw_dir = pathlib.Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        stem = pathlib.Path(protocol_file).stem if protocol_file else f"{plan['assay']}_{plan['fmt']}"
        path = raw_dir / f"{stem}.sim_events.json"
        path.write_text(json.dumps({"label": "SIMULATED", "events": sim.events, "underflows": sim.underflows},
                                   indent=0) + "\n")
        raw.append(raw_file(path, "simulator event stream (SIMULATED)"))
    if twin_file is not None:
        raw.append(raw_file(twin_file, "twin replay JSON (SIMULATED)"))
    tips = [{"role": t["tips"], "loadName": t["load_name"], "slot": t["slot"], "lot": UNKNOWN}
            for t in plan.get("tip_racks") or []]
    k = protocol_constants(protocol_file)
    labware = [{"role": role, "loadName": ln, "slot": slot, "lot": UNKNOWN}
               for role, (ln, slot, _label) in (k.get("LABWARE") or {}).items()]
    layout = {lw["slot"]: (k["LABWARE"][lw["role"]][2] or lw["role"]) for lw in labware}
    layout.update({t["slot"]: f"tips {t['role']}" for t in tips})
    if not labware:              # no protocol file: the plan's own deck (role -> slot)
        layout = {slot: role for role, slot in (plan.get("deck") or {}).items()}
    named = {(role, well): name for role, well, name, _vol in k.get("LIQUIDS") or []}
    liquids = [{"labware": "res12", "well": w, "name": named.get(("res12", w), UNKNOWN), "volume_uL": v,
                "lot": UNKNOWN} for w, v in sorted((plan.get("reservoir_load_uL") or {}).items())]
    header = _header(instrument(planned_pipette=L.PIPETTES[plan["pipette"]]["load_name"]),
                     configuration={"runtime_parameters": {"mount": "left", "dry_run": False, "lift_mm": lift_mm},
                                    "labware_offsets": [], "mode": None, "days": days,
                                    "protocol_file": str(protocol_file) if protocol_file else None},
                     layout=layout, labware=labware, tips=tips, liquids=liquids, operator=operator, criterion=criterion)
    source = {"kind": "twin", "by": "flexbench.sim (nominal, planned loads)", "assay": plan["assay"],
              "fmt": plan["fmt"], "pipette": plan["pipette"], "underflows": sim.underflows}
    rec = _record("SIMULATED", source, header, steps_from_sim(sim.events, lift_mm), "timing model (SIMULATED)", raw)
    rec["outcome"]["predicted"] = predicted_plate(plan, sim)
    return check(rec)


def predicted_plate(plan: dict, sim) -> list[dict]:
    """The twin's predicted plate after the run: volume per well (uL) and, for the dye run, dye fraction of stock."""
    lw = plan.get("plate_lw")
    wells = {w: x for (name, w), x in sim.W.items() if name == lw and x.vol > 1e-9}
    out = [outcome_entry("well volume", "uL", {w: round(x.vol, 3) for w, x in sorted(wells.items())},
                         "simulator, nominal (no pipetting noise)", "none modelled (nominal)")]
    if plan["assay"] == "dye":
        out.append(outcome_entry("dye fraction of stock", "fraction of the dye stock",
                                 {w: round(x.s.get("dye", 0.0) / x.vol, 6) for w, x in sorted(wells.items())},
                                 "simulator, nominal (no pipetting noise)", "none modelled (nominal)"))
    return out


def from_robot_log(log, identity: dict | None = None, protocol_file=None, label: str | None = None,
                   operator: str | None = None, criterion: dict | None = None, mode: str | None = None,
                   traffic=None, extra_raw: list | None = None) -> dict:
    """A robot run (or a FakeFlex run) from its run log: robot.pull_run's file or the App's "Download run log"
    (both {data: run, commands: {data: [...]}}), as a path (the raw file) or an already-read document (then the record
    does not count unless extra_raw lists the files). identity: {"health": GET /health, "instruments": [...]}."""
    raw = list(extra_raw or [])
    if isinstance(log, (str, pathlib.Path)):
        raw.insert(0, raw_file(log, "robot run log (run summary and every command)"))
        log = json.loads(pathlib.Path(log).read_text())
    run = log.get("data") if isinstance(log.get("data"), dict) else {}
    cmds = _commands(log) or []
    health = (identity or {}).get("health") or {}
    if label is None:
        fake = health.get("name") == FAKE_MARK or str(run.get("id", "")).startswith("fake-")
        label = "FAKE ROBOT" if fake else "ROBOT"
    labware = at_load(run.get("labware") or [], cmds)
    layout, lws, tips = _loads_from_labware(labware, protocol_file)
    offsets = [{"definitionUri": o.get("definitionUri"), "location": o.get("locationSequence") or o.get("location"),
                "vector": o.get("vector")} for o in run.get("labwareOffsets") or []]
    header = _header(instrument(health or None, (identity or {}).get("instruments"), (identity or {}).get("modules")),
                     configuration={"runtime_parameters": {p.get("variableName"): p.get("value")
                                                           for p in run.get("runTimeParameters") or []},
                                    "labware_offsets": offsets, "mode": mode, "run_id": run.get("id"),
                                    "protocol_id": run.get("protocolId"),
                                    "protocol_file": str(protocol_file) if protocol_file else None},
                     layout=layout, labware=lws, tips=tips,
                     liquids=_liquid_names(_liquids_from_commands(cmds, labware, protocol_file), run.get("liquids")),
                     operator=operator, criterion=criterion)
    source = {"kind": "robot run log", "run_id": run.get("id"), "run_status": run.get("status"),
              "run_errors": run.get("errors") or [], "started_at": run.get("startedAt"),
              "completed_at": run.get("completedAt"), "pulled": log.get("pulled")}
    timing = "robot clock" if label == "ROBOT" else "fake clock (FAKE ROBOT: not a timing measurement)"
    return _record(label, source, header, steps_from_commands(cmds, labware, protocol_file), timing, raw, traffic)


def from_toolbox_session(records_dir, run_id: str | None = None) -> dict:
    """The record of a run started through agent_tools.Toolbox: the run log the Toolbox pulled (runs/<run_id>.json),
    the identity it read, the operator, mode and pass criterion of the go token that started it, and every tool call
    about that run with its HTTP traffic (calls.jsonl). run_id None: the session's last started run."""
    d = pathlib.Path(records_dir)
    calls = [json.loads(ln) for ln in (d / "calls.jsonl").read_text().splitlines() if ln.strip()] \
        if (d / "calls.jsonl").exists() else []
    starts = [c for c in calls if c.get("tool") == "flex_start" and (c.get("result") or {}).get("run_id")]
    if run_id is None:
        if not starts:
            raise ValueError(f"no run started in the session at {d}")
        run_id = starts[-1]["result"]["run_id"]
    log = d / "runs" / f"{run_id}.json"
    if not log.exists():
        raise FileNotFoundError(f"{log}: the run log was not pulled (run_record_get pulls it)")
    session = json.loads((d / "session.json").read_text()) if (d / "session.json").exists() else {}
    start = next((c for c in reversed(starts) if c["result"]["run_id"] == run_id), None)
    res = (start or {}).get("result") or {}
    token = res.get("token") or {}
    # the traffic of this run: from the upload of its protocol (or its start) to the next start
    first = next((c["seq"] for c in calls if c.get("tool") == "flex_upload" and c.get("ok")
                  and (c.get("result") or {}).get("sha256") == res.get("sha256")), (start or {}).get("seq", 0))
    after = next((c["seq"] for c in starts if c["seq"] > (start or {}).get("seq", 0)), None)
    mine = [c for c in calls if c.get("seq", 0) >= first and (after is None or c["seq"] < after)]
    snap = d / "runs" / f"{run_id}.traffic.json"
    snap.write_text(json.dumps({"run_id": run_id, "session": session.get("session"), "calls": [
        {k: c.get(k) for k in ("seq", "at", "tool", "args", "ok", "rc", "code", "label", "ms", "traffic")}
        for c in mine]}, indent=1) + "\n")
    traffic = [{"seq": c.get("seq"), "at": c.get("at"), "tool": c.get("tool"), "rc": c.get("rc"),
                "requests": c.get("traffic") or []} for c in mine]
    staged = res.get("protocol_file")
    rec = from_robot_log(log, identity=session.get("identity"),
                         protocol_file=staged if staged and pathlib.Path(staged).exists() else None,
                         operator=token.get("operator"), criterion=token.get("pass_criterion"), mode=res.get("mode"),
                         traffic=traffic, extra_raw=[raw_file(snap, "tool calls about this run, with their HTTP "
                                                                    "traffic (Toolbox session)")])
    # the token was fixed on this computer's clock: compare it with this computer's time of the start, not the
    # robot's own clock, which may run behind
    rec["source"]["start_sent_at"] = (start or {}).get("at")
    return check(rec)


# ------------------------------------------------------------------ check, save, join
def check(record: dict) -> dict:
    """Recompute counts: raw files present and unchanged, and a pass criterion fixed before the run started (for a
    tool session, before the start was sent, on the same computer's clock; else the run's own start time)."""
    why, src = [], record.get("source") or {}
    if not record.get("raw_files"):
        why.append("no raw files")
    for f in record.get("raw_files") or []:
        p = pathlib.Path(f["path"])
        if not p.exists():
            why.append(f"raw file missing: {p}")
        elif sha256_bytes(p.read_bytes()) != f["sha256"]:
            why.append(f"raw file changed since the record was made: {p}")
    crit = (record.get("header") or {}).get("pass_criterion")
    if not crit:
        why.append("no pass criterion set before the run")
    else:
        if _criterion_hash(crit.get("text", ""), crit.get("fixed_at", "")) != crit.get("sha256"):
            why.append("pass criterion edited after it was fixed (hash mismatch)")
        began = _ts(src.get("start_sent_at")) or _ts(src.get("started_at")) or _ts(record.get("created_at"))
        fixed = _ts(crit.get("fixed_at"))
        if began is not None and fixed is not None and fixed > began:
            why.append("pass criterion fixed after the run started")
    if src.get("kind") == "robot run log" and src.get("run_status") not in TERMINAL:
        why.append(f"the run had not ended when its log was pulled (status {src.get('run_status')})")
    record["counts"] = not why
    record["not_counting_because"] = why
    return record


def save(record: dict, path) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(record, indent=1) + "\n")
    part.replace(path)
    return path


FIELDS = ("type", "labware", "well", "volume_uL", "flow_uL_s", "z_mm", "push_out_uL")


def join(twin: dict, robot: dict) -> dict:
    """Pair the twin's keyed steps with the robot's by step key. A pair differs when type, labware, well, volume,
    flow rate, height or push-out differ where both sides know them, or when the robot's step did not succeed.
    Steps on one side only are listed, as are keys that appear twice. Durations are compared only on the robot's
    own clock (a ROBOT record)."""
    def keyed(rec):
        out, dup = {}, []
        for s in rec.get("steps") or []:
            if s.get("key"):
                if s["key"] in out:
                    dup.append(s["key"])
                out.setdefault(s["key"], s)
        return out, dup

    tw, tdup = keyed(twin)
    rb, rdup = keyed(robot)
    timed = robot.get("label") == "ROBOT" and str(twin.get("timing", "")).startswith("timing model")
    pairs, diffs, seconds = 0, [], []
    for key, t in tw.items():
        r = rb.get(key)
        if r is None:
            continue
        pairs += 1
        d = {}
        for f in FIELDS:
            a, b = t.get(f), r.get(f)
            if a is None or b is None:
                continue         # one side does not know it (a twin mix keeps no flow or height, nor a tip's well)
            if a != b and not (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 10 ** -ND):
                d[f] = {"twin": a, "robot": b}
        if r.get("status") != "succeeded":
            d["status"] = {"twin": t.get("status"), "robot": r.get("status"), "error": r.get("error")}
        if d:
            diffs.append({"key": key, **d})
        if timed and None not in (t.get("t0_s"), t.get("t1_s"), r.get("t0_s"), r.get("t1_s")):
            seconds.append({"key": key, "twin_s": round(t["t1_s"] - t["t0_s"], 3),
                            "robot_s": round(r["t1_s"] - r["t0_s"], 3)})
    twin_only = [k for k in tw if k not in rb]
    robot_only = [k for k in rb if k not in tw]
    return {"schema": JOIN_SCHEMA, "twin": {"label": twin.get("label"), "source": twin.get("source", {}).get("kind")},
            "robot": {"label": robot.get("label"), "run_id": robot.get("source", {}).get("run_id")},
            "twin_steps": len(tw), "robot_steps": len(rb), "pairs": pairs, "diffs": diffs, "twin_only": twin_only,
            "robot_only": robot_only, "duplicates": sorted(set(tdup + rdup)), "seconds": seconds,
            "ok": not diffs and not twin_only and not robot_only and not tdup and not rdup}
