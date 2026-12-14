"""The Opentrons engine's commands for each protocol, lined up with what the digital twin replays.

`opentrons analyze` runs a protocol file through the opentrons package's protocol engine, the
engine the Flex itself runs, and lists the commands the robot would carry out. check() lines those
commands up with the simulator events the twin replays, stroke for stroke:
- every tip pickup (which tip rack) and every tip drop;
- every aspirate and dispense: labware, well, volume, flow rate, height above the well bottom
  (from the labware definition the engine loaded) and, for dispenses, push-out;
- every mix: well, volume and number of cycles;
- every pause, with its full text;
- the order of the "gNNN step" comments the run log is split on.
It runs each protocol a second time with "Raise heights (mm)" set (LIFT_CHECK_MM) and checks that
every aspirate and dispense height rises by exactly that much. It also passes the engine's
commands, shaped like the run log the App downloads, through ingest.parse_run_log.

What this shows: the twin replays the commands the robot will be sent. What it does not show: how
the liquid behaves, or where the labware really sits on the deck (Labware Position Check). The
dyed-water run checks those.
"""
from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys
import tempfile

from . import ingest, protocols
from . import labware as L
from .design import Config, build
from .sim import Sim

LIFT_CHECK_MM = 1.5
ND = 3   # decimals compared (volumes in uL, heights in mm, flow rates in uL/s)


def analyze(path, rtp: dict | None = None, timeout: float = 600.0, sandbox_dir=None) -> dict:
    """`opentrons analyze` on one protocol file (run-time parameter values in rtp); raises on any error. With
    sandbox_dir, the child runs in flexbench.sandbox (no network, writes only in sandbox_dir, no keys in its
    environment); RuntimeError if this computer has no sandbox."""
    path = pathlib.Path(path)
    with tempfile.TemporaryDirectory() as td:
        out = pathlib.Path(sandbox_dir if sandbox_dir is not None else td) / "analysis.json"
        cmd = [sys.executable, "-m", "opentrons.cli", "analyze", "--json-output", str(out)]
        if rtp:
            cmd += ["--rtp-values", json.dumps(rtp)]
        cmd, kw = cmd + [str(path)], {}
        if sandbox_dir is not None:
            from . import sandbox
            cmd = sandbox.wrap(cmd, sandbox_dir)
            if cmd is None:
                raise RuntimeError("no sandbox on this computer (sandbox-exec or bwrap) to run protocol code in")
            kw = {"env": sandbox.child_env(sandbox_dir), "cwd": str(sandbox_dir)}
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError(f"opentrons analyze failed on {path.name}: {(r.stderr or r.stdout)[-800:]}")
        a = json.loads(out.read_text())
    if a.get("result") != "ok" or a.get("errors"):
        raise RuntimeError(f"opentrons analyze on {path.name}: result {a.get('result')}, errors {a.get('errors')}")
    return a


def protocol_constants(path) -> dict:
    """LABWARE and TIPRACKS of a rendered protocol, read as literals (the file is not run)."""
    out = {}
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id in ("LABWARE", "TIPRACKS"):
            out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = {"LABWARE", "TIPRACKS"} - set(out)
    if missing:
        raise ValueError(f"{pathlib.Path(path).name}: no {', '.join(sorted(missing))}: not a flexbench protocol")
    return out


def _height(depths: dict, well: str, loc: dict) -> float:
    """Height above the well bottom of an engine well location."""
    off = float((loc.get("offset") or {}).get("z", 0.0))
    origin = loc.get("origin", "top")
    if origin == "bottom":
        return off
    if origin == "top":
        return depths[well] + off
    raise ValueError(f"well location origin {origin!r} is not handled")


def engine_strokes(analysis: dict, path) -> tuple[list[tuple], list[str]]:
    """The engine's commands as strokes in the twin's terms, and the group ids of its step comments in order.
    Labware is named by the protocol's own roles (res12, plate96, ...) and tip racks by tip family."""
    k = protocol_constants(path)
    role = {(ln, slot): r for r, (ln, slot, _label) in k["LABWARE"].items()}
    role.update({(ln, slot): fam for fam, ln, slot in k["TIPRACKS"]})
    names, depths = {}, {}
    strokes, groups = [], []
    for c in analysis["commands"]:
        t, p, res = c["commandType"], c.get("params") or {}, c.get("result") or {}
        if t == "loadLabware":
            lid = res.get("labwareId")
            names[lid] = role.get((p.get("loadName"), (p.get("location") or {}).get("slotName")), "?" + str(p.get("loadName")))
            depths[lid] = {w: d["depth"] for w, d in ((res.get("definition") or {}).get("wells") or {}).items()}
        elif t == "pickUpTip":
            strokes.append(("pickUpTip", names.get(p.get("labwareId"), "?")))
        elif t in ("aspirate", "dispense"):
            lid, well = p.get("labwareId"), p.get("wellName")
            s = (t, names.get(lid, "?"), well, round(float(p["volume"]), ND), round(float(p["flowRate"]), ND),
                 round(_height(depths[lid], well, p.get("wellLocation") or {}), ND))
            strokes.append(s + ((round(float(p.get("pushOut") or 0.0), ND),) if t == "dispense" else ()))
        elif t == "dropTipInPlace":
            strokes.append(("dropTip",))
        elif t == "waitForResume":
            strokes.append(("pause", p.get("message", "")))
        elif t == "comment":
            m = ingest.GROUP_RE.match(p.get("message", ""))
            if m:
                groups.append(m.group(1))
    return strokes, groups


def twin_strokes(events: list[dict], lift: float = 0.0) -> tuple[list[tuple], list[str]]:
    """The simulator's events (what the twin replays) as strokes, with every aspirate and dispense
    height raised by lift; and the group ids in the order the groups start."""
    strokes, groups = [], []
    for e in events:
        t, p = e["commandType"], e["params"]
        if p.get("group") and p["group"] not in groups:
            groups.append(p["group"])
        if t == "pickUpTip":
            strokes.append(("pickUpTip", p["tipRack"]))
        elif t in ("aspirate", "dispense"):
            s = (t, p["labware"], p["wellName"], round(float(p["volume"]), ND), round(float(p["flowRate"]), ND),
                 round(float(p["z"]) + lift, ND))
            strokes.append(s + ((round(float(p.get("pushOut") or 0.0), ND),) if t == "dispense" else ()))
        elif t == "mix":
            well = L.target_well(p["labware"], p["column"], p.get("off", 0))
            for _ in range(int(p["repetitions"])):
                strokes.append(("mix aspirate", p["labware"], well, round(float(p["volume"]), ND)))
                strokes.append(("mix dispense", p["labware"], well, round(float(p["volume"]), ND)))
        elif t == "dropTipInPlace":
            strokes.append(("dropTip",))
        elif t == "waitForResume":
            strokes.append(("pause", p.get("message", "")))
        else:
            strokes.append(("unknown", t))
    return strokes, groups


def _same(e: tuple | None, t: tuple | None) -> bool:
    if e is None or t is None:
        return False
    if t[0].startswith("mix "):   # the twin keeps a mix's well, volume and cycles, not its height or flow
        return e[0] == t[0][4:] and tuple(e[1:4]) == tuple(t[1:4])
    return tuple(e) == tuple(t)


def compare(engine: list[tuple], twin: list[tuple], limit: int = 20) -> list[dict]:
    """Strokes that differ, in order (at most limit): index, engine stroke, twin stroke (None: missing)."""
    out = []
    for i in range(max(len(engine), len(twin))):
        e = engine[i] if i < len(engine) else None
        t = twin[i] if i < len(twin) else None
        if not _same(e, t):
            out.append({"index": i, "engine": e, "twin": t})
            if len(out) >= limit:
                break
    return out


def as_run_log(analysis: dict, run_id: str = "engine-analysis") -> dict:
    """The engine's commands in the shape the App's "Download run log" saves (GET /runs/<id> plus the
    command list); command summaries carry no result, as the robot server's do."""
    cmds = [{k: v for k, v in c.items() if k != "result"} for c in analysis["commands"]]
    run = {"id": run_id, "status": "succeeded", "labware": analysis.get("labware") or [],
           "pipettes": analysis.get("pipettes") or [], "runTimeParameters": analysis.get("runTimeParameters") or []}
    return {"data": run, "links": {}, "commands": {"data": cmds, "meta": {"cursor": 0, "totalLength": len(cmds)}}}


def lift_for(path, want: float) -> float:
    """The raise to check a file with: want, or the largest raise the file offers below it (its
    LIFT_CHOICES_MM); 0.0 when the file offers none, so the raised-height check is skipped."""
    for node in ast.parse(pathlib.Path(path).read_text()).body:
        if (isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "LIFT_CHOICES_MM" for t in node.targets)):
            offered = [float(c) for c in ast.literal_eval(node.value) if 0 < float(c) <= want]
            return max(offered) if offered else 0.0
    return want


def check(path, plan: dict, days=None, lift_mm: float = LIFT_CHECK_MM) -> dict:
    """One protocol file against the twin's events for the same plan (and days). ok is True only if
    every stroke, the step order, the raised heights and the run-log split all agree. The heights are
    raised by lift_mm, or by the largest raise the file offers if that is less (lift_for)."""
    path = pathlib.Path(path)
    lift_mm = lift_for(path, lift_mm) if lift_mm else 0.0
    events = Sim(plan, seed=0, nominal=True, infinite=True).run(days=days).events
    a = analyze(path)
    eng, eng_groups = engine_strokes(a, path)
    tw, tw_groups = twin_strokes(events)
    diffs = compare(eng, tw)
    with tempfile.TemporaryDirectory() as td:
        log_path = pathlib.Path(td) / "run_log.json"
        log_path.write_text(json.dumps(as_run_log(a, path.stem)))
        parsed = ingest.parse_run_log(log_path)
    want = {op["step"] for op in plan["ops"]
            if op["op"] == "group" and (days is None or op.get("day", 1) in days)}
    row = {"protocol": path.name, "engine_commands": len(a["commands"]), "engine_strokes": len(eng),
           "twin_strokes": len(tw), "diffs": diffs, "groups_match": eng_groups == tw_groups,
           "n_groups": len(eng_groups), "ingest_steps": sorted(parsed["per_step"]),
           "ingest_ok": set(parsed["per_step"]) == want and not parsed["failed"],
           "lift_mm": lift_mm or None, "lift_diffs": []}
    if lift_mm:
        eng2, _ = engine_strokes(analyze(path, rtp={"lift_mm": lift_mm}), path)
        row["lift_diffs"] = compare(eng2, twin_strokes(events, lift=lift_mm)[0])
    row["ok"] = not diffs and row["groups_match"] and row["ingest_ok"] and not row["lift_diffs"]
    return row


def check_all(proto_dir, specs=protocols.SPECS, lift_mm: float = LIFT_CHECK_MM, only: str | None = None) -> list[dict]:
    """check() on every protocol file protocols.render_all writes, against the current plans."""
    rows, plans = [], {}
    for assay, fmt, pip, days, part, extra in specs:
        name = protocols.file_name(assay, fmt, pip, part)
        if only and only not in name:
            continue
        key = (assay, fmt, pip, tuple(sorted(extra.items())))
        if key not in plans:
            plans[key] = build(Config(assay=assay, fmt=fmt, pipette=pip, **extra))
        rows.append(check(pathlib.Path(proto_dir) / name, plans[key], days=days, lift_mm=lift_mm))
    return rows
