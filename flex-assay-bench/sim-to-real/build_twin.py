#!/usr/bin/env python3
"""Data for the sim-to-real twin page (index.html beside this file).

For each workflow of the six-workflow plan: the published plan's simulation, the engine's
simulation of the file that ran (with that run's own settings), and the Flex's command log,
step by step. Run it with this repo's environment (opentrons 10.1.0), from a full clone:

    python sim-to-real/build_twin.py --runs RUNS --files FILES [--alignment ALIGNMENT]

RUNS       one JSON per run, named <run id>.json, as saved from the Flex's HTTP API: the run
           record ("data"), its commands ("commands") and its protocol record ("protocol");
           plus videos/<run id>/video.json with the deck camera's start ("started_utc"), if filmed
FILES      the protocol files that ran; variants under twin-profiles/<name>/ are tried too
ALIGNMENT  GoPro offsets per run ({"stages": [...]}), optional

The plan side is read from git at PLAN_COMMIT. Writes twin-data.json beside this file (one
record per line). Reads local files only; never contacts the robot.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from opentrons_shared_data.deck import load as load_deck
from opentrons_shared_data.labware import load_definition

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PLAN_COMMIT = "46d226a"  # the published six-workflow plan the runs are compared against
PLAN_BUILD = "operator-plan/roadmap/simulation/build.py"
PLAN_PROTOCOLS = "operator-plan/roadmap/protocols"
ENGINE = f"Opentrons {version('opentrons')}"
LOCAL = timezone(timedelta(hours=-8))  # clock times on the page are the robot's local time, UTC-8
EVID = SRC = ALIGN = CACHE = None  # set from the command line in main()

WORKFLOWS = [  # id, label
    ("ip1", "IP-One"), ("camp_gs", "cAMP Gs"), ("camp_gi", "cAMP Gi"), ("barr", "Beta-arrestin"),
    ("plasma", "Plasma stability"), ("gastric", "Gastric stability"), ("intestinal", "Intestinal stability"),
]
RUNS = [  # workflow, run id prefix, variant (what changed in this run)
    ("ip1", "2f0f0b02", "v1: push-out on every mix stroke"),
    ("ip1", "735c63fc", "v2: one mixing height"),
    ("ip1", "3f61cc46", "v2: one mixing height"),
    ("ip1", "408913ac", "B2 dispense at 0.5 mm, fresh tips"),
    ("ip1", "d1d7e4f9", "v2: one mixing height"),
    ("camp_gs", "f1dc06db", "IP-One heights"),
    ("barr", "7efb8250", "day 1"),
    ("barr", "7b869944", "day 2"),
    ("plasma", "d64800ed", "1-minute sampling"),
]
SIM_ONLY = [  # workflow, corrected file, settings to change from the plasma run, variant
    ("gastric", "stability_corning_fixed_z.py", {"matrix": "Gastric"}, "corrected file, not run"),
    ("intestinal", "stability_corning_fixed_z.py", {"matrix": "Intestinal"}, "corrected file, not run"),
]
PLAN_OF = {"ip1": "ip1", "camp_gs": "camp_gs", "camp_gi": "camp_gi", "plasma": "plasma",
           "gastric": "gastric", "intestinal": "intestinal"}
TIMED = ("aspirate", "dispense", "pickUpTip", "dropTip", "moveToAddressableAreaForDropTip", "dropTipInPlace", "home")
HOME_POS = [470.0, 400.0, 230.0]

DECK = load_deck("ot3_standard", 5)
CUT = {c["id"]: c["position"] for c in DECK["locations"]["cutouts"]}
AREAS = {a["id"]: a for a in DECK["locations"]["addressableAreas"]}


def slot_origin(slot: str) -> list[float]:
    col = slot[1] if slot[1] in "123" else "3"
    base, off = CUT[f"cutout{slot[0]}{col}"], AREAS[slot]["offsetFromCutoutFixture"]
    return [base[i] + off[i] for i in range(3)]


DEFS: dict[str, dict] = {}
WELLS: dict[str, dict] = {}


def definition(uri: str) -> dict:
    if uri not in DEFS:
        _, name, ver = uri.split("/")
        d = load_definition(name, int(ver))
        p, dims, cor = d["parameters"], d["dimensions"], d["cornerOffsetFromSlot"]
        center8 = "centerMultichannelOnWells" in (p.get("quirks") or [])
        kind = "tiprack" if p.get("isTiprack") else "reservoir" if center8 else "plate"
        rows, table = [], {}
        for col in d["ordering"]:
            for w in col:
                g = d["wells"][w]
                a = g.get("diameter") or g.get("xDimension")
                b = g.get("diameter") or g.get("yDimension")
                rows.append([w, round(g["x"], 3), round(g["y"], 3), round(g["z"], 3), round(g["depth"], 3),
                             g["shape"][0], round(a, 3), round(b, 3), g.get("totalLiquidVolume")])
                table[w] = g
        DEFS[uri] = {"name": d["metadata"]["displayName"], "kind": kind, "center8": center8,
                     "dims": [dims["xDimension"], dims["yDimension"], dims["zDimension"]],
                     "corner": [cor["x"], cor["y"], cor["z"]], "tipLength": p.get("tipLength"),
                     "volume": max((g.get("totalLiquidVolume") or 0) for g in d["wells"].values()), "wells": rows}
        WELLS[uri] = table
    return DEFS[uri]


def place(uri, slot, well, loc, offset):
    """Tip-end position of channel A and the height above the well bottom."""
    d, g, o = definition(uri), WELLS[uri][well], slot_origin(slot)
    bottom = [o[0] + d["corner"][0] + g["x"], o[1] + d["corner"][1] + g["y"], o[2] + d["corner"][2] + g["z"]]
    origin = (loc or {}).get("origin", "top")
    off = (loc or {}).get("offset") or {}
    rise = {"bottom": 0.0, "center": g["depth"] / 2}.get(origin, g["depth"]) + off.get("z", 0.0)
    pos = [bottom[0] + off.get("x", 0.0), bottom[1] + off.get("y", 0.0) + (31.5 if d["center8"] else 0.0),
           bottom[2] + rise]
    pos = [round(pos[i] + offset[i], 2) for i in range(3)]
    return pos, (round(rise, 2) if origin in ("bottom", "top", "center") else None)


def clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def analyze(path: Path, values: dict) -> dict:
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    key = hashlib.sha256((sha + json.dumps(values, sort_keys=True)).encode()).hexdigest()[:12]
    out = CACHE / "analyses" / f"{path.stem}-{key}.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, "-I", "-m", "opentrons.cli", "analyze", "--json-output", str(out),
                            "--rtp-values", json.dumps(values), str(path)],
                           capture_output=True, text=True, env=clean_env(), timeout=600)
        if r.returncode or not out.exists():
            raise SystemExit(f"analysis failed: {path.name} {values}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    a = json.loads(out.read_text())
    if a.get("errors"):
        raise SystemExit(f"analysis errors: {path.name} {values}: {a['errors'][:2]}")
    a["_sha256"] = sha
    return a


def rounded(v):
    if isinstance(v, float):
        return round(v, 4)
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rounded(x) for x in v]
    return v


def norm(cmd: dict, lw: dict, liq: dict) -> str:
    out = {}
    for k, v in (cmd.get("params") or {}).items():
        if k == "labwareId":
            out["slot"] = lw.get(v, {}).get("slot", "?")
        elif k == "liquidId":
            out["liquid"] = liq.get(v, {}).get("name", "?")
        elif k in ("pipetteId", "key", "task_ids", "task_id", "taskIds", "taskId"):
            continue  # ids the engine draws at random on each run
        else:
            out[k] = v
    return cmd["commandType"] + json.dumps(rounded(out), sort_keys=True)


def labware_map(items: list[dict]) -> dict:
    return {l["id"]: {"slot": (l.get("location") or {}).get("slotName"), "uri": l["definitionUri"],
                      "label": l.get("displayName")} for l in items}


def liquid_map(items: list[dict]) -> dict:
    return {q["id"]: {"name": q.get("displayName"), "color": q.get("displayColor"),
                      "dye": 1 if "dye" in (q.get("displayName") or "").lower() else 0} for q in items}


def steps_from(cmds: list[dict], lw: dict, liq: dict, offsets: dict) -> list[dict]:
    """One row per engine command with what the twin needs to draw and compare it."""
    out = []
    for c in cmds:
        t, p = c["commandType"], c.get("params") or {}
        s = {"o": t}
        if "labwareId" in p and p["labwareId"] in lw:
            info = lw[p["labwareId"]]
            s["s"] = info["slot"]
            if "wellName" in p:
                s["w"] = p["wellName"]
                s["x"], h = place(info["uri"], info["slot"], p["wellName"], p.get("wellLocation"),
                                  offsets.get(info["slot"], [0.0, 0.0, 0.0]))
                if h is not None and t in ("aspirate", "dispense"):
                    s["h"] = h
        for src, dst in (("volume", "v"), ("flowRate", "f"), ("pushOut", "p"), ("message", "msg")):
            if p.get(src) is not None:
                s[dst] = round(p[src], 3) if isinstance(p[src], float) else p[src]
        if t == "loadLiquid":
            s["liq"] = liq.get(p.get("liquidId"), {}).get("name")
            s["lv"] = p.get("volumeByWell")
        if t == "loadLabware":
            s["s"] = (p.get("location") or {}).get("slotName")
        if t == "home":
            s["x"] = HOME_POS
        if t == "moveToAddressableAreaForDropTip":
            a = p.get("addressableAreaName", "")
            o = slot_origin("A3") if a.endswith("A3") else HOME_POS
            s["x"] = [round(o[0] + 100, 1), round(o[1] + 43, 1), 140.0]
        out.append(s)
    return out


def t_utc(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def clock(dt: datetime) -> str:
    return dt.astimezone(LOCAL).strftime("%-I:%M %p")


def git_show(rel: str) -> bytes:
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{PLAN_COMMIT}:{rel}"], capture_output=True, timeout=60)
    if r.returncode:
        raise SystemExit(f"cannot read {rel} at {PLAN_COMMIT} (in a shallow clone, run git fetch --unshallow)\n"
                         + r.stderr.decode(errors="replace")[-500:])
    return r.stdout


def plan_file(name: str) -> Path:
    """A plan protocol as published at PLAN_COMMIT, written out for the engine to analyze."""
    out = CACHE / f"plan-{PLAN_COMMIT}" / name
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(git_show(f"{PLAN_PROTOCOLS}/{name}"))
    return out


def plan_profiles() -> dict:
    text = git_show(PLAN_BUILD).decode()
    files = dict(re.findall(r'^(IP1|GPCR|STABILITY) = "([^"]+)"', text, re.M))
    out = {}
    for pid, label, var, params in re.findall(r'\("(\w+)", "([^"]+)", (IP1|GPCR|STABILITY), (\{[^}]*\})\)', text):
        out[pid] = {"file": files[var], "params": ast.literal_eval(params)}
    return out


def stats(steps: list[dict], labware: list[dict]) -> dict:
    groups = defaultdict(list)
    for s in steps:
        if s["o"] in ("aspirate", "dispense") and s.get("h") is not None:
            groups[f'{s["o"]} {s["s"]}'].append(s["h"])
    disp = [s for s in steps if s["o"] == "dispense"]
    # a mixing stroke = an aspirate and the next dispense in the same well; strokes in a row form one mix
    seq = [s for s in steps if s["o"] in ("aspirate", "dispense")]
    strokes, well, count, i = [], None, 0, 0
    while i < len(seq) - 1:
        a, b = seq[i], seq[i + 1]
        here = (a.get("s"), a.get("w"))
        if a["o"] == "aspirate" and b["o"] == "dispense" and here == (b.get("s"), b.get("w")):
            if here == well:
                count += 1
            else:
                if count >= 2:
                    strokes.append(count)
                well, count = here, 1
            i += 2
        else:
            if count >= 2:
                strokes.append(count)
            well, count = None, 0
            i += 1
    if count >= 2:
        strokes.append(count)
    return {"shallow": sorted({l["uri"].split("/")[1] for l in labware if l["slot"] in ("B2", "C2")}),
            "heights": {k: round(statistics.median(v), 2) for k, v in sorted(groups.items())},
            "dispenses": len(disp), "pushed": sum(1 for s in disp if (s.get("p") or 0) > 0),
            # dispenses inside a mix (same well before and after) that still push air out
            "pushed_mix": sum(1 for i, s in enumerate(steps) if s["o"] == "dispense" and (s.get("p") or 0) > 0
                              and 0 < i < len(steps) - 1 and steps[i - 1]["o"] == "aspirate"
                              and steps[i + 1]["o"] == "aspirate"
                              and (steps[i - 1].get("s"), steps[i - 1].get("w")) == (s.get("s"), s.get("w"))
                              and (steps[i + 1].get("s"), steps[i + 1].get("w")) == (s.get("s"), s.get("w"))),
            "mix_strokes": int(statistics.median(strokes)) if strokes else 0,
            "tips": sum(1 for s in steps if s["o"] == "pickUpTip"),
            "pipetting": sum(1 for s in steps if s["o"] in ("aspirate", "dispense")), "commands": len(steps)}


def docline(path: Path) -> str:
    doc = ast.get_docstring(ast.parse(path.read_text())) or ""
    first = doc.strip().split("\n\n")[0].replace("\n", " ")
    return re.sub(r"\s+", " ", first)[:400]


def labware_list(lw: dict, offsets: dict) -> list[dict]:
    seen, out = set(), []
    for info in lw.values():
        if info["slot"] and info["slot"] not in seen:
            seen.add(info["slot"])
            definition(info["uri"])
            out.append({"slot": info["slot"], "uri": info["uri"], "label": info.get("label"),
                        "offset": [round(v, 2) for v in offsets.get(info["slot"], [0.0, 0.0, 0.0])]})
    return sorted(out, key=lambda x: x["slot"])


def sim_record(workflow, key, kind, variant, path, values, a, start=None) -> dict:
    lw, liq = labware_map(a["labware"]), liquid_map(a.get("liquids", []))
    steps = steps_from(a["commands"], lw, liq, {})
    meta = a.get("metadata") or {}
    rec = {"workflow": workflow, "key": key, "kind": kind, "variant": variant,
           "protocol": {"name": meta.get("protocolName"), "file": path.name, "sha256": a["_sha256"],
                        "about": docline(path)},
           "params": [[p.get("displayName"), p.get("value"), p.get("suffix")] for p in a.get("runTimeParameters", [])],
           "labware": labware_list(lw, {}), "liquids": {v["name"]: v for v in liq.values()}, "steps": steps,
           "stats": stats(steps, labware_list(lw, {}))}
    if start:
        rec["start"] = start
    return rec


def flex_record(workflow, prefix, variant) -> tuple[dict, list]:
    path = next(EVID.glob(prefix + "*.json"), None)
    if path is None:
        raise SystemExit(f"no run export {prefix}*.json in {EVID}")
    d = json.loads(path.read_text())
    run, cmds = d["data"], d["commands"]
    cmds = cmds["data"] if isinstance(cmds, dict) else cmds
    proto = d.get("protocol") or {}
    proto = proto.get("data", proto)
    name = proto["files"][0]["name"]
    values = {p["variableName"]: p["value"] for p in run.get("runTimeParameters", [])}
    offsets = {o["location"]["slotName"]: [o["vector"][k] for k in "xyz"]
               for o in run.get("labwareOffsets", []) if (o.get("location") or {}).get("slotName")}
    rlw, rliq = labware_map(run["labware"]), liquid_map(run.get("liquids", []))
    real_norm = [norm(c, rlw, rliq) for c in cmds]
    chosen = None
    for cand in [SRC / name] + sorted(SRC.glob(f"twin-profiles/*/{name}")):
        if not cand.exists():
            continue
        a = analyze(cand, values)
        slw, sliq = labware_map(a["labware"]), liquid_map(a.get("liquids", []))
        sim_norm = [norm(c, slw, sliq) for c in a["commands"]]
        same = sum(1 for x, y in zip(sim_norm, real_norm) if x == y)
        if chosen is None or same > chosen[2]:
            chosen = (cand, a, same, sim_norm, slw, sliq)
        if same == len(real_norm):
            break
    if chosen is None:
        raise SystemExit(f"{name}, the file run {prefix} ran, is not in {SRC}")
    cand, a, same, sim_norm, slw, sliq = chosen
    if same < len(real_norm):
        print(f"WARNING run {prefix}: only {same} of {len(real_norm)} commands match the simulation of {cand.name}")
    steps = steps_from(a["commands"], slw, sliq, offsets)
    real_steps = steps_from(cmds, rlw, rliq, offsets)
    t0 = min(t_utc(c["startedAt"]) for c in cmds if c.get("startedAt"))
    first_diff = None
    for i, s in enumerate(steps):
        if i < len(cmds):
            c = cmds[i]
            s["t"] = [round((t_utc(c["startedAt"]) - t0).total_seconds(), 2) if c.get("startedAt") else None,
                      round((t_utc(c["completedAt"]) - t0).total_seconds(), 2) if c.get("completedAt") else None]
            s["st"] = c.get("status")
            s["m"] = 1 if sim_norm[i] == real_norm[i] else 0
            if not s["m"]:
                first_diff = i if first_diff is None else first_diff
                s["real"] = {k: real_steps[i].get(k) for k in ("o", "s", "w", "v", "f", "h", "p", "msg")}
            if c.get("error"):
                s["err"] = (c["error"].get("errorType") or "") + ": " + (c["error"].get("detail") or "")[:120]
        else:
            s["st"] = "not run"
    for i in range(len(steps), len(cmds)):
        extra = real_steps[i]
        extra["st"], extra["m"], extra["extra"] = cmds[i].get("status"), 0, 1
        steps.append(extra)
    actions = [[round((t_utc(x["createdAt"]) - t0).total_seconds(), 2), x["actionType"]] for x in run.get("actions", [])]
    end = max(t_utc(c["completedAt"]) for c in cmds if c.get("completedAt"))
    meta = (a.get("metadata") or {})
    rec = {"workflow": workflow, "key": prefix, "kind": "flex", "variant": variant, "run_id": run["id"],
           "status": run.get("status"), "start": clock(t0), "seconds": round((end - t0).total_seconds(), 1),
           "t0s": round((lambda l: l.hour * 3600 + l.minute * 60 + l.second + l.microsecond / 1e6)(t0.astimezone(LOCAL)), 2),
           "protocol": {"name": meta.get("protocolName"), "file": cand.name, "sha256": a["_sha256"], "about": docline(cand)},
           "params": [[p.get("displayName"), p.get("value"), p.get("suffix")] for p in run.get("runTimeParameters", [])],
           "labware": labware_list(rlw, offsets), "liquids": {v["name"]: v for v in rliq.values()},
           "steps": steps, "actions": actions,
           "compare": {"sim": len(a["commands"]), "real": len(cmds), "matched": same, "first_diff": first_diff},
           "stats": stats(steps_from(a["commands"], slw, sliq, {}), labware_list(slw, {}))}
    video = EVID / "videos" / run["id"] / "video.json"
    if video.exists():
        v = json.loads(video.read_text())
        movie0 = t_utc(v["started_utc"])
        rec["camera"] = {"flex_lag": round((t0 - movie0).total_seconds(), 2)}
    return rec, cmds


def lift_flags(steps: list[dict]) -> list[int]:
    """1 where an aspirate follows a push-out dispense in the same well: the head must rise to reset the plunger."""
    out, last = [], None
    for s in steps:
        out.append(1 if s["o"] == "aspirate" and last is not None and (last.get("p") or 0) > 0
                   and (last.get("s"), last.get("w")) == (s.get("s"), s.get("w")) else 0)
        if s["o"] in ("aspirate", "dispense"):
            last = s if s["o"] == "dispense" else None
        elif s["o"] in ("pickUpTip", "dropTip", "dropTipInPlace"):
            last = None
    return out


def fit_timing(records: list[dict], skip: str | None) -> dict:
    """Per command type: seconds = a + b * plunger seconds + c * travel (per 100 mm) + d * plunger-reset lift."""
    rows = defaultdict(list)
    for r in records:
        if r["kind"] != "flex" or r["key"] == skip:
            continue
        prev = HOME_POS
        for s, lift in zip(r["steps"], lift_flags(r["steps"])):
            if s.get("st") == "succeeded" and s["o"] in TIMED and s.get("t") and None not in s["t"]:
                rows[s["o"]].append((features(s, prev, lift), s["t"][1] - s["t"][0]))
            prev = s.get("x") or prev
    model = {}
    for op, data in rows.items():
        X = np.array([f for f, _ in data])
        y = np.array([d for _, d in data])
        if len(data) >= 8:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            model[op] = ("fit", coef.tolist())
        else:
            model[op] = ("median", float(np.median(y)))
    return model


def features(s: dict, prev: list, lift: int = 0) -> list[float]:
    x = s.get("x")
    travel = (((x[0] - prev[0]) ** 2 + (x[1] - prev[1]) ** 2) ** 0.5 / 100.0) if x and prev else 0.0
    plunger = (s["v"] / s["f"]) if s.get("v") and s.get("f") else 0.0
    return [1.0, plunger, travel, float(lift)]


def predict(model: dict, steps: list[dict]) -> None:
    prev = HOME_POS
    for s, lift in zip(steps, lift_flags(steps)):
        how = model.get(s["o"])
        if how:
            e = how[1] if how[0] == "median" else float(np.dot(how[1], features(s, prev, lift)))
            s["e"] = round(max(e, 0.2), 2)
        prev = s.get("x") or prev


def main(argv: list[str] | None = None) -> None:
    global EVID, SRC, ALIGN, CACHE
    ap = argparse.ArgumentParser(description="Build twin-data.json for the sim-to-real twin page.")
    ap.add_argument("--runs", type=Path, required=True, help="folder of run exports (see the module docstring)")
    ap.add_argument("--files", type=Path, required=True, help="folder of the protocol files that ran")
    ap.add_argument("--alignment", type=Path, help="GoPro offsets per run, optional")
    ap.add_argument("--cache", type=Path, default=HERE / ".cache", help="engine analyses and plan files")
    ap.add_argument("--out", type=Path, default=HERE / "twin-data.json")
    args = ap.parse_args(argv)
    EVID, SRC, ALIGN, CACHE = args.runs, args.files, args.alignment, args.cache
    if ENGINE != "Opentrons 10.1.0":
        raise SystemExit(f"{ENGINE} installed; the twin was built with Opentrons 10.1.0")
    plans = plan_profiles()
    records = []
    for wf, prefix, variant in RUNS:
        rec, _ = flex_record(wf, prefix, variant)
        records.append(rec)
    plasma = next(r for r in records if r["workflow"] == "plasma")
    plasma_run = json.loads(next(EVID.glob(plasma["key"] + "*.json")).read_text())["data"]
    plasma_names = {p["variableName"]: p["value"] for p in plasma_run["runTimeParameters"]}
    for wf, name, change, variant in SIM_ONLY:
        if not (SRC / name).exists():
            raise SystemExit(f"{name} is not in {SRC}")
        values = dict(plasma_names, **change)
        a = analyze(SRC / name, values)
        records.append(sim_record(wf, wf + "-sim", "sim", variant, SRC / name, values, a))
    plan_records = {}
    for pid, spec in plans.items():
        path = plan_file(spec["file"])
        a = analyze(path, spec["params"])
        plan_records[pid] = sim_record(pid, "plan-" + pid, "plan", "published plan", path, spec["params"], a)
    # timing: each run is predicted from the other runs only
    for r in records:
        predict(fit_timing(records, r["key"]), r["steps"])
    full = fit_timing(records, None)
    print("aspirate model [a, b*plunger, c*travel, d*lift]:", [round(v, 3) for v in full['aspirate'][1]])
    for r in plan_records.values():
        predict(full, r["steps"])
    for r in records:
        if r["kind"] == "flex":
            done = [s for s in r["steps"] if s.get("st") == "succeeded" and s.get("t") and None not in s["t"]]
            motion = [s for s in done if s["o"] in TIMED]
            waits = [s for s in done if s["o"] == "waitForResume"]
            r["timing"] = {"actual_motion": round(sum(s["t"][1] - s["t"][0] for s in motion), 1),
                           "predicted_motion": round(sum(s.get("e", 0) for s in motion), 1),
                           "operator_wait": round(sum(s["t"][1] - s["t"][0] for s in waits), 1),
                           "median_abs_step_error": round(statistics.median(
                               [abs((s["t"][1] - s["t"][0]) - s.get("e", 0)) for s in motion]), 2) if motion else None}
        else:
            r["timing"] = {"predicted_motion": round(sum(s.get("e", 0) for s in r["steps"] if s["o"] in TIMED), 1)}
    # cameras: Flex deck camera for every recorded run, GoPro where aligned
    if not ALIGN:
        print("no --alignment given: the data will carry deck-camera times only, no GoPro times")
    stages = {s["run_id"]: s for s in json.loads(ALIGN.read_text())["stages"]} if ALIGN else {}
    for r in records:
        st = stages.get(r.get("run_id"))
        if st and "camera" in r:
            r["camera"].update({"gopro_offset": st["offset"], "gopro_slope": st["slope"],
                                "gopro_file": Path(st["gopro_file"]).name, "uncertainty": st["uncertainty_seconds"],
                                "stage": st["stage"]})
    workflows = []
    for wid, label in WORKFLOWS:
        runs = [r for r in records if r["workflow"] == wid]
        pids = sorted({("barr_day1" if "day 1" in r["variant"] else "barr_day2") for r in runs}) if wid == "barr" \
            else [PLAN_OF[wid]]
        if wid == "barr" and not pids:
            pids = ["barr_day1", "barr_day2"]
        workflows.append({"id": wid, "label": label, "plans": [plan_records[p] for p in pids if p in plan_records],
                          "runs": runs})
    trash = AREAS["movableTrashA3"]
    t_origin = [CUT["cutoutA3"][i] + trash["offsetFromCutoutFixture"][i] for i in range(3)]
    deck = {"slots": {s: slot_origin(s) for s in ("A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3",
                                                   "D1", "D2", "D3", "B4", "C4", "D4")},
            "staging": ["B4", "C4", "D4"], "trash": {"origin": t_origin, "box": [trash["boundingBox"][k] for k in
                                                                               ("xDimension", "yDimension", "zDimension")]}}
    meta = {"kind": "meta", "engine": ENGINE, "plan_commit": PLAN_COMMIT,
            "deck": deck, "defs": DEFS,
            "time_model": {op: {"how": how[0], "coef": [round(v, 4) for v in how[1]] if how[0] == "fit" else round(how[1], 4)}
                           for op, how in sorted(full.items())},
            "workflows": [{"id": w["id"], "label": w["label"], "plans": [r["key"] for r in w["plans"]],
                           "runs": [r["key"] for r in w["runs"]]} for w in workflows]}
    rows = [meta] + list(plan_records.values()) + records
    for r in rows:
        r.pop("stats", None) if r is not meta else None
    out = args.out
    out.write_text("[\n" + ",\n".join(json.dumps(r, separators=(",", ":"), ensure_ascii=True) for r in rows) + "\n]\n")
    for r in records + list(plan_records.values()):
        r["stats"] = stats(r["steps"], r["labware"])
    for r in records:
        c = r.get("compare") or {}
        print(f'{r["workflow"]:10} {r["key"]:12} {r["kind"]:4} {r.get("status", "-"):9} start {r.get("start", "-"):8} '
              f'steps {len(r["steps"]):4} matched {c.get("matched", "-")}/{c.get("real", "-")} (sim {c.get("sim", "-")}, '
              f'first diff {c.get("first_diff")}) file {r["protocol"]["file"]} timing {r["timing"]} cam {r.get("camera")}')
    for pid, r in plan_records.items():
        print(f'plan {pid:11} steps {len(r["steps"]):4} file {r["protocol"]["file"]} stats {r["stats"]}')
    print("bytes", out.stat().st_size)


if __name__ == "__main__":
    main()
