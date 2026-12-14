"""Render every protocol the bench uses and check each with opentrons_simulate."""
from __future__ import annotations

import importlib.metadata
import pathlib
import shutil
import subprocess
import sys

from . import labware as L
from .design import Config, build
from .render_flex import render

# (assay, plate format, pipette, days or None, file suffix, extra Config fields)
SPECS = [
    ("dye", "96", "p1000", None, "", {"dye_layout": "plate"}),
    ("dye", "96", "p1000", None, "deepwell", {"dye_layout": "deep_well"}),
    ("ip1", "96", "p1000", None, "", {}),
    ("ip1", "384", "p50", None, "", {}),
    ("camp_gs", "96", "p1000", None, "", {}),
    ("camp_gs", "384", "p50", None, "", {}),
    ("camp_gi", "96", "p1000", None, "", {}),
    ("camp_gi", "384", "p50", None, "", {}),
    ("barr", "96", "p1000", [1], "day1", {}),
    ("barr", "96", "p1000", [2], "day2", {}),
]


def _simulator() -> str | None:
    exe = pathlib.Path(sys.executable).with_name("opentrons_simulate")
    return str(exe) if exe.exists() else shutil.which("opentrons_simulate")


def ot_version() -> str:
    try:
        return importlib.metadata.version("opentrons")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def simulate(path: pathlib.Path, timeout: float = 300.0, sandbox_dir=None) -> dict:
    """opentrons_simulate on one file. With sandbox_dir, the child runs in flexbench.sandbox (no network, writes
    only in sandbox_dir, no keys in its environment); RuntimeError if this computer has no sandbox."""
    exe = _simulator()
    if not exe:
        return {"ok": None, "summary": "skipped (opentrons_simulate not installed)"}
    cmd, kw = [exe, str(path)], {}
    if sandbox_dir is not None:
        from . import sandbox
        cmd = sandbox.wrap(cmd, sandbox_dir)
        if cmd is None:
            raise RuntimeError("no sandbox on this computer (sandbox-exec or bwrap) to run protocol code in")
        kw = {"env": sandbox.child_env(sandbox_dir), "cwd": str(sandbox_dir)}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
    lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if r.returncode == 0:
        return {"ok": True, "summary": f"passed ({len(lines)} steps, opentrons {ot_version()})", "lines": len(lines)}
    tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
    return {"ok": False, "summary": "FAILED: " + " | ".join(tail)[-300:]}


def write_protocol(plan: dict, path: pathlib.Path, days=None, part: str = "", ot_sim: bool = True) -> dict:
    """Render, simulate, then stamp the result into the file's status line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = f"({part.replace('day', 'day ')})" if part else ""
    path.write_text(render(plan, days=days, title_suffix=suffix))
    res = simulate(path) if ot_sim else {"ok": None, "summary": "skipped"}
    if res["ok"]:
        status = f"opentrons_simulate passed (opentrons {ot_version()}); NOT yet run on a robot."
    elif res["ok"] is False:
        status = "opentrons_simulate FAILED; do not run."
    else:
        status = "NOT yet checked with opentrons_simulate; NOT yet run on a robot."
    path.write_text(render(plan, days=days, title_suffix=suffix, status=status))
    blocking = [c["name"] for c in plan["checks"] if not c["ok"] and c.get("level", "fail") == "fail"]
    warnings = [c["name"] for c in plan["checks"] if not c["ok"] and c.get("level") == "warn"]
    sec = plan["robot_seconds_nominal"] if days is None else _seconds_for_days(plan, days)
    return {"file": str(path), "assay": plan["assay"], "fmt": plan["fmt"], "pipette": plan["pipette"],
            "pipette_name": L.PIPETTES[plan["pipette"]]["load_name"], "part": part.replace("day", "day ") if part else "",
            "ot_sim": res["summary"], "ot_ok": res["ok"], "blocking": blocking, "warnings": warnings,
            "seconds": sec}


def _seconds_for_days(plan: dict, days) -> float:
    from .sim import Sim
    s = Sim(plan, seed=0, nominal=True, infinite=True).run(days=days)
    return round(s.robot_seconds(), 1)


def file_name(assay: str, fmt: str, pip: str, part: str = "") -> str:
    """The protocol file a SPECS entry is written to, e.g. dye_96_p1000_deepwell.py."""
    return f"{assay}_{fmt}_{pip}{'_' + part if part else ''}.py"


def render_all(out_dir: pathlib.Path, ot_sim: bool = True, specs=SPECS) -> list[dict]:
    out = []
    plans: dict = {}
    for assay, fmt, pip, days, part, extra in specs:
        key = (assay, fmt, pip, tuple(sorted(extra.items())))
        if key not in plans:
            plans[key] = build(Config(assay=assay, fmt=fmt, pipette=pip, **extra))
        name = file_name(assay, fmt, pip, part)
        day_part = part if part.startswith("day") else ""
        out.append(write_protocol(plans[key], out_dir / name, days=days, part=day_part, ot_sim=ot_sim))
    return out
