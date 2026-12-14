"""The offline demo and the guards (flexbench.followup_demo).

1 and 4 are slow: the demo runs the Opentrons engine once and a child process it kills, and the score pin runs
the 128 held-out bench cases (about 2 minutes). 2 guards the frozen dye race, 3 the imports (no side
effects). The only robot is fakeflex.FakeFlex on 127.0.0.1.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from flexbench import bench
from flexbench import followup as fu
from flexbench import followup_demo as demo
from flexbench import followup_io as fio
from flexbench.design import Config, build

ROOT = pathlib.Path(__file__).resolve().parent.parent
FROZEN = ("protocols/dye_*.py", "protocols/manifest.json", "bench/*dye_run.html", "bench/assay_transfer.md",
          "twin/data/dye_*.json", "twin/index.html", "flexbench/benchsheet.py")
NEW = ("followup_io", "followup_plan", "followup", "followup_run", "fakeflex", "followup_report", "followup_demo")


@pytest.mark.slow
def test_demo_offline(tmp_path):
    said: list[str] = []
    res = demo.run_demo(tmp_path / "demo", log=said.append)
    assert res["ok"], "\n".join(said[-60:])
    report = pathlib.Path(res["report"])
    rep = fio.read_json(report.with_name("report.json"))
    assert {k: rep[k]["verdict"] for k in demo.VERDICTS} == {
        "software_replay": "PASS", "execution": "FAKE ROBOT (no verdict)", "qc": "FIXTURE (no verdict)"}
    rows = fio.journal_read(tmp_path / "demo" / "campaign" / "step-01")[0]
    assert [r["event"] for r in rows] == ["upload_sent", "upload_returned", "start_sent", "reconciled", "pulled"]
    assert res["posts"] == {"/runs": 1, "play": 1}
    assert res["hosts"] and all(h.startswith("127.0.0.1") for h in res["hosts"])
    assert all(ln.startswith("[FIXTURE] ") for ln in report.read_text(encoding="ascii").splitlines())
    assert demo.main(["--out", str(tmp_path / "demo")]) == 2             # a folder holding files is refused


def frozen() -> dict:
    """sha256 of every I2 file, by glob, and of the dye plans as design builds them."""
    out = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
           for p in sorted({p for g in FROZEN for p in ROOT.glob(g)})}
    for layout in ("plate", "deep_well"):
        plan = json.dumps(build(Config(assay="dye", dye_layout=layout)), sort_keys=True, default=str)
        out[f"dye plan {layout}"] = hashlib.sha256(plan.encode("utf-8")).hexdigest()
    return out


def test_frozen_files_untouched(tmp_path):
    before = frozen()
    assert len(before) >= 11 and all(list(ROOT.glob(g)) for g in FROZEN)      # every glob finds its files
    plan, root = tmp_path / "main_plan.json", tmp_path / "campaign"
    fio.write_once(plan, json.dumps(build(demo.REFERENCE_ONLY), indent=1) + "\n")
    fu.init(root, plan, fu.make_fixture(plan, tmp_path / "main", 7, fault_well="A10")["intake"], "demo")
    fu.decide(root)
    fu.prepare(root)
    assert frozen() == before
    if shutil.which("git") and (ROOT / ".git").exists():
        r = subprocess.run(["git", "--no-optional-locks", "status", "--porcelain", "--", "protocols", "bench",
                            "twin/data", "flexbench/benchsheet.py"], cwd=ROOT, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 0 and r.stdout == "", r.stdout + r.stderr


def test_imports_have_no_side_effects(tmp_path):
    out = ROOT / "out"
    listing = sorted(os.listdir(out)) if out.exists() else None     # out/ may exist already: it must not change
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(ROOT), os.environ.get("PYTHONPATH")])))
    code = f"import importlib\nfor m in {NEW!r}:\n    importlib.import_module('flexbench.' + m)\n"
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and r.stdout == "", r.stdout + r.stderr[-2000:]
    assert list(tmp_path.iterdir()) == []
    assert (sorted(os.listdir(out)) if out.exists() else None) == listing


@pytest.mark.slow
def test_bench_scores_unchanged():
    s = bench.summarize(bench.run(bench.make_cases()))
    assert s["n_cases"] == 128
    got = {p: s["policies"][p]["overall"] for p in ("baseline", "naive", "oracle")}
    assert got == pytest.approx({"baseline": 0.844, "naive": 0.621, "oracle": 1.0}, abs=5e-4)
