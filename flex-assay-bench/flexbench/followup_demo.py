"""Offline end-to-end demo of the one-step follow-up, with a kill and a restart: never a robot.

What it is: the follow-up drill in a new folder, all on this computer, each step checked against what it must
do. A reference-only IP-One plan and a FIXTURE main plate (simulated counts, fault A10 or --clean), a demo
campaign, the baseline decision, the follow-up files and their engine check; then, against fakeflex.FakeFlex on
127.0.0.1: upload, a Labware Position Check stand-in, a dispatch in a child process killed while its play is held,
status, a refused second dispatch, reconcile with a too short, an ambiguous and a matching run id prefix, a refused
real dispatch, the run's end and pull; last a FIXTURE follow-up plate and the 3-section report.
What it is not: no robot, no network beyond 127.0.0.1, no measured data. Every record is FIXTURE-labeled, so the
report gives no QC verdict, and the fake robot gets no execution verdict.

  python -m flexbench.followup_demo --out DIR [--clean] [--seed N]
Exit 0: every step behaved as expected; 1: a step did not; 2: --out holds files already.
Under DIR: main_plan.json, main/ (the main plate's fixture), campaign/ (the campaign folder), dispatch_child.txt
(what the killed dispatch printed).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pathlib
import subprocess
import sys
import time

from . import followup as fu
from . import followup_report, followup_run
from .design import Compound, Config, build
from .fakeflex import FakeFlex
from .followup_io import Refusal, journal_read, journal_state, read_json, refused, sha256_file, step_dir, write_once

REPO = pathlib.Path(__file__).resolve().parent.parent
NOTE = "deck matches deck.txt, fresh cells in A3"
REFERENCE_ONLY = Config(assay="ip1", fmt="96", pipette="p1000",
                        compounds=[Compound("carbachol", "reference", 10.0, 10.0)])     # the reference-only plan
EVENTS = ["upload_sent", "upload_returned", "start_sent", "reconciled", "pulled"]
VERDICTS = {"software_replay": "PASS", "execution": "FAKE ROBOT (no verdict)", "qc": "FIXTURE (no verdict)"}


def run_demo(out, fault_well="A10", seed=7, fu_seed=11, cells_scale=0.8, log=print) -> dict:
    """The drill end to end in out (new or empty). Returns {"ok", "steps": [[name, expected, got, ok], ...],
    "report": report.txt path or None, "posts": {"/runs": n, "play": n}, "hosts": [every --host used]}."""
    out = pathlib.Path(out)
    root, steps, hosts = out / "campaign", [], []
    s1, res = step_dir(root, 1), {"ok": False, "steps": steps, "report": None, "posts": None, "hosts": hosts}

    def step(name: str, expected, got, ok=None) -> bool:
        ok = got == expected if ok is None else bool(ok)
        steps.append([name, expected, got, ok])
        log(f"{'ok  ' if ok else 'FAIL'} {name}: expected {expected}, got {got}")
        return ok

    def quiet(fn, *args, **kw):
        """fn's printed lines go to log, indented; returns (fn's result, its text)."""
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            got = fn(*args, **kw)
        for line in buf.getvalue().splitlines():
            log("       " + line)
        return got, buf.getvalue()

    def robot(*argv) -> tuple[int, str]:
        argv = [str(a) for a in argv]
        if "--host" in argv:
            hosts.append(argv[argv.index("--host") + 1])
        return quiet(followup_run.main, argv)

    try:
        plan_path = out / "main_plan.json"
        write_once(plan_path, json.dumps(build(REFERENCE_ONLY), indent=1) + "\n")
        fx, _ = quiet(fu.make_fixture, plan_path, out / "main", seed, fault_well=fault_well)
        step("main plate fixture", "complete", "complete" if fx["complete"] else "incomplete")
        quiet(fu.init, root, plan_path, fx["intake"], "demo")
        rec, _ = quiet(fu.decide, root)
        want = ("repeat", fault_well.upper()) if fault_well else ("new_concentration", None)
        got = (rec["decision"]["next"].get("type"), rec["decision"]["next"].get("well"))
        step("decide (baseline)", " ".join(filter(None, want)), " ".join(filter(None, got)),
             ok=rec["buildable"] and got == want)
        resolved, _ = quiet(fu.prepare, root)
        eng, _ = quiet(fu.check, root)
        step("check (engine and tip wells)", True, eng["ok"])
        sha12 = sha256_file(s1 / resolved["protocol_file"])[:12]
        fake = FakeFlex(read_json(s1 / "engine_analysis.json"))
        with fake.serve():
            res["posts"] = _drill(root, fake, sha12, out / "dispatch_child.txt", step, robot, hosts, log)
        step("journal", EVENTS, [r["event"] for r in journal_read(s1)[0]])
        fx2, _ = quiet(fu.make_fixture, s1 / "plan.json", s1, fu_seed, cells_scale=cells_scale)
        step("follow-up plate fixture", "complete", "complete" if fx2["complete"] else "incomplete")
        (_, txt), _ = quiet(followup_report.write_report, root)
        res["report"] = str(txt)
        rep = read_json(txt.with_name("report.json"))
        step("report verdicts", VERDICTS, {k: rep[k]["verdict"] for k in VERDICTS})
    except Refusal as e:
        step("the demo went on", "no refusal", f"REFUSED [{e.code}]: {e.msg}", ok=False)
    except Exception as e:          # a demo reports a broken step and exits 1; the traceback is not its output
        step("the demo went on", "no error", f"{type(e).__name__}: {e}", ok=False)
    res["ok"] = bool(steps) and all(s[3] for s in steps) and steps[-1][0] == "report verdicts"
    return res


def _drill(root: pathlib.Path, fake: FakeFlex, sha12: str, child_out: pathlib.Path, step, robot, hosts: list,
           log) -> dict:
    """The kill-and-restart drill against the fake: upload, LPC, a killed dispatch, the restart and the reconcile, then pull."""
    s1, net = step_dir(root, 1), ["--dir", root, "--host", fake.host]
    step("upload (practice)", 0, robot("upload", *net, "--mode", "practice", "--wait", 30)[0])
    lpc = fake.lpc_run(journal_state(journal_read(s1)[0])["upload"]["protocol_id"])
    dispatch = ["dispatch", *net, "--mode", "practice", "--offsets-from-run", lpc, "--go", "--operator-ok", sha12,
                "--note", NOTE]
    fake.hold_play_s = 120.0         # play is applied, then its answer is held: the child is killed meanwhile
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    hosts.append(fake.host)
    with open(child_out, "w", encoding="utf-8") as f:
        child = subprocess.Popen([sys.executable, "-m", "flexbench.followup_run", *map(str, dispatch), "--timeout",
                                  "120"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT)
        try:
            end = time.monotonic() + 60
            while not fake.play_seen.wait(0.1) and child.poll() is None and time.monotonic() < end:
                pass
        finally:
            child.kill()
            child.wait()
    for line in child_out.read_text(encoding="utf-8", errors="replace").splitlines():
        log("       child: " + line)
    events = [r["event"] for r in journal_read(s1)[0]]
    step("dispatch in a child, killed during play", "start_sent, no start_returned",
         "start_sent, no start_returned" if fake.play_seen.is_set() and events[-1:] == ["start_sent"] else
         f"play {'seen' if fake.play_seen.is_set() else 'not seen'}, last event {events[-1:]}")
    step("status", 1, robot("status", "--dir", root)[0])
    n = len(fake.requests)
    rc, text = robot(*dispatch)
    step("dispatch again", "2 dispatch_open, 0 requests", f"{rc} {_code(text)}, {len(fake.requests) - n} requests")
    rc, text = robot("reconcile", *net)
    rid = next((r for r in fake.runs if r != lpc), "")
    listed = all(s in text for s in (f"1 candidate. Match run {rid} at the robot", f"candidate {rid}",
                                     "status     running (started, current run)",
                                     "robot start printed this run id before the interruption"))
    step("reconcile", "1, 1 candidate running", f"{rc}, " + ("1 candidate running" if listed else "another listing"))
    for prefix, want in ((rid[:7], "prefix_short"), ("fake-run", "prefix_ambiguous")):
        rc, text = robot("reconcile", *net, "--confirm-run", prefix)
        step(f"reconcile --confirm-run {prefix}", f"2 {want}", f"{rc} {_code(text)}")
    rc, text = robot("reconcile", *net, "--confirm-run", rid[:12])
    step(f"reconcile --confirm-run {rid[:12]}", f"0 {rid} running", f"{rc} " + (
        f"{rid} running" if f"Flex run is {rid} (running, practice)" in text else "another run or status"))
    n = len(fake.requests)
    rc, text = robot(*[("real" if a == "practice" else a) for a in dispatch])
    step("dispatch --mode real", "2 fixture_real, 0 requests", f"{rc} {_code(text)}, {len(fake.requests) - n} requests")
    fake.finish(rid)
    step("pull (after the run ends)", 0, robot("pull", *net)[0])
    posts = {"/runs": sum(p["path"] == "/runs" for p in fake.posts()),
             "play": sum(r.get("action") == "play" for r in fake.requests)}
    step("robot writes", {"/runs": 1, "play": 1}, posts)
    return posts


def _code(text: str) -> str:
    """The code of the first REFUSED [code] line, or "-"."""
    for line in text.splitlines():
        if "REFUSED [" in line:
            return line.split("REFUSED [", 1)[1].split("]", 1)[0]
    return "-"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.followup_demo", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=pathlib.Path, required=True, help="a new or empty folder for the demo's files")
    ap.add_argument("--clean", action="store_true", help="no fault on the main plate: the genuine path")
    ap.add_argument("--seed", type=int, default=7, help="seed of the main plate's fixture (default 7)")
    a = ap.parse_args(argv)
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        return refused(Refusal("exists", f"{a.out} holds files already; the demo writes into a new or empty folder. "
                                         "Nothing was sent to the robot."))
    res = run_demo(a.out, fault_well=None if a.clean else "A10", seed=a.seed)
    if res["report"]:
        print(pathlib.Path(res["report"]).read_text(encoding="ascii"), end="")
    bad = [s[0] for s in res["steps"] if not s[3]]
    print(f"DEMO OK: {len(res['steps'])} steps behaved as expected; the fake robot saw {res['posts']}" if res["ok"] else
          f"DEMO NOT OK: {', '.join(bad) or 'it stopped early'}", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
