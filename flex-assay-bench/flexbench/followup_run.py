"""Robot side of the one-step follow-up: upload, dispatch, reconcile, pull and status, around robot.py.

What it is: the only follow-up module that talks to a robot, through robot.py. upload sends the engine-checked
bytes and verifies them with a GET. dispatch checks locally, then with GETs only, journals start_sent (fsynced)
before any POST and calls robot.py start once, never retried, its output teed to step-01/start_<dispatch_id>.txt.
The dispatch then stays OPEN (upload, dispatch and pull refuse and send nothing) until reconcile, GET only, journals
the run the operator matched at the robot, or none. It fails closed. A campaign gets one real dispatch, whatever
became of it. A run of the step's protocol started outside dispatch is never recorded, and it ends the campaign. A
dispatch whose run cannot be told apart stays OPEN for good, so nothing more runs in that campaign: two runs
played, robot start named another run, the robot no longer lists the run, or the run list rolled over. pull saves
the reconciled run's log; status reads the journal only. A step is frozen at its first upload: only those protocol
and plan bytes go to the robot. upload keeps robot.py's robot start line off the screen: a run goes through dispatch
only.
What it is not: no play, pause or stop of its own (stopping stays at the touchscreen or robot stop), no retry of a
robot write, no plan, no report. Only a started real run spends the decision. Tests use fakeflex on 127.0.0.1.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import pathlib
import re
import shlex
import sys

from . import robot
from .followup_io import (FAKE_MARK, JOURNAL, REAL_TIP_MODES, Refusal, evidence_of, journal_append, journal_read,
                          journal_state, labeled, load_campaign, main_values, new_campaign, read_json, refused,
                          run_params, sha256_file, step_dir, step_lock, unbuildable)

LOOK = 50               # runs listed per look (the robot keeps about 20)
PREFIX_MIN = 8          # characters of a run id the operator types to confirm it
IDLE = "idle"
_NS = "Nothing was sent to the robot."
_GETS = "Only GET requests were sent; nothing was recorded."
_CREATED, _PROTO_ID = re.compile(r"created run\s+(\S+)"), re.compile(r"protocol id\s+(\S+)")
# robot.py upload's next step is a robot start line; pasted, it plays a run that no dispatch journals or guards
_HIDE = re.compile(r"[A-Z]+: protocol \S+ is on the robot\. Next: |\s*python -m flexbench robot start ")
_PLAYING = re.compile(r"[A-Z]+ RUN (\S+) PLAYING")      # robot start's line once the robot plays the run it made


def active(status) -> bool:
    """Moving or able to move again: any status but idle and the end states."""
    return status not in (IDLE, *robot.TERMINAL)


# ------------------------------------------------------------------ robot.py, teed
class _Tee:
    """Shown, kept as lines, and appended to the echo file line by line with a flush, so they survive a kill. With
    hide, whole lines are shown and a line hide matches is neither shown nor kept."""

    def __init__(self, shown, echo=None, hide=None):
        self.shown, self.lines, self.part, self.hide = shown, [], "", hide
        self.file = open(echo, "a", encoding="utf-8") if echo else None

    def write(self, s: str) -> int:
        if self.hide is None:
            self.shown.write(s)
            self.shown.flush()
        *done, self.part = (self.part + s).split("\n")
        for line in done:
            if self.hide is not None:
                if self.hide(line):
                    continue
                self.shown.write(line + "\n")
                self.shown.flush()
            self.lines.append(line)
            if self.file:
                self.file.write(line + "\n")
                self.file.flush()
        return len(s)

    def flush(self) -> None:
        self.shown.flush()

    def end(self) -> None:
        if self.part:
            self.write("\n")
        if self.file:
            self.file.close()
        self.file = None


def run_robot(argv, echo=None, hide=None) -> tuple[int | None, list[str], str | None]:
    """robot.main(argv), its output teed: (rc, printed lines, error). SystemExit gives its code, another exception rc
    None and its text. A KeyboardInterrupt outside robot.py's own handler (130) is re-raised with .printed set."""
    tee, rc, err = _Tee(sys.stdout, echo, hide), None, None
    try:
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            rc = robot.main([str(a) for a in argv])
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except KeyboardInterrupt as e:
        e.printed = tee.lines           # the same list: finally adds a last partial line to it
        raise
    except Exception as e:          # an error robot.py does not catch: recorded, and a dispatch stays open
        err = f"{type(e).__name__}: {e}"
    finally:
        tee.end()
    return rc, tee.lines, err


def _net(host, port, timeout) -> list:
    return ["--host", host, "--port", port, "--timeout", timeout]


# ------------------------------------------------------------------ records and checks
def _local(ts, fmt: str = "%Y-%m-%d %H:%M:%S local") -> str:
    return robot._local(ts, fmt)


def _say(ctx: dict, *lines: str) -> None:
    for line in lines:
        print(labeled(line, ctx["evidence"]), flush=True)


def context(root, need_check: bool = True) -> dict:
    """Records, hashes and journal of step-01. With need_check (upload, dispatch) resolved.json must carry the tag of
    its own contents, in its names and in plan.json (bad_json), and the engine record must be ok for these exact
    protocol and plan bytes (protocol_unchecked); reconcile, pull and status pass False, so an open dispatch stays
    reconcilable whatever happens to those files (a broken tag is a WARNING line there)."""
    root = pathlib.Path(root)
    camp, sdir = load_campaign(root), step_dir(root, 1)
    nope = None if (sdir / "resolved.json").exists() else unbuildable(root, camp)
    if nope:
        raise Refusal("decision_unbuildable", f"{nope[0].upper()}{nope[1:]}. {_NS}")
    res = read_json(sdir / "resolved.json")
    lost = [k for k in ("tag", "protocol_file", "deck", "tips") if k not in res]
    if lost:
        raise Refusal("bad_json", f"{sdir / 'resolved.json'} lacks {', '.join(lost)}. {_NS}")
    rows, bad = journal_read(sdir)
    if bad:
        raise Refusal("journal_damaged", f"{sdir / JOURNAL} has {bad} unreadable line(s), a torn write or a hand edit: "
                                         f"inspect it by hand; nothing is guessed. {_NS}")
    st, unbound = journal_state(rows), _unbound(sdir, res, need_check)
    if unbound and need_check:
        raise Refusal("bad_json", f"{unbound}. {_redo({'root': root, 'campaign': camp, 'state': st})} {_NS}")
    proto = sdir / pathlib.Path(str(res["protocol_file"])).name
    sha, plan_sha = (sha256_file(p) if need_check or p.is_file() else None for p in (proto, sdir / "plan.json"))
    eng_path = sdir / "engine_check.json"
    eng = read_json(eng_path) if eng_path.exists() else {}
    why = (f"{eng_path.name} is missing" if not eng else "the engine record is not ok" if eng.get("ok") is not True
           else f"{proto.name} changed after its engine check"
           if (eng.get("protocol_sha256"), eng.get("protocol_file")) != (sha, proto.name)
           else "plan.json changed after the engine check" if eng.get("plan_sha256") != plan_sha else None)
    if why and need_check:
        raise Refusal("protocol_unchecked", f"{why}: run python -m flexbench.followup check --dir "
                                            f"{shlex.quote(str(root))}; only a protocol whose record is ok goes. {_NS}")
    return {"root": root, "campaign": camp, "sdir": sdir, "resolved": res, "plan_path": sdir / "plan.json",
            "protocol": proto, "sha256": sha, "plan_sha256": plan_sha, "engine": eng, "unchecked": why,
            "unbound": unbound, "rows": rows, "state": st,
            "evidence": evidence_of((camp.get("main") or {}).get("intake") or {}, res)}


def _unbound(sdir: pathlib.Path, res: dict, strict: bool) -> str | None:
    """Why resolved.json is not bound to its tag: the tag of its contents, its names, plan.json's tag."""
    from .followup_plan import names_ok, tag_of     # the plan side loads numpy and the engine, so only here
    tag, want = res["tag"], tag_of(res)
    if tag != want:
        return f"{sdir / 'resolved.json'} carries tag {tag}, but its contents give {want}: it was edited after prepare"
    if not names_ok(res):
        return (f"{sdir / 'resolved.json'} names {res['protocol_file']!r} and {res.get('protocol_name')!r}, which do "
                f"not both carry its tag {tag}")
    try:
        fu = read_json(sdir / "plan.json").get("followup")
    except Refusal as e:
        if strict:
            raise
        return e.msg.removesuffix(f" {_NS}").rstrip(".")
    got = fu.get("tag") if isinstance(fu, dict) else None
    return None if got == tag else f"{sdir / 'plan.json'} has follow-up tag {got}, not {tag} as resolved.json"


def _repeat(ctx: dict) -> str:
    """The new-campaign line once this decision ran or may have run: from these main records it repeats."""
    return ("a new campaign from these main records makes this same decision again, so it repeats this follow-up: "
            "only to redo it (for example, the real run failed), " + new_campaign(ctx["root"], ctx["campaign"])
            + ". A different follow-up needs new main data (a new main plan and intake)")


def _redo(ctx: dict) -> str:
    st = ctx["state"]
    return (f"This step's decision is spent: {_repeat(ctx)}." if st["spent"] else
            "This step has an upload, so " + new_campaign(ctx["root"], ctx["campaign"]) + "." if st["frozen"]
            else "This step has no upload yet: run prepare again.")


def _warning(ctx: dict) -> list[str]:
    """The WARNING line of reconcile, pull and status when resolved.json is not bound to its tag (they go on)."""
    return [f"WARNING: {ctx['unbound']}. {_redo(ctx)}"] if ctx["unbound"] else []


def identity(c) -> dict:
    h = c.get("/health")
    return {"name": h.get("name"), "robot_serial": h.get("robot_serial"), "robot_model": h.get("robot_model"),
            "base": c.base, "fake": h.get("name") == FAKE_MARK}


def check_robot(ctx: dict, ident: dict) -> None:
    """A demo talks to the fake robot only, an experiment never; and the step's robot is its first upload's."""
    who, sent = f"{ident['name']!r} (serial {ident['robot_serial']}) at {ident['base']}", "Only GET /health was sent."
    if ctx["campaign"]["purpose"] == "demo" and not ident["fake"]:
        raise Refusal("real_robot_for_demo", f"this campaign is a demo, which talks to the fake robot only; {who} is "
                                             f"not it. {sent}")
    if ctx["campaign"]["purpose"] == "experiment" and ident["fake"]:
        raise Refusal("fake_robot_for_experiment", f"this campaign is an experiment and {who} is the fake robot of the "
                                                   f"offline demo and tests. {sent}")
    first = _first_upload(ctx)
    was = (first or {}).get("robot") or {}
    serials = was.get("robot_serial"), ident["robot_serial"]
    if not first or (was.get("name"), serials[0]) == (ident["name"], serials[1]):
        return
    then = f"this step's first upload went to {was.get('name')!r} (serial {serials[0]})"
    if all(serials) and serials[0] == serials[1]:       # the serial binds the robot; a new name is said, not refused
        _say(ctx, f"WARNING: {then}; the robot with that serial is now named {ident['name']!r}. Going on.")
        return
    renamed = "" if all(serials) else " (no serial to compare: if it is the same robot renamed, rename it back)"
    other = _repeat(ctx) if ctx["state"]["spent"] else new_campaign(ctx["root"], ctx["campaign"])
    raise Refusal("robot_changed", f"{then}; {who} is another robot{renamed}: use the first robot (serial "
                                   f"{serials[0]}) at its address, or {other}. {sent}")


def _checked_identity(c, ctx: dict) -> dict:
    ident = identity(c)
    check_robot(ctx, ident)
    return ident


def _first_upload(ctx: dict) -> dict | None:
    return next((r for r in ctx["rows"] if r.get("event") == "upload_sent"), None)


def _guard(fn, *args):
    """fn(*args), which sends GET requests only: a lost or broken answer is a refusal."""
    try:
        return fn(*args)
    except robot.RobotError as e:
        raise Refusal("robot_error", f"the robot answered {e}. {_GETS}") from None
    except (OSError, ValueError) as e:
        raise Refusal("robot_error", f"no usable answer from the robot ({getattr(e, 'reason', None) or e}). "
                                     f"{_GETS}") from None


@contextlib.contextmanager
def _locked(sdir):
    from . import bench             # step_lock gives a bench.RunLock; bench loads cases and scores, so only here
    lock = step_lock(sdir)
    try:
        lock.acquire()
    except bench.RunLocked as e:
        pid = re.search(r"\(pid (\d+)\)", str(e))
        held = f"held by pid {pid.group(1)}, another command for this step" if pid else f"not available ({e})"
        raise Refusal("locked", f"{lock.path} is {held}; wait for it to end. {_NS}") from None
    try:
        yield
    finally:
        lock.release()


def _gate(ctx: dict, mode: str, need_upload: bool) -> dict | None:
    """The local refusals of upload and dispatch: open, spent, the one real dispatch used, a run started outside
    dispatch that a journaled look saw, frozen bytes, (dispatch) not uploaded, real mode. Returns the verified upload
    of these bytes."""
    st, d, o, res = ctx["state"], shlex.quote(str(ctx["root"])), ctx["state"]["open"], ctx["resolved"]
    if o:
        raise Refusal("dispatch_open", f"dispatch {o['dispatch_id']} is OPEN since {_local(o.get('at'))}: "
                                       f"{_outcome(ctx, o)}. Reconcile first: python -m flexbench.followup_run "
                                       f"reconcile --dir {d} --host <robot IP>. {_NS}")
    new = new_campaign(ctx["root"], ctx["campaign"])
    if st["spent"]:
        ran = ", ".join(dict.fromkeys(r["run_id"] for r in st["started"] if r.get("mode") == "real"))
        raise Refusal("decision_spent", f"a started real run spent this decision ({ran}); {_repeat(ctx)}. {_NS}")
    real = _real_sent(ctx)
    if real:
        raise Refusal("real_used", f"{_used(ctx, real)}. {_NS}")
    ran = _unrecorded(ctx, [], _pids(ctx))       # a journaled look saw it: the campaign ended there
    if ran:
        raise Refusal("protocol_already_ran", f"{_outside(ctx, ran)}. {_NS}")
    first = _first_upload(ctx) or {}
    for name, key, now in ((ctx["protocol"].name, "protocol_sha256", ctx["sha256"]),
                           ("plan.json", "plan_sha256", ctx["plan_sha256"])):
        then = first.get(key)
        if then and then != now:        # an upload journaled before plan_sha256 was recorded binds the protocol only
            raise Refusal("frozen", f"{name} changed after this step's first upload (sha256 {str(then)[:12]} then, "
                                    f"{str(now)[:12]} now): a step is frozen at its first upload, so only those bytes "
                                    f"go to the robot. Put them back, or {new}. {_NS}")
    up = next((r for r in reversed(ctx["rows"]) if r.get("event") == "upload_returned" and r.get("rc") == 0
               and r.get("verified") is True and r.get("protocol_sha256") == ctx["sha256"]), None)
    if need_upload and up is None:
        raise Refusal("not_uploaded", f"no verified upload of these protocol bytes is journaled: run python -m "
                                      f"flexbench.followup_run upload first. {_NS}")
    tips, br = res["tips"].get("mode"), res.get("bridge") if isinstance(res.get("bridge"), dict) else {}
    if mode == "real" and ctx["evidence"] == "fixture":
        raise Refusal("fixture_real", f"real mode with FIXTURE evidence: the decision came from synthetic counts, so "
                                      f"this follow-up runs in practice mode only. {_NS}")
    if mode == "real" and not br.get("main_anchor_wells"):
        x = br.get("final_uM")
        at = f"{x:g} uM" if isinstance(x, (int, float)) else "the bridge dose"
        raise Refusal("no_clean_anchor", f"no clean main anchor at {at} is left, so QC cannot bridge this follow-up "
                                         f"to the main plate: it runs in practice mode only. {_NS}")
    if mode == "real" and tips not in REAL_TIP_MODES:
        redo = (f"This step is frozen by its first upload: {new}, with prepare --tips fresh" if st["frozen"] else
                "Run prepare again with --tips fresh")
        raise Refusal("tips_unverified_real", f"real mode with tips mode {tips}: those start columns come from a log "
                                              f"or the plan, not the deck. {redo}, or --tips operator with the start "
                                              f"columns you name at the deck. {_NS}")
    return up


def _main_log(ctx: dict) -> tuple[str | None, dict]:
    """(file, JSON) of the main run log campaign.json main.run_log recorded at init (sha256 and run id, else
    bad_campaign); (None, {}) without one."""
    rl = (ctx["campaign"].get("main") or {}).get("run_log")
    if rl is None:
        return None, {}
    f = rl.get("file") if isinstance(rl, dict) else rl
    same = isinstance(rl, dict) and isinstance(f, str) and sha256_file(ctx["root"] / f) == rl.get("sha256")
    doc = read_json(ctx["root"] / f) if same else {}
    if not same or (doc.get("data") or {}).get("id") != rl.get("run_id"):
        raise Refusal("bad_campaign", f"the main run log {f} is not the one campaign.json main.run_log recorded at "
                                      "init (sha256 and run id), so its mount and lift are not used: put back the "
                                      f"log init copied, or start a new campaign folder. {_NS}")
    return f, doc


def _main_values(ctx: dict) -> str | None:
    """The main run's App values from the run log init recorded; None without a usable one."""
    try:
        f, doc = _main_log(ctx)
    except Refusal:
        return None
    return main_values(run_params(doc)) if f else None


def _expected(ctx: dict, mode: str, mount, lift) -> tuple[dict | None, str | None]:
    """Real mode: the main run's mount and lift (its pulled log, which must be the one campaign.json main.run_log
    recorded: sha256 and run id, else bad_campaign), else --expect-mount and --expect-lift-mm, both required
    (mount_unknown, lift_unknown); dry_run false. Practice: no expectation."""
    if mode != "real":
        return None, None
    f, doc = _main_log(ctx)
    have = run_params(doc)
    given = [flag for flag, v in (("--expect-mount", mount), ("--expect-lift-mm", lift)) if v is not None]
    src = f"the main run log {f}" if f else " and ".join(given)
    for key, flag, val in (("mount", "--expect-mount", mount), ("lift_mm", "--expect-lift-mm", lift)):
        if key in have and val is not None and val != have[key]:
            raise Refusal("lpc_params_mismatch", f"{flag} {val} disagrees with {src} ({key} {have[key]}). {_NS}")
    mount, lift = have.get("mount", mount), have.get("lift_mm", lift)
    miss = [x for x, v in (("--expect-mount <left or right>", mount),
                           ("--expect-lift-mm <the main run's mm, 0 if it raised none>", lift)) if v is None]
    if miss:
        log = f"the main run log {f} does not name them" if f else "no main run log (init --main-log) names them"
        raise Refusal("mount_unknown" if mount is None else "lift_unknown", "a real run keeps the main run's mount and "
                                                                            f"lift, and {log}: add {' '.join(miss)}. "
                                                                            f"{_NS}")
    return {"mount": mount, "dry_run": False, "lift_mm": float(lift)}, src


def _short(ctx: dict, lift) -> str | None:
    """the troughs that, loaded as this step's sheet says, leave under 0.5 mm of liquid over the
    tips at their last draws at Raise heights lift, with the uL each needs more; None when every trough has enough."""
    from .followup_plan import trough_loads     # the plan side loads numpy and the engine, so only here
    plan = read_json(ctx["plan_path"])
    have = {w: r.get("load_uL") or 0.0 for w, r in (plan.get("reservoir") or {}).items()}
    need = trough_loads(plan, float(lift or 0.0)) if have and plan.get("ops") else {}
    more = [f"{w} {need[w] - have.get(w, 0.0):g} uL more" for w in sorted(need, key=lambda w: int(w[1:]))
            if need[w] > have.get(w, 0.0)]
    return ", ".join(more) or None


def _pids(ctx: dict) -> set:
    """The protocol ids the robot gave this step's verified uploads."""
    return {r.get("protocol_id") for r in ctx["rows"] if r.get("event") == "upload_returned" and r.get("verified")
            is True and r.get("protocol_id")}


def _step_runs(runs: list, pids: set) -> list[dict]:
    """The runs of the step's protocols in one look at the run list, journaled with that look."""
    return [{"id": r.get("id"), "protocol_id": r.get("protocolId"), "status": r.get("status"),
             "started_at": r.get("startedAt")} for r in runs if r.get("protocolId") in pids]


def _looked(runs: list | None, pids: set) -> dict:
    """The journal fields of one look at the run list: every run id listed, and the step's runs (None: no look)."""
    return {"runs_listed": None if runs is None else [r.get("id") for r in runs],
            "step_runs": None if runs is None else _step_runs(runs, pids)}


def _unrecorded(ctx: dict, runs: list, pids: set) -> list[str]:
    """Started runs of the step's protocols that no reconciled row names, listed now or seen started at a journaled
    look (they may have dropped off the list since): started outside followup_run dispatch."""
    seen = [x.get("id") for r in ctx["rows"] for x in r.get("step_runs") or [] if isinstance(x, dict)
            and x.get("started_at")]
    now = [r.get("id") for r in runs if r.get("protocolId") in pids and r.get("startedAt")]
    return [str(i) for i in dict.fromkeys(now + seen) if i not in ctx["state"]["known_runs"]]


def _outside(ctx: dict, ids: list[str]) -> str:
    """A started run of the step's protocols that no dispatch made: nothing records it, so the campaign ends."""
    return (f"run{'s' if len(ids) > 1 else ''} {', '.join(ids)} of this protocol started on the robot outside "
            "followup_run dispatch (Run again, Start in the App, or robot start). Nothing records such a run, so this "
            "campaign ends here: upload and dispatch refuse from now on. If cells and kit reagents were on its deck, "
            "the decision ran there, unchecked, and a new campaign from these main records would repeat it: start one "
            "only to redo it. If water stood in, or to redo it, " + new_campaign(ctx["root"], ctx["campaign"]))


def _real_sent(ctx: dict) -> dict | None:
    """The start_sent row of this campaign's one real dispatch, if it was sent."""
    return next((r for r in ctx["rows"] if r.get("event") == "start_sent" and r.get("mode") == "real"), None)


def _used(ctx: dict, sent: dict) -> str:
    """Why nothing more runs once the one real dispatch closed with no started run."""
    return (f"this campaign's one real dispatch, {sent.get('dispatch_id')}, was sent {_local(sent.get('at'))} and "
            "made no started run. A campaign gets one real dispatch, whatever became of it, so nothing more runs "
            "here. To run the decision, " + new_campaign(ctx["root"], ctx["campaign"])
            + " (it gets its own protocol id on the robot)")


def _stuck(ctx: dict, o: dict) -> str:
    """The way on when open dispatch o can never close: it stays OPEN, so nothing more runs in this campaign."""
    return ("it stays OPEN for good, so nothing more runs in this campaign, and pull and the report wait for it. "
            + (f"The decision may have run: {_repeat(ctx)}" if o.get("mode") == "real" else
               f"For the real run, {new_campaign(ctx['root'], ctx['campaign'])}"))


def _history(ctx: dict, runs: list) -> tuple[str, str | None] | None:
    """Why the run list may have lost a run of the step's protocols since the step's first upload, and since
    when; None when no run can have dropped unseen. Every journaled look (upload, dispatch, reconcile, pull) and the
    current one must each share a run with the next (an empty list shares none), and every unrecorded run of the
    step's protocols a look saw, unless it ended unstarted, must be listed now. Clock-free, as _rolled_over."""
    rows = ctx["rows"]
    first = next((r for r in rows if r.get("event") == "upload_returned"), None)
    if first is not None and not isinstance(first.get("runs_listed"), list):
        return "this step's first upload journaled no look at the robot's run list", first.get("at")
    seq = [(r.get("at"), x) for r in rows for x in [r.get("runs_listed", r.get("runs_before"))]
           if isinstance(x, list)] + [(None, [r.get("id") for r in runs])]
    for i, ((at, a), (_, b)) in enumerate(zip(seq, seq[1:])):
        if not set(a) & set(b):
            then = f"this step's look at {_local(at)}"
            return (f"none of the {len(a)} runs the robot listed at {then} is listed "
                    + ("now" if i == len(seq) - 2 else "at the next look") if a else
                    f"the robot listed no run at {then}"), at
    last, listed = {}, {r.get("id") for r in runs}
    for r in rows:
        last.update({x.get("id"): (r.get("at"), x) for x in r.get("step_runs") or [] if isinstance(x, dict)})
    lost = [(i, at, x) for i, (at, x) in last.items() if i not in listed and i not in ctx["state"]["known_runs"]
            and not (x.get("status") in robot.TERMINAL and not x.get("started_at"))]
    if lost:
        i, at, x = lost[0]
        return f"run {i} of this protocol, {x.get('status')} at this step's look at {_local(at)}, is not listed now", at
    return None


def _robot_checks(c, ctx: dict, pid: str, lpc_run: str, expected: dict | None) -> tuple:
    """Step 2 of the drill, GET requests only: identity and purpose, the protocol, the run list, the LPC run."""
    ident, res = _checked_identity(c, ctx), ctx["resolved"]
    try:
        p = c.get(f"/protocols/{pid}").get("data") or {}
    except robot.RobotError as e:
        if e.status != 404:
            raise
        raise Refusal("protocol_missing", f"protocol {pid} of the journaled upload is no longer on the robot: upload "
                                          f"again. {_GETS}") from None
    why = _protocol_problem(p, res)
    if why:
        raise Refusal("protocol_mismatch", f"protocol {pid}: {why}. {_GETS}")
    runs = c.get("/runs", pageLength=LOOK).get("data") or []
    busy = [r for r in runs if active(r.get("status"))]
    if busy:
        raise Refusal("run_active", f"run {busy[0].get('id')} is {busy[0].get('status')} on the robot: let it end, or "
                                    f"stop it at the touchscreen. {_GETS}")
    ran = _unrecorded(ctx, runs, _pids(ctx) | {pid})
    if ran:
        raise Refusal("protocol_already_ran", f"{_outside(ctx, ran)}. {_GETS}")
    hist = _history(ctx, runs) if expected else None
    if hist:
        raise Refusal("history_rolled_over", f"{hist[0]}, so a run of this protocol may have started and dropped off "
                                             "the list, and a real dispatch could play the decision twice. This "
                                             "campaign cannot rule that out, so it makes no real run. If you know "
                                             f"from the bench that no run of this protocol started since "
                                             f"{_local(hist[1])}, {new_campaign(ctx['root'], ctx['campaign'])} (it "
                                             "gets its own protocol id and run list); if one may have started with "
                                             f"cells and kit reagents on the deck, the decision may have run: "
                                             f"{_repeat(ctx)}. {_GETS}")
    try:
        lpc = c.get(f"/runs/{lpc_run}").get("data") or {}
    except robot.RobotError as e:
        if e.status != 404:
            raise
        lpc = {}
    if lpc.get("protocolId") != pid:
        what = f"a run of protocol {lpc.get('protocolId')}" if lpc else "not on the robot"
        raise Refusal("lpc_wrong_protocol", f"--offsets-from-run {lpc_run} is {what}; name the run of {pid} on which "
                                            f"Labware Position Check was done in the App. {_GETS}")
    vals = {q.get("variableName"): q.get("value", q.get("default")) for q in lpc.get("runTimeParameters") or []}
    if expected and vals.get("dry_run", False) is not False:
        raise Refusal("lpc_dry_run_real", f"run {lpc_run} has Skip pauses (dry_run) {vals.get('dry_run')}, which the "
                                          "real run would copy and so skip the incubations: set it off in the App and "
                                          f"check the labware again. {_GETS}")
    bad = [f"{k} {vals.get(k)} (expected {expected[k]})" for k in ("mount", "lift_mm")
           if expected and vals.get(k) != expected[k]]
    if bad:
        raise Refusal("lpc_params_mismatch", f"run {lpc_run} has {', '.join(bad)}; a real run keeps the main run's. "
                                             f"{_GETS}")
    offs = [{"definitionUri": o.get("definitionUri"), "slot": robot.offset_slot(o)} for o in robot.offsets_to_copy(lpc)]
    return ident, (p.get("metadata") or {}).get("protocolName"), runs, vals, offs


def _offset_keys(offsets) -> set:
    """(definitionUri, slot) of each labware offset, as a run lists them or start_sent journals them."""
    return {(o.get("definitionUri"), o["slot"] if "slot" in o else robot.offset_slot(o)) for o in offsets or []
            if isinstance(o, dict)}


def _protocol_problem(p: dict, res: dict) -> str | None:
    name = (p.get("metadata") or {}).get("protocolName") or ""
    files = [f.get("name") for f in p.get("files") or [] if f.get("role") == "main"]
    if files != [res["protocol_file"]] or res["tag"] not in name:
        return f"the robot holds {files} named {name!r}, not {res['protocol_file']} with {res['tag']} in its name"
    return None


def _candidate(r: dict, pid, before: set, known: set) -> bool:
    return r.get("protocolId") == pid and r.get("id") not in known and (r.get("id") not in before
                                                                         or bool(r.get("startedAt")))


def _look(c, pid: str, before: set, known: set) -> tuple[list | None, list | None, str | None]:
    """After robot start, best effort: the runs of the protocol a reconcile would list, and every run listed."""
    try:
        runs = c.get("/runs", pageLength=LOOK).get("data") or []
    except (robot.RobotError, OSError, ValueError) as e:
        return None, None, f"no look at the robot's runs after robot start ({e})"
    new = [{"id": r.get("id"), "status": r.get("status")} for r in runs if _candidate(r, pid, before, known)]
    return new, runs, None


def _created(lines: list) -> str | None:
    return next((m.group(1) for m in map(_CREATED.match, lines) if m), None)


def _playing(ctx: dict, o: dict) -> str | None:
    """The run robot start reported PLAYING for dispatch o: created_run_id with rc 0, else its own PLAYING
    line (start_<dispatch_id>.txt is kept after a kill); listed by the robot or not."""
    ret = _returned(ctx, o) or {}
    if ret.get("rc") == 0 and ret.get("created_run_id"):
        return ret["created_run_id"]
    return next((m.group(1).rstrip(".") for m in map(_PLAYING.search, _said(ctx, o)) if m), None)


def _rolled_over(o: dict, runs: list) -> str | None:
    """Why the run list may no longer reach back to dispatch o: none of its runs_before is listed now (an empty
    runs_before counts too). Clock-free: no robot time and no run count is trusted. None while one is listed."""
    before = set(o.get("runs_before") or [])
    if before & {r.get("id") for r in runs}:
        return None
    return (f"none of the runs the robot listed before this dispatch is listed now ({len(runs)} listed)" if before
            else "this dispatch recorded no run listed before it")


def _said(ctx: dict, o: dict) -> list[str]:
    """robot start's lines for dispatch o: start_returned.printed, then start_<dispatch_id>.txt (kept after a kill)."""
    path = ctx["sdir"] / f"start_{o.get('dispatch_id')}.txt"
    lines = ((_returned(ctx, o) or {}).get("printed") or []) + (path.read_text("utf-8", "replace").splitlines()
                                                                 if path.is_file() else [])
    return [s for s in lines if isinstance(s, str)]


def _printed(ctx: dict, o: dict) -> list[str]:
    """Runs robot start itself named for dispatch o: start_returned.created_run_id and its "created run <id>" lines."""
    ret = _returned(ctx, o) or {}
    ids = [ret.get("created_run_id"), *(m.group(1) for m in map(_CREATED.match, _said(ctx, o)) if m)]
    return list(dict.fromkeys(i for i in ids if isinstance(i, str) and i))


def _made(ctx: dict, o: dict, fresh: bool = False) -> list[str]:
    """Runs dispatch o's own records name: the runs robot start printed, then start_returned.new_runs (with fresh,
    only those not listed before the dispatch)."""
    ret, before = _returned(ctx, o) or {}, set(o.get("runs_before") or []) if fresh else set()
    ids = [*_printed(ctx, o),
           *(x.get("id") for x in ret.get("new_runs") or [] if isinstance(x, dict) and x.get("id") not in before)]
    return list(dict.fromkeys(i for i in ids if isinstance(i, str) and i))


def _source(ctx: dict, o: dict, rid: str) -> str:
    """Where dispatch o's records name run rid: robot start's own output, or the look right after it."""
    return (f"robot start reported run {rid}" if rid in _printed(ctx, o) else
            f"the robot listed run {rid} right after this dispatch (robot start did not print it)")


def _outcome(ctx: dict, o: dict) -> str:
    """What the journal knows of robot start for open dispatch o."""
    ret, rid = _returned(ctx, o), next(iter(_made(ctx, o, fresh=True)), None)
    if ret is None:
        return "robot start was sent and its outcome was never recorded"
    return f"robot start returned rc {ret.get('rc')}" + (f", run {rid} created" if rid else "") + "; not reconciled yet"


def _stop(host: str, run_id: str) -> str:
    return f"python -m flexbench robot stop --host {host} --run {run_id} --go"


def _blocked(ctx: dict, o: dict, made: list, rolled: str | None) -> str | None:
    """Why --confirm-none cannot close open dispatch o, which has no candidate, and the way on; None when it can. A
    run the dispatch's records name is not listed then, so --confirm-run cannot close it either."""
    p = _playing(ctx, o)
    ids = list(dict.fromkeys([*made, *([p] if p else [])]))
    if ids:
        return (f"{'; '.join(_source(ctx, o, r) for r in ids)}, and the robot does not list it now, so neither "
                f"--confirm-none nor --confirm-run can close this dispatch: {_stuck(ctx, o)}")
    if rolled:
        return (f"{rolled}: a run this dispatch made may have dropped off the list, so --confirm-none cannot be "
                f"decided from here: {_stuck(ctx, o)}")
    return None


def _clash(ctx: dict, o: dict, runs: list, cands: list) -> tuple[str, str] | None:
    """(code, why) no run can close open dispatch o, failing closed; None when one can. Two or more runs of the
    protocol played after it (started candidates, and the run robot start reported PLAYING), the one that played is
    no longer listed, or robot start made another run (the run it printed; without one, the look right after it)."""
    played, made = _all_played(ctx, o, cands), _named(ctx, o)
    if len(played) > 1:
        return "played_twice", (f"runs {', '.join(played)} of this protocol played after this dispatch: the "
                                "decision may have played twice")
    if played and played[0] not in {r.get("id") for r in runs}:
        return "run_not_listed", f"robot start reported run {played[0]} PLAYING, and the robot does not list it now"
    if played and made and played[0] not in made:
        return "not_this_dispatch", (f"run {played[0]} started, but robot start made run {', '.join(made)}: run "
                                     f"{played[0]} was started outside this dispatch")
    return None


# ------------------------------------------------------------------ upload and dispatch
def upload(root, host, port, timeout, mode, wait=600.0) -> int:
    """robot.py upload of the engine-checked bytes, then GET /protocols/<id>: the main file name and the tag. 0 on the
    robot, analysis ok and verified; 1 otherwise."""
    if mode not in robot.MODES:
        raise Refusal("no_mode", f"upload needs --mode practice or --mode real. {_NS}")
    _gate(context(root), mode, False)                   # local refusals first, then again under the lock
    with _locked(step_dir(root, 1)):
        ctx = context(root)
        _gate(ctx, mode, False)
        sdir, res, sha, c = ctx["sdir"], ctx["resolved"], ctx["sha256"], robot.Client(host, port, timeout)
        ident = _guard(_checked_identity, c, ctx)
        journal_append(sdir, "upload_sent", mode=mode, protocol_file=ctx["protocol"].name, protocol_sha256=sha,
                       plan_sha256=ctx["plan_sha256"], evidence=ctx["evidence"], robot=ident)
        try:
            rc, lines, err = run_robot(["upload", ctx["protocol"], *_net(host, port, timeout), "--mode", mode,
                                        "--wait", wait], hide=_HIDE.match)
        except KeyboardInterrupt as e:
            journal_append(sdir, "upload_returned", rc=130, protocol_id=None, known=None, verified=False,
                           protocol_sha256=sha, printed=getattr(e, "printed", [])[-12:], error="interrupted")
            raise
        line = next((ln for ln in lines if _PROTO_ID.match(ln)), None)
        pid = _PROTO_ID.match(line).group(1) if line else None
        why = None if pid else "robot upload printed no protocol id"
        try:
            why = why or _protocol_problem(c.get(f"/protocols/{pid}").get("data") or {}, res)
        except (robot.RobotError, OSError, ValueError) as e:
            why = f"GET /protocols/{pid} failed ({e})"
        try:                            # the run list at upload: the rollover guard of a real dispatch reads it
            seen = c.get("/runs", pageLength=LOOK).get("data") or []
        except (robot.RobotError, OSError, ValueError):
            seen = None
        pids = _pids(ctx) | ({pid} if pid else set())
        journal_append(sdir, "upload_returned", rc=rc, protocol_id=pid, known=line and "already on the robot" in line,
                       verified=why is None, protocol_sha256=sha, printed=lines[-12:], error=err or why,
                       **_looked(seen, pids))
    if rc == 0 and why is None:
        d, vals, ran = shlex.quote(str(ctx["root"])), _main_values(ctx), _unrecorded(ctx, seen or [], pids)
        flags = (" --expect-mount <left or right> --expect-lift-mm <the main run's mm, 0 if it raised none>"
                 if mode == "real" and (ctx["campaign"].get("main") or {}).get("run_log") is None else "")
        if ran:
            _say(ctx, f"UPLOADED: protocol {pid} on {c.base} holds these bytes ({res['protocol_file']}).",
                 f"ENDED: {_outside(ctx, ran)}.")
            return 1
        _say(ctx, f"UPLOADED: protocol {pid} on {c.base} holds these bytes ({res['protocol_file']}; its name holds "
                  f"{res['tag']}).",
             "Next, in the App: Labware Position Check on a run of this protocol (do not press Start there), its "
             "parameters as the main run had them: " + (vals or "Pipette mount, Skip pauses off, Raise heights "
                                                                 "(the main run log init --main-log copied, else that "
                                                                 "run in the App)") + ".",
             f"Its run id: python -m flexbench robot runs --host {host} (the idle current run of this protocol, with "
             "its offsets).",
             f"Then (this moves the robot): python -m flexbench.followup_run dispatch --dir {d} --host {host} --mode "
             f"{mode} --offsets-from-run <LPC run id> --go --operator-ok {sha[:12]} --note \"<what you checked, in "
             f"your own words>\"{flags}",
             "Do not run robot start yourself: followup_run dispatch journals the start first; "
             + ("a real dispatch checks mount, lift and Skip pauses. A campaign gets one real dispatch, whatever "
                "becomes of it." if mode == "real" else
                "a practice dispatch does not check mount, lift or Skip pauses, a real one does."))
        return 0
    _say(ctx, f"upload NOT verified (robot upload rc {rc}): {err or why or 'see the robot output above'}")
    return 1


def _dispatch_id(ctx: dict) -> str:
    base = f"d-{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}-{ctx['resolved']['tag']}"
    used, did, k = {r.get("dispatch_id") for r in ctx["rows"]}, base, 1
    while did in used or (ctx["sdir"] / f"start_{did}.txt").exists():     # a second dispatch in the same second
        k += 1
        did = f"{base}-{k}"
    return did


def dispatch(root, host, port, timeout, mode, go, lpc_run, operator_ok, note, expect_mount=None,
             expect_lift_mm=None) -> int:
    """Dispatch. 0 robot start reported PLAYING (open until reconcile); 1 start failed or uncertain (open); 130
    interrupted (open); 2 refused with nothing sent, or robot start refused (rc 2) and no new run seen (closed). A
    real dispatch is the campaign's one: once its start_sent is journaled, no other dispatch goes."""
    if mode not in robot.MODES:
        raise Refusal("no_mode", f"dispatch moves the robot: it needs --mode practice or --mode real. {_NS}")
    if not go:
        raise Refusal("no_go", f"{mode.upper()} dispatch moves the robot: add --go to start it. {_NS}")
    if not operator_ok:
        raise Refusal("operator_ok_missing", "dispatch needs --operator-ok with the 12-character code of the deck "
                                             f"sheet, given once you have checked the deck against it. {_NS}")
    if len((note or "").split()) < 3:
        raise Refusal("note_missing", f"--note needs 3 or more words of your own: what you checked at the deck. {_NS}")
    ctx = context(root)             # the code is sha256[:12] of the engine-checked protocol, so it needs the records
    if operator_ok.strip().lower() != ctx["sha256"][:12]:
        raise Refusal("operator_ok_mismatch", f"--operator-ok {operator_ok} is not the code of the engine-checked "
                                              f"protocol {ctx['protocol'].name} (deck.txt prints it). {_NS}")
    _gate(ctx, mode, True)
    expected, source = _expected(ctx, mode, expect_mount, expect_lift_mm)
    short = _short(ctx, expected["lift_mm"]) if expected else None
    if short:
        made = float(ctx["resolved"].get("trough_lift_mm") or 0.0)
        raise Refusal("troughs_short", f"at Raise heights {expected['lift_mm']:g} mm ({source}) the trough loads of "
                                       f"this step's sheet, made for {made:g} mm, leave under 0.5 mm of liquid over "
                                       f"the tips at their last draws ({short}), so a real run would draw air there. "
                                       "The step is frozen at its first upload: "
                                       f"{new_campaign(ctx['root'], ctx['campaign'])}, with init --main-log <the main "
                                       "run's log, from robot pull>, so prepare loads the troughs for that height. "
                                       f"{_NS}")
    with _locked(ctx["sdir"]):
        ctx = context(root)
        up, sdir, res = _gate(ctx, mode, True), ctx["sdir"], ctx["resolved"]
        pid, c = up["protocol_id"], robot.Client(host, port, timeout)
        ident, name, runs, params, offs = _guard(_robot_checks, c, ctx, pid, lpc_run, expected)
        before, known, did, pids = [r.get("id") for r in runs], ctx["state"]["known_runs"], _dispatch_id(ctx), \
            _pids(ctx) | {pid}
        journal_append(sdir, "start_sent", dispatch_id=did, mode=mode, tag=res["tag"], protocol_id=pid,
                       protocol_name=name, protocol_sha256=ctx["sha256"], plan_sha256=ctx["plan_sha256"],
                       offsets_from_run=lpc_run, lpc_parameters=params, lpc_offsets=offs, expected_parameters=expected,
                       expected_from=source, operator_ok=ctx["sha256"][:12], note=note.strip(), robot=ident,
                       runs_before=before, step_runs=_step_runs(runs, pids), evidence=ctx["evidence"])
        skip = mode == "practice" and params.get("dry_run") is True
        low = _short(ctx, params.get("lift_mm")) if mode == "practice" else None
        _say(ctx, *([f"WARNING: LPC run {lpc_run} has Skip pauses on, and this practice run copies it: it will not "
                     "pause for the deck sheet's steps 4-6."] if skip else []),
             *([f"WARNING: at Raise heights {params.get('lift_mm')} mm the troughs as the sheet loads them run below "
                f"the tips at their last draws ({low}): a real dispatch at that height refuses (troughs_short)."]
               if low else []),
             f"dispatch {did}: start_sent is journaled; robot start runs once now and is never retried"
             + ("; this is the campaign's one real dispatch" if mode == "real" else ""))
        try:
            rc, lines, err = run_robot(["start", *_net(host, port, timeout), "--protocol-id", pid, "--mode", mode,
                                        "--offsets-from-run", lpc_run, "--go"], echo=sdir / f"start_{did}.txt")
        except KeyboardInterrupt as e:
            printed = getattr(e, "printed", [])
            journal_append(sdir, "start_returned", dispatch_id=did, rc=130, created_run_id=_created(printed),
                           new_runs=None, printed=printed[-12:], error="interrupted outside robot start")
            raise
        new, seen, look = _look(c, pid, set(before), known)
        journal_append(sdir, "start_returned", dispatch_id=did, rc=rc, created_run_id=_created(lines), new_runs=new,
                       printed=lines[-12:], error=err or look, **_looked(seen, pids))
        if rc == 2 and new == []:
            journal_append(sdir, "reconciled", dispatch_id=did, run_id=None, mode=mode, status=None, created_at=None,
                           started_at=None, by="robot start refused before any POST (rc 2); no new run seen",
                           **_looked(seen, pids))
            _say(ctx, f"dispatch {did} CLOSED: robot start refused before any POST and the robot shows no new run of "
                      f"this protocol: it made no run{_none_ran(ctx, {'mode': mode})}")
            return 2
    when = "the first pause is a good time" if rc == 0 and not skip else "now"
    _say(ctx, f"dispatch {did} stays OPEN (robot start rc {rc}{'; ' + err if err else ''}). Before anything else "
              f"({when}): python -m flexbench.followup_run reconcile --dir "
              f"{shlex.quote(str(ctx['root']))} --host {host}, then the same with --confirm-run <first {PREFIX_MIN}+ "
              "characters of the run id> once it matches the robot; pull and the report wait for it.")
    return rc if rc in (0, 130) else 1


# ------------------------------------------------------------------ reconcile, pull, status
def _deck(seen: set, planned: set) -> str:
    if not seen:
        return "no labware loaded yet (the run never started)"
    miss, extra = sorted(planned - seen, key=str), sorted(seen - planned, key=str)
    return (f"{len(seen & planned)} of {len(planned)} labware as planned"
            + ("; missing " + ", ".join(f"{s} {n}" for s, n in miss) if miss else "")
            + ("; not planned " + ", ".join(f"{s} {n}" for s, n in extra) if extra else ""))


def candidates(c, ctx: dict, open_row: dict, runs: list | None = None) -> list[dict]:
    """Runs of the journaled protocol made after the dispatch, plus runs listed before it that have started since;
    runs this journal reconciled are left out. Each with what the operator matches at the robot. GET only."""
    pid, before, known = open_row.get("protocol_id"), set(open_row.get("runs_before") or []), ctx["state"]["known_runs"]
    runs = (c.get("/runs", pageLength=LOOK).get("data") or []) if runs is None else runs
    said_ids = set(_printed(ctx, open_row))      # start_<dispatch_id>.txt is kept after a kill too
    name = robot.protocol_name(c, pid)
    return [_seen(ctx, r, robot.fetch_commands(c, r["id"])[0], name, robot.last_step(c, r["id"]), said_ids)
            for r in runs if _candidate(r, pid, before, known)]


def _seen(ctx: dict, r: dict, cmds: list, name: str, last_step, said_ids: set) -> dict:
    """What the operator matches at the robot for run r (GET /runs/<id> data) and its commands."""
    res, total = ctx["resolved"], ctx["engine"].get("pipetting_commands")
    seen = {((x.get("location") or {}).get("slotName"), x.get("loadName")) for x in r.get("labware") or []
            if "trash" not in str(x.get("loadName"))}
    done = sum(x.get("commandType") in ("aspirate", "dispense") and x.get("status") == "succeeded" for x in cmds)
    return {"id": r["id"], "status": r.get("status"), "current": bool(r.get("current")), "created": r.get("createdAt"),
            "started": r.get("startedAt"), "completed": r.get("completedAt"), "protocol_name": name,
            "tag_in_name": res["tag"] in name, "last_step": last_step,
            "pipetting": f"{done} of {'?' if total is None else total}",
            "deck": _deck(seen, {tuple(x) for x in res["deck"]}), "offsets": len(r.get("labwareOffsets") or []),
            "offset_keys": sorted(map(list, _offset_keys(r.get("labwareOffsets"))), key=str),
            "parameters": {p.get("variableName"): p.get("value", p.get("default")) for p in r.get("runTimeParameters")
                           or []}, "printed_by_start": r["id"] in said_ids}


def _listing(c, ctx: dict, o: dict) -> tuple[list, list]:
    _checked_identity(c, ctx)
    runs = c.get("/runs", pageLength=LOOK).get("data") or []
    return runs, candidates(c, ctx, o, runs)


def _returned(ctx: dict, o: dict) -> dict | None:
    return next((r for r in ctx["rows"] if r.get("event") == "start_returned"
                 and r.get("dispatch_id") == o.get("dispatch_id")), None)


def _show(ctx: dict, o: dict, runs: list, cands: list, made: list, rolled: str | None, host: str) -> None:
    ret, tag, listed = _returned(ctx, o), ctx["resolved"]["tag"], {r.get("id") for r in runs}
    _say(ctx, f"dispatch {o['dispatch_id']} OPEN since {_local(o.get('at'))}: {o.get('mode')} robot start of protocol "
              f"{o.get('protocol_id')}, " + (f"robot start rc {ret.get('rc')}" if ret else "outcome never recorded"))
    for x in cands:
        when = ("started" if x["started"] else "never started") + (", current run" if x["current"] else "")
        printed = "printed this run id" + ("" if ret else " before the interruption")
        _say(ctx, f"candidate {x['id']}",
             f"  protocol   \"{x['protocol_name']}\" (tag {tag}: {'yes' if x['tag_in_name'] else 'NO'})",
             f"  status     {x['status']} ({when})",
             f"  created    {_local(x['created'])}   started {_local(x['started'], '%H:%M:%S')}   completed "
             f"{_local(x['completed'], '%H:%M:%S')}",
             f"  last step  {x['last_step'] or '-'}", f"  pipetting  {x['pipetting']} commands done",
             f"  deck       {x['deck']}; {x['offsets']} labware offsets",
             "  parameters " + (", ".join(f"{k} {v if isinstance(v, str) else json.dumps(v)}"
                                          for k, v in x["parameters"].items()) or "-"),
             "  robot start " + (printed if x["printed_by_start"] else "did not print this run id"))
        if x["current"] and active(x["status"]):
            _say(ctx, f"  to stop it: the touchscreen, or {_stop(host, x['id'])}")
    for rid in made:
        if rid not in listed:
            _say(ctx, f"{_source(ctx, o, rid)}; the robot does not list it now")
    if rolled:
        _say(ctx, f"WARNING: {rolled}: a run this dispatch made may have dropped off the list.")


def _v(x) -> str:
    return x if isinstance(x, str) else json.dumps(x)


def _param_diff(o: dict, params: dict) -> list[str]:
    """The run parameters that differ from those dispatch o checked (the LPC run's; in real mode the expected)."""
    want = {**(o.get("lpc_parameters") or {}), **(o.get("expected_parameters") or {})}
    return [f"{k} {_v(params.get(k))} (dispatch checked {_v(v)})" for k, v in want.items() if params.get(k) != v]


def _named(ctx: dict, o: dict) -> list[str]:
    """The runs dispatch o's records say robot start made: the ids it printed, else the runs the look right after it
    listed (that look can also list a run someone else made meanwhile, so a printed id wins)."""
    return _printed(ctx, o) or _made(ctx, o)


def _all_played(ctx: dict, o: dict, cands: list) -> list[str]:
    """Runs of the protocol that played after dispatch o: the started candidates, and the run robot start reported
    PLAYING whether or not the robot still lists it."""
    p = _playing(ctx, o)
    return list(dict.fromkeys([x["id"] for x in cands if x["started"]] + ([p] if p else [])))


def _idle(host: str, rid: str) -> str:
    """What to do with an idle run of the protocol (made, never started): cancel it, never start it there."""
    return (f"Cancel it at the touchscreen ({_stop(host, rid)} also cancels it); never Start it there: a run starts "
            "only through followup_run dispatch")


def _prefix(flag: str, prefix: str) -> str:
    if len(prefix) < PREFIX_MIN:
        raise Refusal("prefix_short", f"{flag} {prefix!r} has {len(prefix)} characters; type the first "
                                      f"{PREFIX_MIN} or more of the run id. {_NS}")
    return prefix


def _runs(c, ctx: dict) -> list:
    _checked_identity(c, ctx)
    return c.get("/runs", pageLength=LOOK).get("data") or []


def reconcile(root, host, port, timeout, confirm_run=None, confirm_none=False) -> int:
    """GET requests only. 0 reconciled, or nothing open and no started run of the step's protocol
    unrecorded; 1 candidates (or such runs) listed, waiting for the operator, or a dispatch no run can close. Fail
    closed: --confirm-run takes the one run that played after the dispatch, or, when none played, a run that never
    started, and only one the robot lists now; --confirm-none only with no candidate, no run the dispatch's records
    name, and a run list that reaches back to the dispatch. Otherwise the dispatch stays OPEN for good."""
    ctx = context(root, need_check=False)
    _say(ctx, *_warning(ctx))
    if not ctx["state"]["open"]:
        if confirm_run is not None or confirm_none:
            raise Refusal("nothing_open", f"no dispatch is open, so there is nothing to confirm. {_NS}")
        return _nothing_open(ctx, robot.Client(host, port, timeout), host)
    prefix = _prefix("--confirm-run", confirm_run.strip()) if confirm_run is not None else ""
    with _locked(ctx["sdir"]):
        ctx = context(root, need_check=False)
        o, c = ctx["state"]["open"], robot.Client(host, port, timeout)      # read-only: GET or nothing
        if o is None:
            raise Refusal("nothing_open", f"the dispatch was reconciled meanwhile. {_NS}")
        runs, cands = _guard(_listing, c, ctx, o)
        made, rolled = _made(ctx, o), _rolled_over(o, runs)
        _show(ctx, o, runs, cands, made, rolled, host)
        if confirm_run is not None:
            return _confirm_run(ctx, o, prefix, runs, cands, host)
        if confirm_none:
            if cands:
                raise Refusal("candidates_exist", f"{len(cands)} candidate run(s) of this protocol are on the robot "
                                                  f"({', '.join(x['id'] for x in cands)}): confirm this dispatch's run "
                                                  f"with --confirm-run. {_GETS}")
            why = _blocked(ctx, o, made, rolled)
            if why:
                raise Refusal("run_created" if made or _playing(ctx, o) else "history_rolled_over", f"{why}. {_GETS}")
            journal_append(ctx["sdir"], "reconciled", dispatch_id=o["dispatch_id"], run_id=None, mode=o.get("mode"),
                           status=None, created_at=None, started_at=None, by="operator --confirm-none",
                           **_looked(runs, _pids(ctx) | {o.get("protocol_id")}))
            _say(ctx, f"RECONCILED: dispatch {o['dispatch_id']} made no run{_none_ran(ctx, o)}")
            return 0
    clash, played = _clash(ctx, o, runs, cands), _all_played(ctx, o, cands)
    why, idle = _blocked(ctx, o, made, rolled), [x["id"] for x in cands if x["status"] == IDLE]
    gone = [x["id"] for x in cands if not x["started"] and x["status"] != IDLE]
    n = len(cands)
    _say(ctx, f"{n} candidate{'' if n == 1 else 's'}. " + (
        f"ENDED: {clash[1]}, so no run can close this dispatch: {_stuck(ctx, o)}" if clash else
        f"Match run {played[0]} at the robot by protocol name and start time, then --confirm-run <first {PREFIX_MIN}+ "
        "characters>" + ("; cancel the idle run below first" if idle else "") if played else
        "Cancel the idle run below at the touchscreen, then reconcile again" if idle else
        f"No run played: --confirm-run <first {PREFIX_MIN}+ characters of {gone[-1]}> records that it never started"
        if gone else f"ENDED: {why}" if why else "If the robot shows no new run of this tag: --confirm-none"))
    for rid in idle:
        _say(ctx, f"An idle run (made, never started), {rid}: {_idle(host, rid)}; then reconcile again.")
    return 1


def _none_ran(ctx: dict, o: dict) -> str:
    """The end of the line that records a dispatch with no started run: what may come next."""
    return ("; a new dispatch is allowed." if o.get("mode") != "real" else
            f". It was this campaign's one real dispatch: to run the decision, "
            f"{new_campaign(ctx['root'], ctx['campaign'])}.")


def _real_ok(ctx: dict) -> bool:
    """A real run is still allowed: measured, a clean anchor, real tips, not spent, not frozen on other bytes."""
    try:
        _gate(ctx, "real", False)
    except Refusal:
        return False
    return True


def _nothing_open(ctx: dict, c, host: str) -> int:
    """Plain reconcile with no dispatch open: with a verified upload, GET the run list for started runs of the step's
    protocols that no reconciled row records (Run again, Start in the App, a pasted robot start)."""
    pids = _pids(ctx)
    runs = _guard(_runs, c, ctx) if pids else []
    ran = _unrecorded(ctx, runs, pids) if pids else []
    hist = None if ran or not pids or not _real_ok(ctx) else _history(ctx, runs)
    if ran:
        _say(ctx, f"nothing open, but ENDED: {_outside(ctx, ran)}.")
    elif hist:
        _say(ctx, f"nothing open, but {hist[0]}: a run of this protocol may have started and dropped off the list, so "
                  "a real dispatch refuses (history_rolled_over), with no override: this campaign makes no real run. "
                  f"If you know from the bench that no run of this protocol started since {_local(hist[1])}, "
                  f"{new_campaign(ctx['root'], ctx['campaign'])}.")
    else:
        _say(ctx, "nothing open: every dispatch of this step is reconciled" + (
            ", and the robot lists no other started run of this protocol." if pids else "."))
    return 1 if ran or hist else 0


def _confirm_run(ctx: dict, o: dict, prefix: str, runs: list, cands: list, host) -> int:
    """--confirm-run, failing closed: the one run that played after open dispatch o, or, when none played, a run that
    never started; one the robot lists now, with no idle run of the protocol left that could still be started."""
    clash = _clash(ctx, o, runs, cands)
    if clash:
        raise Refusal(clash[0], f"{clash[1]}, so no run can close this dispatch: {_stuck(ctx, o)}. {_GETS}")
    hits = [str(r.get("id")) for r in runs if str(r.get("id") or "").startswith(prefix)]
    if len(hits) > 1:
        raise Refusal("prefix_ambiguous", f"{prefix!r} matches {len(hits)} runs on the robot ({', '.join(hits)}): type "
                                          f"more characters. {_GETS}")
    x = next((x for x in cands if hits and x["id"] == hits[0]), None)
    if x is None:
        raise Refusal("prefix_unknown", f"{prefix!r} matches {'run ' + hits[0] if hits else 'no run the robot lists'}, "
                                        f"which is not a candidate of dispatch {o['dispatch_id']}. {_GETS}")
    played = _all_played(ctx, o, cands)
    if played and played[0] != x["id"]:
        raise Refusal("other_run_started", f"run {x['id']} never started, but run {played[0]} of this protocol started "
                                           "after this dispatch, so the decision played there: confirm that run. "
                                           f"{_GETS}")
    idle = [c["id"] for c in cands if c["status"] == IDLE]
    if idle:
        raise Refusal("run_idle", f"run {idle[0]} is idle (made, never started), and it could still be started: "
                                  f"{_idle(host, idle[0])}; then reconcile again. {_GETS}")
    want = o.get("lpc_offsets")
    short = sorted(_offset_keys(want) - {tuple(k) for k in x["offset_keys"]}, key=str) if want is not None else []
    made, off = x["id"] in _named(ctx, o), _param_diff(o, x["parameters"]) if x["started"] else []
    journal_append(ctx["sdir"], "reconciled", dispatch_id=o["dispatch_id"], run_id=x["id"], mode=o.get("mode"),
                   status=x["status"], created_at=x["created"], started_at=x["started"],
                   by=f"operator --confirm-run {prefix}",
                   seen={**{k: x[k] for k in ("tag_in_name", "deck", "pipetting", "last_step", "parameters",
                                              "offsets")}, "offsets_missing": [list(k) for k in short],
                         "made_by_robot_start": made, "parameters_differ": off},
                   **_looked(runs, _pids(ctx) | {o.get("protocol_id")}))
    if not x["started"]:
        _say(ctx, f"RECONCILED: the follow-up's Flex run is {x['id']} ({x['status']}, {o.get('mode')}), never started: "
                  f"nothing ran{_none_ran(ctx, o)}")
        return 0
    spends = "; this started real run spends the decision" if o.get("mode") == "real" else ""
    _say(ctx, f"RECONCILED: the follow-up's Flex run is {x['id']} ({x['status']}, {o.get('mode')}){spends}")
    if short:
        _say(ctx, f"WARNING: run {x['id']} has no labware offset for {', '.join(f'{u} in {s}' for u, s in short)} "
                  f"(LPC run {o.get('offsets_from_run')} had it): the report's execution section fails its offsets "
                  "check.")
    if not made:
        _say(ctx, f"WARNING: dispatch {o['dispatch_id']}'s records do not name run {x['id']} (robot start printed no "
                  "run id, and no look right after it listed one), so nothing shows that its operator OK, mount, "
                  "lift and Skip pauses checks came before this run started: the report's execution section fails its "
                  "dispatch check.")
    if off:
        _say(ctx, f"WARNING: run {x['id']} has {', '.join(off)}: the report's execution section fails its parameters "
                  "check.")
    _say(ctx, f"Follow it read-only: python -m flexbench robot watch --host {host} --run {x['id']} --out "
              f"{shlex.quote(str(ctx['sdir'] / 'runs'))}; when it has ended: python -m flexbench.followup_run pull "
              f"--dir {shlex.quote(str(ctx['root']))} --host {host}")
    return 0


def _reconciled_run(ctx: dict) -> str:
    st = ctx["state"]
    if st["open"] or not st["runs"]:
        why = f"dispatch {st['open']['dispatch_id']} is OPEN: reconcile it first" if st["open"] else \
            "no run is reconciled for this step"
        raise Refusal("not_reconciled", f"{why}. {_NS}")
    return st["run"]["run_id"]


def _pull_run(c, ctx: dict, run_id: str) -> tuple:
    _checked_identity(c, ctx)
    try:
        return robot.pull_run(c, run_id, ctx["sdir"] / "runs")
    except robot.RobotError as e:
        if e.status != 404:
            raise
        raise Refusal("run_not_listed", f"the robot does not list run {run_id} now (its history was cleared, or the "
                                        "run dropped off its list), so its log cannot be pulled: the report says the "
                                        f"run is not pulled. {_GETS}") from None


def pull(root, host, port, timeout) -> int:
    """robot.pull_run of the reconciled run into step-01/runs/. 0 saved, the run finished and its log complete;
    1 saved, not finished or incomplete, or a run of the protocol started outside dispatch was seen."""
    ctx = context(root, need_check=False)
    _say(ctx, *_warning(ctx))
    _reconciled_run(ctx)
    with _locked(step_dir(root, 1)):
        ctx = context(root, need_check=False)
        run_id, c = _reconciled_run(ctx), robot.Client(host, port, timeout)
        path, doc = _guard(_pull_run, c, ctx, run_id)
        st, complete = (doc.get("data") or {}).get("status"), (doc.get("pulled") or {}).get("complete") is True
        try:                        # a look at the run list: a run of the protocol started outside dispatch
            runs = c.get("/runs", pageLength=LOOK).get("data") or []
        except (robot.RobotError, OSError, ValueError):
            runs = None
        pids = _pids(ctx)
        journal_append(ctx["sdir"], "pulled", run_id=run_id, file=f"runs/{path.name}", sha256=sha256_file(path),
                       status=st, complete=complete, **_looked(runs, pids))
    done, ctx = st in robot.TERMINAL and complete, context(root, need_check=False)
    ran = _unrecorded(ctx, runs or [], pids)
    _say(ctx, f"PULLED run {run_id} ({st}, log {'complete' if complete else 'NOT complete'}) into {path}"
         + ("" if done else "; pull again once the run has ended"),
         *([f"next       ENDED: {_outside(ctx, ran)}."] if ran else [f"next       {_next(ctx)}"] if done else []))
    return 0 if done and not ran else 1


def _practice_end(ctx: dict, run: dict) -> str | None:
    """How the pulled practice run ended when not cleanly: its end state and failed commands, from its pulled
    log; None when it succeeded with no failed command."""
    p = next((p for p in reversed(ctx["state"]["pulled"]) if p.get("run_id") == run["run_id"]), {})
    try:
        doc = read_json(ctx["sdir"] / str(p.get("file")))
    except Refusal:
        return "with a log that cannot be read"
    cmds = (doc.get("commands") or {}).get("data") or []
    bad = sum(isinstance(c, dict) and c.get("status") == "failed" for c in cmds)
    end = (doc.get("data") or {}).get("status")
    return None if end == "succeeded" and not bad else f"{end}" + (f" with {bad} failed command(s)" if bad else "")


def _report_fail(ctx: dict) -> str | None:
    """The sections step-01/report.json gives FAIL (execution, QC), if it is there."""
    try:
        rep = read_json(ctx["sdir"] / "report.json")
    except Refusal:
        return None
    return " and ".join(n for k, n in (("execution", "execution"), ("qc", "QC"))
                        if (rep.get(k) or {}).get("verdict") == "FAIL") or None


def _next(ctx: dict) -> str:
    st, d, host, s1 = ctx["state"], shlex.quote(str(ctx["root"])), "--host <robot IP>", ctx["sdir"]
    run = st["run"]
    pulled = run and any(p.get("run_id") == run["run_id"] and p.get("complete") and p.get("status") in robot.TERMINAL
                         for p in st["pulled"])
    try:
        uploaded, frozen = _gate(ctx, "practice", True) is not None, False
    except Refusal as e:
        uploaded, frozen = False, e.code == "frozen"
    real = _real_ok(ctx)            # a real run is still allowed (measured, anchors, tips, not spent, not frozen)
    intake = (s1 / "intake.json").is_file() or (s1 / "FIXTURE_intake.json").is_file()
    practice = pulled and run.get("mode") == "practice" and real
    bad = _practice_end(ctx, run) if practice else None
    then = (f"the practice run ended {bad}: see python -m flexbench.followup_report --dir {d} (execution section), "
            "fix the cause, then run practice again (practice spends nothing; renew the tip columns it took)" if bad
            else "the practice run is done: renew the deck for the real run (deck.txt: Practice run, then the real "
                 f"run), then python -m flexbench.followup_run upload --dir {d} {host} --mode real, Labware Position "
                 "Check, and dispatch --mode real (deck.txt run steps 2-4), the campaign's one real dispatch")
    ran = _unrecorded(ctx, [], _pids(ctx)) if not st["open"] else []
    sent = _real_sent(ctx)
    ended = (_outside(ctx, ran) if ran else _used(ctx, sent) if sent and not st["open"] and not st["spent"] else None)
    fail = _report_fail(ctx) if st["spent"] else None
    reads = (f"python -m flexbench.followup fixture --plan {d}/step-01/plan.json --out {d}/step-01 --seed <n> (FIXTURE "
             "reads)" if ctx["evidence"] == "fixture" else
             f"read both NEW plates, then python -m flexbench.reader_packet --plan {d}/step-01/plan.json "
             f"--assay-plate-id <NEW id> --standards-plate-id <NEW id> --run-id {(run or {}).get('run_id')} --input "
             f"<export.csv> --out {d}/step-01/intake.json")
    return (f"python -m flexbench.followup_run reconcile --dir {d} {host}" if st["open"] else
            f"python -m flexbench.followup_run pull --dir {d} {host} (once the run has ended)"
            if run and run in st["started"] and not pulled else
            f"ENDED: {ended}" if ended else
            then if practice else
            reads if pulled and not intake and (run.get("mode") == "real" or ctx["evidence"] == "fixture") else
            f"step-01/report.json gives {fail} FAIL, and the decision is spent: {_repeat(ctx)}" if fail else
            f"python -m flexbench.followup_report --dir {d}" if pulled or st["spent"] else
            _redo(ctx) if ctx["unbound"] else
            "put back the protocol and plan.json bytes of the first upload, or "
            + new_campaign(ctx["root"], ctx["campaign"]) if frozen else
            f"python -m flexbench.followup check --dir {d}" if ctx["unchecked"] else
            f"python -m flexbench.followup_run upload --dir {d} {host} --mode practice" if not uploaded else
            "Labware Position Check in the App on a run of this protocol, then followup_run dispatch (deck.txt step 3)")


def status(root) -> int:
    """Local only: uploads, dispatches (open, or how each closed), runs, spent, the next command. 1 while a dispatch
    is open, else 0."""
    ctx = context(root, need_check=False)
    st, rows = ctx["state"], ctx["rows"]
    closed = {r.get("dispatch_id"): r for r in rows if r.get("event") == "reconciled"}
    out = [f"follow-up {ctx['resolved']['tag']} ({ctx['evidence']} evidence, {ctx['campaign']['purpose']} campaign): "
           f"{ctx['root']}", *_warning(ctx), f"uploads    {sum(r.get('event') == 'upload_returned' for r in rows)} "
           "returned; " + (f"verified: protocol {st['upload']['protocol_id']}" if st["upload"] else "none verified")]
    for s in (r for r in rows if r.get("event") == "start_sent"):
        r, did, mode = closed.get(s.get("dispatch_id")), s.get("dispatch_id"), s.get("mode")
        began = "started" if (r or {}).get("started_at") else "never started"
        out.append((f"dispatch {did} OPEN since {_local(s.get('at'))}: {_outcome(ctx, s)} ({mode})" if r is None else
                    f"dispatch {did} ({mode}): no run, by {r.get('by')}" if not r.get("run_id") else
                    f"dispatch {did} ({mode}): run {r['run_id']} ({r.get('status')}, {began}), by {r.get('by')}"))
    out += [f"pulled     {p.get('run_id')} ({p.get('status')}, log {'complete' if p.get('complete') else 'incomplete'})"
            f": {p.get('file')}" for p in st["pulled"]]
    sent = _real_sent(ctx)
    out.append("decision   " + (f"SPENT by the started real run {st['spent_by']['run_id']}" if st["spent"] else
                                "not spent (only a started real run spends it)")
               + ("; the campaign's one real dispatch is " + (f"{sent['dispatch_id']}" if sent else "not sent yet")))
    if st["open"]:                  # no run id guessed: another run of the protocol may be the one moving
        out.append("upload, dispatch and pull refuse until it is reconciled, and send nothing. To stop the robot: the "
                   f"touchscreen, or {_stop('<robot IP>', '<current run id>')}, the current run id from python -m "
                   "flexbench robot status --host <robot IP> (reconcile prints the stop line of the run it lists)")
    _say(ctx, *out, f"next       {_next(ctx)}")
    return 1 if st["open"] else 0


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.followup_run", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    d = argparse.ArgumentParser(add_help=False)
    d.add_argument("--dir", required=True, help="the campaign folder")
    net = argparse.ArgumentParser(add_help=False)
    net.add_argument("--host", required=True, help="robot IP address, or IP:PORT")
    net.add_argument("--port", type=int, default=robot.PORT, help=f"robot-server port (default {robot.PORT})")
    net.add_argument("--timeout", type=float, default=10.0, help="seconds to wait for each HTTP answer (default 10)")
    sub.add_parser("status", parents=[d], help="local only: uploads, dispatches, runs and the next command")
    s = sub.add_parser("upload", parents=[d, net], help="upload the engine-checked protocol and verify it")
    s.add_argument("--mode", type=str.lower, choices=robot.MODES, help="practice or real (required)")
    s.add_argument("--wait", type=float, default=600.0, help="seconds to wait for the robot's analysis (default 600)")
    s = sub.add_parser("dispatch", parents=[d, net], help="MOVES THE ROBOT: journal, then robot start once")
    s.add_argument("--mode", type=str.lower, choices=robot.MODES, help="practice or real (required)")
    s.add_argument("--offsets-from-run", required=True, metavar="LPC_RUN",
                   help="the run of this protocol on which Labware Position Check was done in the App")
    s.add_argument("--go", action="store_true", help="really start (required)")
    s.add_argument("--operator-ok", metavar="SHA12", help="the code on the deck sheet, once the deck matches it")
    s.add_argument("--note", help="3 or more words of your own: what you checked")
    s.add_argument("--expect-mount", choices=("left", "right"), help="real mode without a main run log: the mount")
    s.add_argument("--expect-lift-mm", type=float,
                   help="real mode without a main run log: the main run's lift in mm (0 if it raised none)")
    s = sub.add_parser("reconcile", parents=[d, net], help="GET only: list the candidate runs; confirm one, or none")
    g = s.add_mutually_exclusive_group()
    g.add_argument("--confirm-run", metavar="PREFIX", help=f"the first {PREFIX_MIN}+ characters of the run id")
    g.add_argument("--confirm-none", action="store_true", help="robot start made no run")
    sub.add_parser("pull", parents=[d, net], help="save the reconciled run's log into step-01/runs/")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "status":
            return status(a.dir)
        net_args = (a.dir, a.host, a.port, a.timeout)
        if a.cmd == "upload":
            return upload(*net_args, a.mode, a.wait)
        if a.cmd == "dispatch":
            return dispatch(*net_args, a.mode, a.go, a.offsets_from_run, a.operator_ok, a.note, a.expect_mount,
                            a.expect_lift_mm)
        if a.cmd == "reconcile":
            return reconcile(*net_args, a.confirm_run, a.confirm_none)
        return pull(*net_args)
    except Refusal as e:
        return refused(e)
    except KeyboardInterrupt:
        print(f"\ninterrupted. If robot start was sent, the dispatch stays OPEN: python -m flexbench.followup_run "
              f"status --dir {shlex.quote(a.dir)}, then reconcile.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
