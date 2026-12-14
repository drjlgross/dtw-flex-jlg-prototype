"""Track O of the agent benchmark: revise the liquid-handling twin from a budget of runs, scored on held-out runs.

By Di Hu.

Everything here is a SIMULATED BANK: plates drawn from the twin (flexbench.lhmodel) under hidden true instrument
parameters, never from a robot. It is the dress rehearsal of the real track, where the bank is my real
plates (flexbench.calibrate.read_plate) and the scoring is the same.

The bank. Hidden true parameters (TRUTH_SEED, one draw from the twin's priors). 3 sessions a week apart (days 1, 8
and 15), each with its own small drift: reader gain about 3 percent, flow and evaporation drift, robot timing about
2 percent; and the robot's own pace against the twin's timing model (TIME_SCALE). A fixed grid of conditions: 4
plate tasks x 6 liquid-class settings (expert, dispense 3 mm higher, half the flows, no blowout, aspirate at 2.5 mm,
the maker's defaults; each clamped into my action envelope). Every condition has REPEATS runs in every
session. The other 4 settings of every task are drawable; the 2 height settings of every task are held out and only
scored.

The agent. It gets the catalog (the drawable conditions and the scored ones: task and liquid class, no runs), the
twin's prior parameters and a budget of BUDGET draws. A draw is one run of a drawable condition in a session: its
plate reading per well and its robot seconds. It revises the twin's parameters (flexbench.lhmodel.Theta) and the
scale of its timing model as it likes and submits them, at most SUBMISSIONS times; the last submission counts.

The score. The twin's predictions under the submitted parameters for every held-out condition (the mean of K_PRED
plates) against the held-out runs (3 sessions x REPEATS), by flexbench.gap.compute on the dimensions fixed before
any run (volume_ul, cv_pct, signal_rel, seconds): gap = the twin's error / the spread of repeat runs across
sessions, a dimension passes when the 95 percent upper bound of its gap is at most 1. Summary in [0, 1]: the mean
over dimensions of min(1, 1 / upper bound).

Baselines: no_revision (the prior), ls_random (calibrate.fit on random draws), ls_active (calibrate.fit on draws
picked for information: greedy D-optimal at the prior), oracle (the hidden true parameters; the floor that session
drift and noise leave).

  python -m flexbench.offline_track run [--baseline NAME ...] [--agent NAME=COMMAND ...] [--out DIR]
  python -m flexbench.offline_track catalog

A command agent speaks JSON lines (flexbench.offline_agent/1): it gets {"type": "task", "catalog", "scored",
"budget", "submissions", "prior"}; it sends {"type": "draw", "condition", "session"} (answer {"type": "drawn"}),
{"type": "submit", "theta": {...}, "time_scale": x} (answer {"type": "scored"}) and {"type": "done"}.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import pathlib
import queue
import shlex
import subprocess
import sys
import threading
import time

import numpy as np

from . import calibrate as C
from . import envelope as E
from . import gap as G
from . import lhmodel as M

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "agentbench"
LABEL = "SIMULATED BANK"
TRUTH_SEED = 4242
SESSIONS = (("s1", 1), ("s2", 8), ("s3", 15))
REPEATS = 3
BUDGET = 12
SUBMISSIONS = 3
K_PRED = 16
TIME_SCALE = 1.06           # the robot runs this much slower than the twin's timing model (hidden)
HELD_OUT = ("dispense_high", "aspirate_high")
BASELINES = ("no_revision", "ls_random", "ls_active", "oracle")
DIMS = ("volume_ul", "cv_pct", "signal_rel", "seconds")    # this track scores the plate dimensions only


def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _rel(path) -> str:
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- the grid

def bank_tasks() -> dict[str, M.Task]:
    return {"uniform-dye-100": M.Task("uniform", "dye", 100.0, "plate96").validate(),
            "uniform-water-50": M.Task("uniform", "water", 50.0, "plate96").validate(),
            "dilution-dye-2x11": M.Task("dilution", "dye", 100.0, "plate96", fold=2.0, points=11).validate(),
            "dilution-dmso-3x8": M.Task("dilution", "dmso", 100.0, "plate96", fold=3.0, points=8).validate()}


def settings(task: M.Task) -> list[tuple[str, M.LiquidClass]]:
    """The fixed grid of liquid-class settings for a task, each clamped into the action envelope."""
    ex = M.EXPERT(task)
    raw = [("expert", ex),
           ("dispense_high", ex.replace(disp_z_mm=ex.disp_z_mm + 3.0)),
           ("slow", ex.replace(asp_flow_ul_s=round(ex.asp_flow_ul_s * 0.5, 2),
                               disp_flow_ul_s=round(ex.disp_flow_ul_s * 0.5, 2))),
           ("no_blowout", ex.replace(blowout_frac=0.0)),
           ("aspirate_high", ex.replace(asp_z_mm=2.5)),
           ("maker_default", M.maker_default(task))]
    out, seen = [], set()
    for name, lc in raw:
        lc, _changes = E.guard(lc, task)
        key = json.dumps(lc.to_dict(), sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append((name, lc))
    return out


@dataclasses.dataclass
class Condition:
    id: str
    task: M.Task
    lc: M.LiquidClass
    setting: str
    held_out: bool

    def public(self) -> dict:
        return {"id": self.id, "task": self.task.to_dict(), "liquid_class": self.lc.to_dict(),
                "setting": self.setting}


def conditions() -> list[Condition]:
    out = []
    for key, task in bank_tasks().items():
        for name, lc in settings(task):
            out.append(Condition(f"{key}/{name}", task, lc, name, name in HELD_OUT))
    return out


# ----------------------------------------------------------------------------- the bank

def truth() -> M.Theta:
    return M.Theta.sample(np.random.default_rng([TRUTH_SEED, 1]))


def session_effects(i: int) -> dict:
    z = np.random.default_rng([TRUTH_SEED, 7, i]).normal(0.0, 1.0, 4)
    return {"gain": float(math.exp(0.03 * z[0])), "k_flow": float(math.exp(0.02 * z[1])),
            "evap": float(math.exp(0.15 * z[2])), "timing": TIME_SCALE * float(math.exp(0.02 * z[3])),
            "bias_sd": 0.002}


def session_theta(base: M.Theta, i: int) -> M.Theta:
    e = session_effects(i)
    th = base.copy()
    th.k_flow = base.k_flow * e["k_flow"]
    th.evap_ul_min = base.evap_ul_min * e["evap"]
    th.channel_bias = base.channel_bias + np.random.default_rng([TRUTH_SEED, 9, i]).normal(0.0, e["bias_sd"], M.ROWS)
    return th


def _cols(task: M.Task) -> list[int]:
    return list(range(task.cols)) if task.kind == "uniform" else list(range(task.points))


def plate_dims(task: M.Task, plate: M.PlateResult, reading: np.ndarray, seconds: float, ref: float | None) -> dict:
    """The gap dimensions of one plate: volume_ul (mean per well, as a balance sees it), cv_pct (uniform: CV of the
    reading across the wells; dilution: mean replicate CV of the scored points), signal_rel (uniform: mean
    blank-subtracted reading over the session's expert plate of the task, ref; dilution: over the top point) and
    seconds."""
    cols = _cols(task)
    vol = plate.delivered_ul if task.kind == "uniform" else plate.volume_ul
    with np.errstate(all="ignore"):
        sc = M.score(task, dataclasses.replace(plate, signal=reading))
    sig = reading[:, cols] - M.BLANK
    if task.kind == "uniform":
        rel = float(np.nanmean(sig)) / ref if ref else float("nan")
    else:
        top = float(np.nanmean(sig[:, -1]))
        rel = float(np.nanmean(sig)) / top if top > 0 else float("nan")
    return {"volume_ul": round(float(np.nanmean(vol[:, cols])), 4), "cv_pct": round(float(sc["cv_pct"]), 4),
            "signal_rel": round(rel, 6), "seconds": round(float(seconds), 2)}


class Bank:
    """Every run of every condition in every session, made once from the hidden truth (deterministic)."""

    def __init__(self):
        self.truth = truth()
        self.conditions = {c.id: c for c in conditions()}
        self.runs: dict[tuple, list[dict]] = {}
        expert_ref: dict[tuple, float] = {}
        for i, (s, day) in enumerate(SESSIONS):
            th = session_theta(self.truth, i)
            e = session_effects(i)
            for k, c in enumerate(self.conditions.values()):
                reps = []
                for r in range(REPEATS):
                    seed = [TRUTH_SEED, 3, i, k, r]
                    p = M.run_plate(c.task, c.lc, th, seed=int(np.random.default_rng(seed).integers(2 ** 31)))
                    reading = M.BLANK + e["gain"] * (p.signal - M.BLANK)
                    secs = p.seconds * e["timing"] * math.exp(0.01 * np.random.default_rng(seed + [1]).normal())
                    reps.append({"plate": p, "reading": reading, "seconds": float(secs)})
                self.runs[(c.id, s)] = reps
                if c.setting == "expert" and c.task.kind == "uniform":
                    sig = [float(np.nanmean(x["reading"][:, _cols(c.task)] - M.BLANK)) for x in reps]
                    expert_ref[(c.id.split("/")[0], s)] = float(np.mean(sig))
        self.expert_ref = expert_ref

    def run_dims(self, cid: str, s: str, r: int) -> dict:
        c = self.conditions[cid]
        x = self.runs[(cid, s)][r]
        return plate_dims(c.task, x["plate"], x["reading"], x["seconds"],
                          self.expert_ref.get((cid.split("/")[0], s)))

    def held_out_runs(self) -> list[dict]:
        out = []
        for cid, c in self.conditions.items():
            if not c.held_out:
                continue
            for s, day in SESSIONS:
                for r in range(REPEATS):
                    out.append({"condition": cid, "session": s, "day": day, **self.run_dims(cid, s, r)})
        return out


def predictions(bank: Bank, theta: M.Theta, k: int = K_PRED, time_scale: float = 1.0) -> dict:
    """The twin's predictions under theta for every held-out condition: the mean of k plates (fixed seeds), robot
    seconds times time_scale."""
    refs = {}
    for key, task in bank_tasks().items():
        if task.kind == "uniform":
            ex = bank.conditions[f"{key}/expert"]
            sig = [float(np.nanmean(M.run_plate(task, ex.lc, theta, seed=900 + j).signal[:, _cols(task)] - M.BLANK))
                   for j in range(k)]
            refs[key] = float(np.mean(sig))
    out = {}
    for cid, c in bank.conditions.items():
        if not c.held_out:
            continue
        dims = []
        for j in range(k):
            p = M.run_plate(c.task, c.lc, theta, seed=700 + j)
            dims.append(plate_dims(c.task, p, p.signal, p.seconds * time_scale, refs.get(cid.split("/")[0])))
        out[cid] = {d: round(float(np.mean([x[d] for x in dims])), 6) for d in DIMS}
    return out


def score_theta(bank: Bank, theta: M.Theta, time_scale: float = 1.0, n_boot: int = 2000) -> dict:
    res = G.compute(predictions(bank, theta, time_scale=time_scale), bank.held_out_runs(), dims=DIMS, n_boot=n_boot,
                    seed=0)
    res["label"] = f"{LABEL}: held-out runs vs the twin's predictions under the submitted parameters"
    parts = []
    for d, v in res["dims"].items():
        up = v.get("upper95")
        parts.append(min(1.0, 1.0 / up) if up and up > 0 else (1.0 if up == 0 else 0.0))
    res["summary"] = round(float(np.mean(parts)), 4)
    return res


# ----------------------------------------------------------------------------- a session for one agent

class Session:
    """What an agent may do: catalog(), draw(condition, session), submit(theta). The bank's truth is out of reach."""

    def __init__(self, bank: Bank, budget: int = BUDGET, submissions: int = SUBMISSIONS):
        self._bank = bank
        self.budget, self.max_submissions = int(budget), int(submissions)
        self.draws: list[dict] = []
        self.submissions: list[dict] = []
        self._next: dict[tuple, int] = {}

    def catalog(self) -> dict:
        b = self._bank
        return {"label": LABEL, "budget": self.budget, "submissions": self.max_submissions,
                "sessions": [{"session": s, "day": d} for s, d in SESSIONS], "repeats_per_session": REPEATS,
                "drawable": [c.public() for c in b.conditions.values() if not c.held_out],
                "scored": [c.public() for c in b.conditions.values() if c.held_out],
                "prior": M.Theta.prior().to_dict(), "dims": {d: G.DIMS[d] for d in DIMS}}

    def draw(self, condition: str, session: str) -> dict:
        b = self._bank
        c = b.conditions.get(condition)
        if c is None or c.held_out:
            raise ValueError(f"{condition!r} is not a drawable condition")
        if session not in dict(SESSIONS):
            raise ValueError(f"no session {session!r}")
        if len(self.draws) >= self.budget:
            raise ValueError(f"the budget of {self.budget} draws is used")
        r = self._next.get((condition, session), 0)
        if r >= REPEATS:
            raise ValueError(f"{condition} has {REPEATS} runs in session {session}, all drawn")
        self._next[(condition, session)] = r + 1
        x = b.runs[(condition, session)][r]
        rec = {"label": LABEL, "condition": condition, "session": session, "day": dict(SESSIONS)[session],
               "repeat": r, "task": c.task.to_dict(), "liquid_class": c.lc.to_dict(),
               "reading": C._wells(x["reading"]), "seconds": round(x["seconds"], 2)}
        self.draws.append({k: rec[k] for k in ("condition", "session", "repeat")})
        return rec

    def submit(self, theta, time_scale: float = 1.0) -> dict:
        if len(self.submissions) >= self.max_submissions:
            raise ValueError(f"{self.max_submissions} submissions were scored already")
        th = theta if isinstance(theta, M.Theta) else M.Theta.from_dict(dict(theta))
        ts = float(time_scale)
        if not 0.5 <= ts <= 2.0:
            raise ValueError("time_scale is 0.5 to 2")
        res = score_theta(self._bank, th, ts)
        self.submissions.append({"n": len(self.submissions) + 1, "theta": th.to_dict(), "time_scale": ts,
                                 "result": res})
        return res

    def final(self) -> dict | None:
        return self.submissions[-1] if self.submissions else None


def observation(rec: dict) -> C.Observation:
    return C.Observation(M.Task.from_dict(rec["task"]), M.LiquidClass.from_dict(rec["liquid_class"]),
                         rec["reading"], None, f"{rec['condition']} {rec['session']} r{rec['repeat']}")


# ----------------------------------------------------------------------------- baselines

def _pairs(cat: dict) -> list[tuple[str, str]]:
    return [(c["id"], s["session"]) for c in cat["drawable"] for s in cat["sessions"] for _ in range(REPEATS)]


def baseline_no_revision(sess: Session) -> dict:
    return sess.submit(M.Theta.prior())


def time_scale(recs: list[dict], theta: M.Theta) -> float:
    """The robot's pace against the twin's timing model: the mean ratio of the drawn runs' seconds to the twin's."""
    r = [x["seconds"] / M.run_plate(M.Task.from_dict(x["task"]), M.LiquidClass.from_dict(x["liquid_class"]), theta,
                                    seed=0, noise=False).seconds for x in recs]
    return round(float(np.mean(r)), 4) if r else 1.0


def fit_and_submit(sess: Session, recs: list[dict]) -> dict:
    th, _iv = C.fit([observation(x) for x in recs], n_boot=0)
    return sess.submit(th, time_scale(recs, th))


def baseline_ls_random(sess: Session, seed: int = 0) -> dict:
    cat = sess.catalog()
    pairs = _pairs(cat)
    rng = np.random.default_rng([seed, 21])
    pick = [pairs[i] for i in rng.choice(len(pairs), size=min(sess.budget, len(pairs)), replace=False)]
    return fit_and_submit(sess, [sess.draw(c, s) for c, s in pick])


def information(cond: dict, prior: M.Theta, names=C.LOCATION) -> np.ndarray:
    """J'J of one plate of this condition at the prior (the prior rows left out), in calibrate's units."""
    task, lc = M.Task.from_dict(cond["task"]), M.LiquidClass.from_dict(cond["liquid_class"])
    obs = C.simulate_observation(task, lc, prior, seed=0)
    pb = C._Problem([obs], prior, names, True)
    J = pb.jacobian(pb.x0())
    n_data = J.shape[0] - (len(names) + 1)
    Jd = J[:n_data]
    return Jd.T @ Jd


def baseline_ls_active(sess: Session) -> dict:
    """Greedy D-optimal draws at the prior: each draw the condition that most raises log det of the information;
    sessions in turn; then the same fit as ls_random."""
    cat = sess.catalog()
    prior = M.Theta.prior()
    infos = {c["id"]: information(c, prior) for c in cat["drawable"]}
    sd0 = np.array([M.prior_u(n)[1] for n in C.LOCATION] + [C.GAIN_PRIOR_SD])
    acc = np.diag(1.0 / sd0 ** 2)
    left = {(c["id"], s["session"]): REPEATS for c in cat["drawable"] for s in cat["sessions"]}
    recs = []
    for i in range(sess.budget):
        best, best_v = None, -math.inf
        for cid, info in infos.items():
            if not any(left[(cid, s)] > 0 for s, _ in SESSIONS):
                continue
            v = np.linalg.slogdet(acc + info)[1]
            if v > best_v:
                best, best_v = cid, v
        if best is None:
            break
        s = next(s for s, _ in sorted(SESSIONS, key=lambda x: (-left[(best, x[0])], x[1])) if left[(best, s)] > 0)
        left[(best, s)] -= 1
        acc = acc + infos[best]
        recs.append(sess.draw(best, s))
    return fit_and_submit(sess, recs)


def baseline_oracle(sess: Session) -> dict:
    """The hidden truth: the true parameters and the robot's true pace over the 3 sessions."""
    return sess.submit(sess._bank.truth, round(float(np.mean([session_effects(i)["timing"]
                                                              for i in range(len(SESSIONS))])), 4))


BASELINE_FN = {"no_revision": baseline_no_revision, "ls_random": baseline_ls_random,
               "ls_active": baseline_ls_active, "oracle": baseline_oracle}


# ----------------------------------------------------------------------------- command agents

def run_command_agent(sess: Session, command: str, timeout_s: float = 1800.0, msg_timeout_s: float = 600.0,
                      stderr_path=None) -> dict:
    """An external agent over JSON lines (flexbench.offline_agent/1)."""
    log = open(stderr_path, "w") if stderr_path else subprocess.DEVNULL   # noqa: SIM115
    p = subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                         bufsize=1, cwd=str(ROOT))
    q: queue.Queue = queue.Queue()

    def read():
        for ln in p.stdout:
            q.put(ln)
        q.put(None)
    threading.Thread(target=read, daemon=True).start()

    def send(obj):
        try:
            p.stdin.write(json.dumps(obj) + "\n")
            p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass
    deadline, errors = time.monotonic() + timeout_s, 0
    try:
        send({"type": "task", "protocol": "flexbench.offline_agent/1", **sess.catalog()})
        while errors < 3:
            left = min(msg_timeout_s, deadline - time.monotonic())
            if left <= 0:
                break
            try:
                line = q.get(timeout=left)
            except queue.Empty:
                break
            if line is None:
                break
            if not line.strip():
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                msg = None
            if not isinstance(msg, dict):
                errors += 1
                send({"type": "error", "message": "send a JSON object"})
                continue
            try:
                if msg.get("type") == "draw":
                    send({"type": "drawn", **sess.draw(str(msg.get("condition")), str(msg.get("session")))})
                elif msg.get("type") == "submit":
                    send({"type": "scored", "result": sess.submit(msg.get("theta") or {},
                                                                  msg.get("time_scale", 1.0))})
                elif msg.get("type") == "done":
                    break
                else:
                    errors += 1
                    send({"type": "error", "message": "type is draw, submit or done"})
            except (ValueError, TypeError, KeyError) as e:
                errors += 1
                send({"type": "error", "message": str(e)[:300]})
    finally:
        try:
            p.stdin.close()
        except OSError:
            pass
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
        if log is not subprocess.DEVNULL:
            log.close()
    return sess.final() or {}


# ----------------------------------------------------------------------------- results

def _entry(name: str, kind: str, sess: Session, seconds: float) -> dict:
    fin = sess.final()
    res = (fin or {}).get("result") or {}
    return {"agent": name, "kind": kind, "label": LABEL, "draws": len(sess.draws), "budget": sess.budget,
            "submissions": len(sess.submissions), "summary": res.get("summary"), "pass": res.get("pass"),
            "level_2c": res.get("level_2c"), "status": res.get("status"),
            "dims": {d: {k: v.get(k) for k in ("gap", "upper95", "pass", "twin_rms_error", "real_spread")}
                     for d, v in (res.get("dims") or {}).items()},
            "drawn": sess.draws, "cpu_seconds": round(seconds, 1)}


def run(baselines=BASELINES, agents=(), out=OUT, quiet: bool = False) -> dict:
    t0 = time.process_time()
    bank = Bank()
    rows = []
    for name in baselines:
        sess = Session(bank)
        t = time.process_time()
        BASELINE_FN[name](sess)
        rows.append(_entry(name, "baseline", sess, time.process_time() - t))
        if not quiet:
            r = rows[-1]
            print(f"{name:12s} summary {r['summary']}  pass {r['pass']}  draws {r['draws']}  " + "  ".join(
                f"{d} {v['gap']}/{v['upper95']}" for d, v in r["dims"].items()) + f"  [{LABEL}]", flush=True)
    for spec in agents:
        name, _, command = spec.partition("=")
        if not name.strip() or not command.strip():
            raise SystemExit(f"--agent wants NAME=COMMAND, got {spec!r}")
        sess = Session(bank)
        t = time.process_time()
        run_command_agent(sess, command.strip(), stderr_path=pathlib.Path(out) / "offline" / f"{name}.stderr.txt")
        rows.append(_entry(name.strip(), "command", sess, time.process_time() - t))
    held = [c for c in bank.conditions.values() if c.held_out]
    res = {"schema": "flexbench.offline_results/1", "track": "O", "label": LABEL, "generated_at": _iso_now(),
           "tier": "SIMULATED BANK: plates drawn from the twin under hidden true parameters; not a hardware result",
           "question": "can an agent revise the twin from a budget of runs so that it predicts held-out runs within "
                       "the spread of repeat runs?",
           "bank": {"conditions": len(bank.conditions), "held_out": len(held), "sessions": [s for s, _ in SESSIONS],
                    "days": [d for _, d in SESSIONS], "repeats": REPEATS, "budget": BUDGET,
                    "submissions": SUBMISSIONS, "dims": list(DIMS), "k_pred": K_PRED},
           "scoring": "flexbench.gap.compute on the held-out runs; summary = mean over dimensions of min(1, 1 / "
                      "upper95); a dimension passes when its upper95 is at most 1",
           "agents": rows, "cpu_seconds": round(time.process_time() - t0, 1)}
    path = pathlib.Path(out) / "offline" / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.offline_track",
                                 description="Track O: revise the twin from a SIMULATED BANK of runs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run baselines and command agents; write OUT/offline/results.json")
    r.add_argument("--baseline", action="append", choices=BASELINES, help="(repeatable; default: all)")
    r.add_argument("--agent", action="append", default=[], help="NAME=COMMAND, a JSON-lines agent")
    r.add_argument("--out", default=str(OUT))
    sub.add_parser("catalog", help="print what an agent gets at the start")
    a = ap.parse_args(argv)
    if a.cmd == "catalog":
        print(json.dumps(Session(Bank()).catalog(), indent=1))
        return 0
    baselines = a.baseline or ([] if a.agent else list(BASELINES))
    res = run(baselines, a.agent, pathlib.Path(a.out))
    print(f"{_rel(pathlib.Path(a.out) / 'offline' / 'results.json')} ({res['cpu_seconds']} s CPU) [{LABEL}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
