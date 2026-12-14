"""Track H of the agent benchmark: hardware rounds of a frozen policy against the frozen expert.

By Di Hu.

A round compares 2 frozen liquid-class controllers on the real robot: the trained policy (flexbench.lhpolicy, the file
lhpolicy_trained.json, pinned by its sha256) and my expert class (lhmodel.EXPERT), on the same tasks, in
pairs. Everything is fixed before the first plate and written on the round sheet:
- the tasks: a uniform dye fill (100 uL, all 96 wells) and my dye plate (an 11-point 2-fold dilution in 8
  replicate rows, 100 uL per well, column 12 diluent only);
- the liquid classes of both arms (the policy's first-plate class: it sees no earlier plate of the round), each
  inside the action envelope, and their protocols (flexbench.lhproto) with sha256;
- 2 sessions at least 7 days apart, PAIRS_PER_SESSION pairs each, the 2 plates of a pair one after the other in an
  order fixed by a seeded draw (ABBA balance), tasks alternating;
- the operator present at the robot for every plate (a sign-off per plate), one reader file per plate;
- the bounded score of a plate: lhmodel.score's reward in [0, 1];
- the expert baseline pinned before the round: its predicted bounded score per task, with at least 20 percent
  headroom (1 - predicted score >= 0.2), else the task is not used;
- the statistics: paired differences (policy - expert) per pair, the mean with its 95 percent t interval.
Level 4 rule: at least 20 paired runs over 2 sessions at least 7 days apart, and the 95 percent interval above 0.
Until then the round reports "not enough data". A rehearsal in the twin is SIMULATED and never a hardware result.

  python -m flexbench.rounds sheet [--out DIR]       write the round sheet (JSON, CSV) and its protocols
  python -m flexbench.rounds rehearse [--out DIR]    a SIMULATED dress rehearsal of the sheet in the twin
  python -m flexbench.rounds score READER --task KEY --seconds S --tips N [--gain G] [--blank B]
                                                     the bounded score of 1 real plate from its reader file
  python -m flexbench.rounds analyze SHEET --days-apart D
                                                     paired statistics of a filled sheet (a reward per plate)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

from . import envelope as V
from . import lhenv as E
from . import lhmodel as M
from . import lhpolicy as P
from . import lhproto

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "out" / "agentbench" / "rounds"
PAIRS_PER_SESSION = 10
SESSIONS = (("session 1", 0), ("session 2", 7))          # (label, minimum days after session 1)
MIN_PAIRS = 20
MIN_DAYS_APART = 7
HEADROOM = 0.2
K_PIN = 16                 # noisy twin plates behind each pinned prediction
ORDER_SEED = 20260
REHEARSAL_SEED = 4243
SIM = "SIMULATED"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _rel(path) -> str:
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def tasks() -> dict[str, M.Task]:
    return {"uniform-dye-100": M.Task("uniform", "dye", 100.0, "plate96").validate(),
            "owner-dye-plate": E.HIDDEN_TASKS[0].validate()}


def arms(task: M.Task, policy_path=P.TRAINED_PATH) -> dict:
    """The 2 frozen liquid classes for a task: the expert's and the trained policy's first-plate class (guarded)."""
    pol = P.load(policy_path)
    lc, viol = V.guard(E.apply_residual(task, pol.act(E.observation(task, None)), M.EXPERT(task)), task)
    return {"expert": M.EXPERT(task), "policy": lc, "policy_clamped": viol}


def predicted_reward(task: M.Task, lc: M.LiquidClass, k: int = K_PIN) -> float:
    """The twin's predicted bounded score of a class (prior parameters, mean of k noisy plates). SIMULATED."""
    with np.errstate(all="ignore"):
        return round(float(np.mean([M.score(task, M.run_plate(task, lc, M.Theta.prior(), seed=100 + j))["reward"]
                                    for j in range(k)])), 4)


def order(n_pairs: int, seed: int) -> list[str]:
    """Which arm goes first in each pair: ABBA blocks, the block's start drawn with a fixed seed."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_pairs:
        first = "policy" if rng.random() < 0.5 else "expert"
        other = "expert" if first == "policy" else "policy"
        out += [first, other]
    return out[:n_pairs]


def sheet(out=OUT, policy_path=P.TRAINED_PATH) -> dict:
    """The round sheet, fixed before the round: tasks, both arms' classes and protocols, the pinned baseline, the
    plate order, the operator sign-offs and reader files to fill, and the analysis plan."""
    out = pathlib.Path(out)
    proto_dir = out / "protocols"
    proto_dir.mkdir(parents=True, exist_ok=True)
    pol_bytes = pathlib.Path(policy_path).read_bytes()
    plan, pinned, protocols = {}, {}, {}
    for key, task in tasks().items():
        a = arms(task, policy_path)
        exp_pred = predicted_reward(task, a["expert"])
        pinned[key] = {"label": SIM, "expert_predicted_reward": exp_pred,
                       "policy_predicted_reward": predicted_reward(task, a["policy"]),
                       "headroom": round(1.0 - exp_pred, 4), "headroom_ok": 1.0 - exp_pred >= HEADROOM}
        plan[key] = {"task": task.to_dict(), "label": task.label(), "policy_clamped_by_guard": a["policy_clamped"]}
        for arm in ("expert", "policy"):
            lc = a[arm]
            src = lhproto.render(task, lc, title=f"round {key} {arm}", note="Track H round sheet; practice the "
                                                                            "deck before the first plate")
            name = f"round_{key.replace('-', '_')}_{arm}.py"
            (proto_dir / name).write_text(src)
            protocols[f"{key}/{arm}"] = {"file": _rel(proto_dir / name), "sha256": _sha(src.encode()),
                                         "liquid_class": lc.to_dict()}
    use = [k for k in plan if pinned[k]["headroom_ok"]]
    plates = []
    for si, (label, days) in enumerate(SESSIONS):
        if not use:
            break
        per_task = -(-PAIRS_PER_SESSION // len(use))
        first = {key: order(per_task, ORDER_SEED + 100 * si + k) for k, key in enumerate(use)}
        for i in range(PAIRS_PER_SESSION):
            key = use[i % len(use)]                     # the tasks alternate; each task has its own ABBA order
            a = first[key][i // len(use)]
            arms_in_order = [a, "expert" if a == "policy" else "policy"]
            for j, arm in enumerate(arms_in_order):
                pid = f"s{si + 1}-p{i + 1:02d}"
                plates.append({"session": label, "pair": pid, "slot_in_pair": j + 1, "task": key, "arm": arm,
                               "protocol": protocols[f"{key}/{arm}"]["file"],
                               "protocol_sha256": protocols[f"{key}/{arm}"]["sha256"],
                               "reader_file": f"{pid}-{j + 1}-{arm}.csv", "operator_present": None,
                               "operator_signoff": None, "reward": None})
    doc = {"schema": "flexbench.round_sheet/1", "track": "H", "author": "Di Hu",
           "status": "fixed before the round; no plate run yet" if use else
                     f"no round: no task leaves {HEADROOM} headroom for the expert baseline",
           "compare": {"policy": {"file": _rel(policy_path), "sha256": _sha(pol_bytes), "kind": "ResidualPolicy, "
                                  "first-plate class (no earlier plate of the round seen)"},
                       "expert": {"what": "flexbench.lhmodel.EXPERT, my liquid-class doctrine",
                                  "sha256": _sha(pathlib.Path(M.__file__).read_bytes())}},
           "tasks": plan, "use": use, "protocols": protocols,
           "baseline_pinned_before_round": {"label": SIM, "rule": f"headroom = 1 - the expert's predicted bounded "
                                            f"score; a task is used when it is at least {HEADROOM}", "tasks": pinned,
                                            "model": M.MODEL_STATUS},
           "sessions": [{"session": s, "at_least_days_after_session_1": d} for s, d in SESSIONS],
           "operator": "present at the robot for every plate; signs each plate off (initials and time) on the sheet",
           "score": "the plate's bounded score: flexbench.lhmodel.score(task, plate)['reward'], from its reader file",
           "analysis": {"statistic": "paired difference per pair (policy reward - expert reward); mean and 95 "
                                     "percent t interval",
                        "level_4_rule": f"at least {MIN_PAIRS} paired runs over 2 sessions at least {MIN_DAYS_APART} "
                                        "days apart, and the 95 percent interval above 0",
                        "until_then": "not enough data"},
           "plates": plates}
    (out / "round_sheet.json").write_text(json.dumps(doc, indent=1) + "\n")
    with (out / "round_sheet.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "pair", "slot_in_pair", "task", "arm", "protocol", "protocol_sha256", "reader_file",
                    "operator_present", "operator_signoff", "reward"])
        for p in plates:
            w.writerow([p[k] if p[k] is not None else "" for k in ("session", "pair", "slot_in_pair", "task", "arm",
                                                                     "protocol", "protocol_sha256", "reader_file",
                                                                     "operator_present", "operator_signoff",
                                                                     "reward")])
    return doc


def plate_from_reader(task: M.Task, path, seconds: float = 0.0, tips_used: int = 0, gain: float = 1.0,
                      blank: float | None = None) -> M.PlateResult:
    """A real plate from its reader file (either CSV shape flexbench.ingest reads; flexbench.photo writes one from a
    plate image), in the twin's reading units: BLANK + (reading - the plate's blank) / the reader's gain. The blank is
    column 12 of a dilution, else the value given (a buffer-only well read the same way). The gain comes from
    calibrate.fit; 1.0 before the first fit. Volumes are unknown (NaN): only the reading is scored."""
    from . import calibrate as C
    obs = C.read_plate(path, task, M.EXPERT(task), None)
    sig = obs.grid()
    b = obs.blank() if blank is None else float(blank)
    sig = M.BLANK + (sig - b) / float(gain)
    nan = np.full((M.ROWS, M.COLS), np.nan)
    return M.PlateResult(task, M.EXPERT(task), nan, nan, sig, nan, nan, float(seconds), int(tips_used), "", {}, 0,
                         label="MEASURED (reader file)", model="reading only")


def reward_from_reader(task: M.Task, path, seconds: float, tips_used: int, gain: float = 1.0,
                       blank: float | None = None) -> dict:
    """The bounded score of a real plate (lhmodel.score on its reading; time and tips from its run record)."""
    with np.errstate(all="ignore"):
        sc = M.score(task, plate_from_reader(task, path, seconds, tips_used, gain, blank))
    return dict(sc, label="MEASURED (reader file)")


def t_interval(d) -> dict:
    return P._interval(np.asarray(d, dtype=float))


def analyze(doc: dict, days_apart: float | None = None, simulated: bool = False) -> dict:
    """Paired statistics of a sheet whose plates carry rewards; the level 4 verdict when the data allow one."""
    by_pair: dict = {}
    for p in doc["plates"]:
        if p.get("reward") is None:
            continue
        if not simulated and not p.get("operator_present"):
            continue
        by_pair.setdefault((p["session"], p["pair"]), {})[p["arm"]] = float(p["reward"])
    pairs = [(k, v["policy"] - v["expert"]) for k, v in by_pair.items() if {"policy", "expert"} <= set(v)]
    d = [x for _, x in pairs]
    sessions = sorted({k[0] for k, _ in pairs})
    iv = t_interval(d) if d else {"mean": None, "lo": None, "hi": None, "n": 0}
    enough = len(d) >= MIN_PAIRS and len(sessions) >= 2 and (days_apart is not None and days_apart >= MIN_DAYS_APART)
    if not enough:
        verdict = (f"not enough data: {len(d)} paired runs over {len(sessions)} sessions"
                   + ("" if days_apart is not None and days_apart >= MIN_DAYS_APART else
                      f" (sessions must be at least {MIN_DAYS_APART} days apart)"))
    elif simulated:
        above = iv["lo"] is not None and iv["lo"] > 0
        verdict = (f"SIMULATED rehearsal: the 95 percent interval is {'above' if above else 'not above'} 0; the same "
                   "numbers from the robot would " + ("" if above else "not ") + "meet the level 4 rule. A rehearsal "
                   "is never a hardware result")
    elif iv["lo"] is not None and iv["lo"] > 0:
        verdict = "level 4: the policy beats the frozen expert (95 percent interval above 0)"
    else:
        verdict = "no level 4: the 95 percent interval of the paired difference is not above 0"
    per_task = {}
    for key in sorted({p["task"] for p in doc["plates"]}):
        dk = [x for (s, pid), x in pairs if any(p["pair"] == pid and p["session"] == s and p["task"] == key
                                                 for p in doc["plates"])]
        if dk:
            per_task[key] = t_interval(dk)
    return {"label": SIM if simulated else "HARDWARE (filled sheet)", "pairs": len(d), "sessions": len(sessions),
            "days_apart": days_apart, "difference": iv, "per_task": per_task, "verdict": verdict,
            "level_4": verdict.startswith("level 4")}


def rehearse(out=OUT, policy_path=P.TRAINED_PATH) -> dict:
    """A SIMULATED dress rehearsal: the sheet run in the twin, each session on its own instrument draw (the robot
    drifts between sessions), every plate with its own noise; then the same analysis. Not a hardware result."""
    out = pathlib.Path(out)
    doc = sheet(out, policy_path)
    base = M.Theta.sample(np.random.default_rng([REHEARSAL_SEED, 1]))
    th = {}
    for si, (label, _d) in enumerate(SESSIONS):
        t = base.copy()
        z = np.random.default_rng([REHEARSAL_SEED, 2, si]).normal(0.0, 1.0, 2)
        t.k_flow = base.k_flow * math.exp(0.03 * z[0])
        t.evap_ul_min = base.evap_ul_min * math.exp(0.2 * z[1])
        th[label] = t
    lcs = {k: M.LiquidClass.from_dict(v["liquid_class"]) for k, v in doc["protocols"].items()}
    ts = tasks()
    plates = []
    with np.errstate(all="ignore"):
        for i, p in enumerate(doc["plates"]):
            task = ts[p["task"]]
            plate = M.run_plate(task, lcs[f"{p['task']}/{p['arm']}"], th[p["session"]],
                                seed=int(np.random.default_rng([REHEARSAL_SEED, 3, i]).integers(2 ** 31)))
            plates.append(dict(p, reward=round(float(M.score(task, plate)["reward"]), 5),
                               operator_present="stand-in (rehearsal)", operator_signoff="SIMULATED"))
    sim = dict(doc, status="SIMULATED dress rehearsal in the twin; not a hardware result", plates=plates)
    res = {"schema": "flexbench.round_rehearsal/1", "label": SIM, "track": "H",
           "note": "SIMULATED in the twin (model ASSUMED): checks the sheet, the order and the analysis end to end. "
                   "Not a hardware result; level 4 needs the filled sheet from the robot.",
           "baseline_pinned_before_round": doc["baseline_pinned_before_round"],
           "analysis": analyze(sim, days_apart=SESSIONS[1][1], simulated=True),
           "plates": [{k: p[k] for k in ("session", "pair", "task", "arm", "reward")} for p in plates]}
    (out / "rehearsal.json").write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.rounds", description="Track H: hardware round sheets")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, help_ in (("sheet", "write the round sheet and its protocols"),
                        ("rehearse", "a SIMULATED dress rehearsal of the sheet in the twin")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("--out", default=str(OUT))
        s.add_argument("--policy", default=str(P.TRAINED_PATH))
    s = sub.add_parser("score", help="the bounded score of 1 real plate from its reader file")
    s.add_argument("reader")
    s.add_argument("--task", required=True, choices=sorted(tasks()))
    s.add_argument("--seconds", type=float, required=True, help="the run's seconds (from its run record)")
    s.add_argument("--tips", type=int, required=True, help="tips the run used (from its run record)")
    s.add_argument("--gain", type=float, default=1.0, help="the reader's gain from calibrate.fit (default 1.0)")
    s.add_argument("--blank", type=float, help="the reader's blank for a uniform plate (a buffer-only well)")
    s = sub.add_parser("analyze", help="paired statistics of a filled sheet")
    s.add_argument("sheet")
    s.add_argument("--days-apart", type=float, required=True, help="days between the 2 sessions")
    a = ap.parse_args(argv)
    if a.cmd == "sheet":
        doc = sheet(pathlib.Path(a.out), a.policy)
        pins = doc["baseline_pinned_before_round"]["tasks"]
        print(f"{_rel(pathlib.Path(a.out) / 'round_sheet.json')}: {len(doc['plates'])} plates in "
              f"{len(SESSIONS)} sessions; expert pinned " + ", ".join(
                  f"{k} {v['expert_predicted_reward']} (headroom {v['headroom']})" for k, v in pins.items())
              + " [SIMULATED prediction]")
    elif a.cmd == "rehearse":
        res = rehearse(pathlib.Path(a.out), a.policy)
        an = res["analysis"]
        print(f"rehearsal: {an['pairs']} pairs, difference {an['difference']}, {an['verdict']} [SIMULATED, not a "
              "hardware result]")
    elif a.cmd == "score":
        sc = reward_from_reader(tasks()[a.task], a.reader, a.seconds, a.tips, a.gain, a.blank)
        print(json.dumps({k: sc[k] for k in ("label", "reward", "quality", "cv_pct", "bias_pct", "range_covered",
                                             "mean_abs_log2_error") if k in sc}, indent=1))
    else:
        doc = json.loads(pathlib.Path(a.sheet).read_text())
        res = analyze(doc, days_apart=a.days_apart)
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
