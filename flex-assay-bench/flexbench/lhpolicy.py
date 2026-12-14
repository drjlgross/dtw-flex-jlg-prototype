"""Residual liquid-class policy, its baselines, training and evaluation. SIMULATED; model ASSUMED.

ResidualPolicy maps what it sees (task features and the previous plate's reading) linearly to a residual
on my expert liquid class; envelope.guard clamps whatever it proposes. It is trained with the
cross-entropy method (numpy) over episodes of lhenv.LiquidHandlingEnv: instruments and liquids drawn from
the twin's priors (domain randomisation), dev tasks only.

Baselines: expert() = my doctrine as written (lhmodel.EXPERT: the maker's flows, push-out 10 percent with no
cap); committed() = the settings the committed assay protocols use (flows from labware.FLOW, push-out capped
at 5 uL and none where the tip ends in the liquid); naive() = the maker's liquid-class defaults
(lhmodel.maker_default, guarded like everything else); oracle(theta) = the
best settings a search finds when the true parameters are known (an upper reference, not a policy anyone
can run). evaluate() reports paired differences against the expert and against committed() on the same
episodes (same instrument, liquid and plate noise) with a 95 percent t interval.

CLI (writes under out/lhpolicy/ unless told otherwise; nothing here talks to a robot):
  python -m flexbench.lhpolicy train    train on dev tasks and save the policy JSON
  python -m flexbench.lhpolicy eval     hidden tasks: expert vs naive vs policy vs oracle
  python -m flexbench.lhpolicy propose  the next real round as a sheet of settings inside the envelope
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import time

import numpy as np

from . import envelope
from . import lhenv as E
from . import lhmodel as M

LABEL = M.LABEL
ROOT = pathlib.Path(__file__).resolve().parent.parent
TRAINED_PATH = pathlib.Path(__file__).with_name("lhpolicy_trained.json")
OUT = ROOT / "out" / "lhpolicy"

FEATURES = ("bias", *E.TASK_FEATURES, "has_prev", "prev_bias", "prev_cv", "prev_column_trend",
            "prev_channel_spread")
N_FEAT = len(FEATURES)


def features(obs: np.ndarray) -> np.ndarray:
    """Compressed policy input: a constant, the task features and five numbers about the previous plate
    (scaled so typical values are near 1)."""
    o = np.asarray(obs, dtype=float)
    f = np.zeros(N_FEAT)
    f[0] = 1.0
    f[1:1 + E.N_TASK] = o[E.OBS["task"]]
    i = 1 + E.N_TASK
    f[i] = o[E.OBS["has_prev"]]
    if f[i] > 0:
        cols = o[E.OBS["columns"]]
        used = np.flatnonzero(cols != 0.0)
        f[i + 1] = 10.0 * o[E.OBS["bias"]]
        f[i + 2] = 10.0 * o[E.OBS["cv"]]
        if used.size >= 2:
            f[i + 3] = 10.0 * float(np.polyfit(np.arange(used.size), cols[used], 1)[0]) * used.size
        f[i + 4] = 10.0 * float(np.std(o[E.OBS["channels"]]))
    return np.clip(f, -5.0, 5.0)


class ResidualPolicy:
    """action = clip(W @ features(obs), -1, 1): a residual on EXPERT(task) in lhenv's units."""

    kind = "ResidualPolicy"

    def __init__(self, W=None, meta: dict | None = None):
        self.W = np.zeros((E.ACTION_DIM, N_FEAT)) if W is None else np.asarray(W, dtype=float).reshape(
            E.ACTION_DIM, N_FEAT)
        self.meta = meta or {}

    def act(self, obs, env=None) -> np.ndarray:
        return np.clip(self.W @ features(obs), -E.ACTION_LIMIT, E.ACTION_LIMIT)

    def to_dict(self) -> dict:
        return {"label": LABEL, "model": M.MODEL_STATUS, "kind": self.kind, "author": "Di Hu",
                "note": "trained in the twin on an ASSUMED model (no real plate fitted yet); the envelope guard "
                        "clamps every action",
                "features": list(FEATURES), "actions": list(E.ACTION_FIELDS), "step": E.STEP,
                "W": [[round(float(x), 6) for x in row] for row in self.W], "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "ResidualPolicy":
        if list(d["features"]) != list(FEATURES) or list(d["actions"]) != list(E.ACTION_FIELDS):
            raise ValueError("policy file was saved with other features or actions")
        return cls(d["W"], d.get("meta", {}))

    def save(self, path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1) + "\n")
        return path

    @classmethod
    def load(cls, path=TRAINED_PATH) -> "ResidualPolicy":
        return cls.from_dict(json.loads(pathlib.Path(path).read_text()))


def save(policy: ResidualPolicy, path) -> pathlib.Path:
    return policy.save(path)


def load(path=TRAINED_PATH) -> ResidualPolicy:
    return ResidualPolicy.load(path)


# ------------------------------------------------------------------ baselines


class _Fixed:
    def __init__(self, name: str, make):
        self.kind, self._make = name, make

    def act(self, obs, env) -> M.LiquidClass:
        return self._make(env.task)


def expert() -> _Fixed:
    """My expert liquid class, every plate."""
    return _Fixed("expert", M.EXPERT)


def _committed_class(task: M.Task) -> M.LiquidClass:
    """The settings the committed assay protocols use, on the expert's heights: labware.FLOW flows for water-like
    liquids, design._push_out (10 percent, 0.5 to 5 uL) where the dispense ends above the liquid, and no push-out
    where the tip ends in it (the carries of a dilution)."""
    from . import design, labware
    e = M.EXPERT(task)
    v = M.main_volume(task)
    liq = M.LIQUIDS[task.liquid]
    tip = M.tip_for(task, e)
    if liq["water_like"] and liq["maker"] is not None and tip in labware.FLOW:
        e = e.replace(asp_flow_ul_s=labware.FLOW[tip]["aspirate"], disp_flow_ul_s=labware.FLOW[tip]["dispense"])
    return e.replace(blowout_frac=0.0 if task.kind == "dilution" else round(design._push_out(v) / v, 4))


def committed() -> _Fixed:
    """The settings the committed assay protocols use (_committed_class): the baseline a trained policy has to
    beat, since the plain doctrine (expert()) leaves out the push-out cap and the slower flows."""
    return _Fixed("committed", _committed_class)


def naive() -> _Fixed:
    """The maker's liquid-class defaults without my doctrine (guarded like any other action)."""
    return _Fixed("naive", M.maker_default)


class Oracle:
    """Best static settings a search finds with the true Theta known (per task and instrument).
    Cross-entropy search on the residual, scored on `plates` noisy plates with their own seeds (common
    random numbers); the expert and the maker's defaults are in the first population, and the result is
    kept only if it beats the expert on the search plates."""

    kind = "oracle"

    def __init__(self, theta: M.Theta | None = None, iterations: int = 6, population: int = 16,
                 plates: int = 3, seed: int = 0):
        self.theta, self.iterations, self.population, self.plates, self.seed = theta, iterations, population, plates, seed
        self._cache: dict = {}

    def _value(self, env, task, theta, a, seeds) -> float:
        lc, _ = envelope.guard(E.apply_residual(task, a, env.expert(task)), task)
        return float(np.mean([M.score(task, M.run_plate(task, lc, theta, seed=s))["reward"] for s in seeds]))

    def search(self, env, task: M.Task, theta: M.Theta) -> np.ndarray:
        rng = np.random.default_rng([self.seed, 11])
        seeds = [int(x) for x in rng.integers(0, 2 ** 31 - 1, self.plates)]
        mean, std = np.zeros(E.ACTION_DIM), np.full(E.ACTION_DIM, 0.5)
        best_a, best_v = np.zeros(E.ACTION_DIM), self._value(env, task, theta, np.zeros(E.ACTION_DIM), seeds)
        v_expert = best_v
        n_elite = max(2, self.population // 4)
        for it in range(self.iterations):
            pop = np.clip(mean + std * rng.normal(size=(self.population, E.ACTION_DIM)), -1, 1)
            if it == 0:
                pop[0] = 0.0
                pop[1] = E.residual_of(task, M.maker_default(task))
            vals = np.array([self._value(env, task, theta, a, seeds) for a in pop])
            order = np.argsort(-vals)
            if vals[order[0]] > best_v:
                best_v, best_a = float(vals[order[0]]), pop[order[0]].copy()
            elite = pop[order[:n_elite]]
            mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.05
        return best_a if best_v > v_expert else np.zeros(E.ACTION_DIM)

    def act(self, obs, env) -> np.ndarray:
        theta = self.theta if self.theta is not None else env.theta
        key = (env.task, getattr(env, "episode_seed", None), id(theta))
        if key not in self._cache:
            self._cache = {key: self.search(env, env.task, theta)}
        return self._cache[key]


def oracle(theta: M.Theta | None = None, **kw) -> Oracle:
    """theta=None: the environment's true Theta for each episode (known to the oracle only)."""
    return Oracle(theta, **kw)


# ------------------------------------------------------------------ training


def _episode_returns(env, policy, seeds, tasks=None) -> np.ndarray:
    out = []
    for i, s in enumerate(seeds):
        t = None if tasks is None else tasks[i]
        out.append(env.run_episode(policy, int(s), t)["return"])
    return np.array(out)


def train_cem(env: E.LiquidHandlingEnv, iterations: int = 30, population: int = 32, seed: int = 0,
              batch: int = 10, elite_frac: float = 0.25, init_std: float = 0.3, valid_seeds=E.VALID_SEEDS,
              log=None) -> ResidualPolicy:
    """Cross-entropy method over W. Each iteration scores every candidate on the same `batch` dev episodes
    (fresh each iteration), refits a diagonal Gaussian to the elite, and scores the Gaussian's mean on the
    fixed validation episodes; the best validated mean is returned (the expert, all zeros, if nothing
    beats it). Episodes come from env.tasks only."""
    rng = np.random.default_rng([seed, 3])
    dim = E.ACTION_DIM * N_FEAT
    mean = np.zeros(dim)
    std = np.full(dim, init_std)
    std.reshape(E.ACTION_DIM, N_FEAT)[:, 1:] *= 0.5            # task and plate weights start tighter than biases
    n_elite = max(2, int(round(population * elite_frac)))
    valid = list(valid_seeds)
    t0 = time.time()
    base = _episode_returns(env, ResidualPolicy(), valid)
    best = {"iteration": -1, "valid": float(base.mean()), "W": np.zeros(dim)}
    history = [{"iteration": -1, "valid_mean_return": round(float(base.mean()), 5), "note": "expert"}]
    dev = np.array(E.DEV_SEEDS)
    for it in range(iterations):
        seeds = rng.choice(dev, size=batch, replace=False)
        pop = mean + std * rng.normal(size=(population, dim))
        pop[0] = mean
        vals = np.array([_episode_returns(env, ResidualPolicy(w), seeds).mean() for w in pop])
        order = np.argsort(-vals)
        elite = pop[order[:n_elite]]
        floor = 0.02 * (1.0 - it / max(iterations, 1)) + 0.005
        mean, std = elite.mean(axis=0), elite.std(axis=0) + floor
        v = float(_episode_returns(env, ResidualPolicy(mean), valid).mean())
        history.append({"iteration": it, "batch_best": round(float(vals[order[0]]), 5),
                        "batch_mean": round(float(vals.mean()), 5), "valid_mean_return": round(v, 5),
                        "seconds": round(time.time() - t0, 1)})
        if v > best["valid"]:
            best = {"iteration": it, "valid": v, "W": mean.copy()}
        if log:
            log(f"iteration {it + 1}/{iterations}: batch best {vals[order[0]]:.4f}, validation {v:.4f} "
                f"(expert {base.mean():.4f}), {time.time() - t0:.0f} s")
    meta = {"label": LABEL, "trained_on": [t.label() for t in env.tasks], "plates_per_episode": env.plates_per_episode,
            "iterations": iterations, "population": population, "batch": batch, "seed": seed,
            "best_iteration": best["iteration"], "valid_mean_return": round(best["valid"], 5),
            "valid_expert_return": round(float(base.mean()), 5), "seconds": round(time.time() - t0, 1),
            "history": history}
    return ResidualPolicy(best["W"].reshape(E.ACTION_DIM, N_FEAT), meta)


# ------------------------------------------------------------------ evaluation


def _interval(d: np.ndarray) -> dict:
    from scipy import stats
    n = len(d)
    m = float(np.mean(d))
    if n < 2:
        return {"mean": round(m, 5), "lo": None, "hi": None, "n": n}
    h = float(stats.t.ppf(0.975, n - 1) * np.std(d, ddof=1) / math.sqrt(n))
    return {"mean": round(m, 5), "lo": round(m - h, 5), "hi": round(m + h, 5), "n": n}


def compare(env: E.LiquidHandlingEnv, policies: dict, seeds, tasks=None) -> dict:
    """Run every policy on the same episodes (each task x each seed) and report mean returns and paired
    differences against the expert with 95 percent t intervals, overall and per task, and against the settings
    the committed protocols use (committed()), overall. SIMULATED."""
    tasks = tuple(tasks or env.tasks)
    eps = [(t, int(s)) for t in tasks for s in seeds]
    ret = {"expert": np.array([env.run_episode(expert(), s, t)["return"] for t, s in eps])}
    extra = {}
    for name, pol in policies.items():
        if name == "expert":
            continue
        rows = [env.run_episode(pol, s, t) for t, s in eps]
        ret[name] = np.array([r["return"] for r in rows])
        extra[name] = rows
    if "committed" not in ret:
        ret["committed"] = np.array([env.run_episode(committed(), s, t)["return"] for t, s in eps])
    out = {"label": LABEL, "model": M.MODEL_STATUS, "status": E.STATUS, "n_episodes": len(eps),
           "plates_per_episode": env.plates_per_episode, "tasks": [t.label() for t in tasks], "seeds": list(seeds),
           "policies": {}}
    for name, r in ret.items():
        d = r - ret["expert"]
        per = {}
        for t in tasks:
            idx = [i for i, (tt, _) in enumerate(eps) if tt == t]
            per[t.label()] = {"mean_return": round(float(r[idx].mean()), 5), "diff_vs_expert": _interval(d[idx])}
        out["policies"][name] = {"mean_return": round(float(r.mean()), 5), "diff_vs_expert": _interval(d),
                                 "diff_vs_committed": _interval(r - ret["committed"]), "per_task": per}
        if name in extra:
            viol = sum(len(i["violations"]) > 0 for row in extra[name] for i in row["infos"])
            out["policies"][name]["plates_clamped_by_guard"] = int(viol)
    return out


def evaluate(env: E.LiquidHandlingEnv, policy, seeds, tasks=None) -> dict:
    """Paired differences of one policy against the expert on the same episodes, 95 percent interval."""
    res = compare(env, {"policy": policy}, seeds, tasks)
    p = res["policies"]["policy"]
    return {"label": LABEL, "model": M.MODEL_STATUS, "n_episodes": res["n_episodes"],
            "mean_return": p["mean_return"], "expert_mean_return": res["policies"]["expert"]["mean_return"],
            "diff_vs_expert": p["diff_vs_expert"], "committed_mean_return": res["policies"]["committed"]["mean_return"],
            "diff_vs_committed": p["diff_vs_committed"], "per_task": p["per_task"]}


# ------------------------------------------------------------------ the next real round


def grid(values: dict) -> np.ndarray:
    """well -> reading (as ingest.read_plate_csv returns it) to an 8 x 12 array, NaN where missing."""
    sig = np.full((M.ROWS, M.COLS), np.nan)
    for w, v in values.items():
        w = w.strip().upper()
        r, c = "ABCDEFGH".index(w[0]), int(w[1:]) - 1
        if 0 <= c < M.COLS:
            sig[r, c] = float(v)
    return sig


def measured_summary(task: M.Task, values: dict) -> dict:
    """A measured plate as the policy sees it. A real reader has its own gain, unknown until calibrate.fit
    has seen plates, so the reading is normalised to the plate itself: uniform fills to the plate median,
    dilutions (blank = column 12) to the median ratio of measured to planned concentration over the points
    the reading can score. The bias is therefore reported as 0 (unknown); the column and channel patterns
    and the CV are kept."""
    sig = grid(values)
    col = np.zeros(M.COLS)
    if task.kind == "uniform":
        s = sig[:, :task.cols]
        rel = s / np.nanmedian(s) - 1.0
        col[:task.cols] = np.nanmean(rel, axis=0)
        cv = float(np.nanstd(s, ddof=1) / np.nanmean(s))
    else:
        blank = float(np.nanmedian(sig[:, M.COLS - 1]))
        c = sig[:, :task.points] - blank
        want = M.expected_conc(task)
        q = M.quantifiable(task)
        scale = float(np.nanmedian(np.nanmedian(c[:, q], axis=0) / want[q]))
        rel = np.clip(c / (scale * want) - 1.0, -1.0, 3.0)
        col[:task.points] = np.where(q, np.nanmean(rel, axis=0), 0.0)
        cv = float(np.nanmean(np.nanstd(c[:, q], axis=0, ddof=1) / np.abs(np.nanmean(c[:, q], axis=0))))
        rel = rel[:, q]
    return {"column_mean": np.nan_to_num(col), "channel_mean": np.nan_to_num(np.nanmean(rel, axis=1)),
            "cv": cv if math.isfinite(cv) else 1.0, "bias": 0.0}


def propose(policy, tasks, out_dir, measured: dict | None = None, protocols: bool = False) -> dict:
    """The next real round: for each task, the expert's settings and the policy's settings (guarded), with
    the envelope's limits and the twin's SIMULATED prediction for each, as JSON and CSV sheets for me
    to run with water or dye. Optionally writes the protocols (checked with opentrons_simulate, locally).
    Never sends anything to a robot."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = E.LiquidHandlingEnv(tasks)
    rows, plates = [], []
    for i, task in enumerate(tasks):
        env.reset(seed=0, task=task)
        summ = measured_summary(task, measured[task.label()]) if measured and task.label() in measured else None
        obs = E.observation(task, summ)
        a = policy.act(obs, env)
        lc_p, viol = env.liquid_class(a)
        lc_e = M.EXPERT(task)
        limits = {r["field"]: r for r in envelope.describe(task, lc_p)}
        for who, lc in (("expert", lc_e), ("policy", lc_p)):
            pred = [M.score(task, M.run_plate(task, lc, M.Theta.prior(), seed=s)) for s in range(8)]
            name = f"round_plate{len(plates) + 1}_{who}"
            entry = {"plate": len(plates) + 1, "task": task.label(), "settings": who, "lc": lc.to_dict(),
                     "guard_changes": viol if who == "policy" else [],
                     "twin_prediction": {"label": LABEL, "model": M.MODEL_STATUS,
                                         "reward": round(float(np.mean([p["reward"] for p in pred])), 4),
                                         "cv_pct": round(float(np.mean([p["cv_pct"] for p in pred])), 3),
                                         "bias_pct": round(float(np.mean([p["bias_pct"] for p in pred])), 3),
                                         "seconds": round(float(np.mean([p["seconds"] for p in pred])), 1)}}
            if protocols:
                from . import lhproto
                entry["protocol"] = lhproto.write(task, lc, out_dir / f"{name}.py")
            plates.append(entry)
            for f, v in lc.to_dict().items():
                lim = limits.get(f)
                rows.append({"plate": entry["plate"], "task": task.label(), "settings": who, "field": f, "value": v,
                             "min": lim["min"] if lim else "", "max": lim["max"] if lim else "",
                             "limit_source": lim["source"] if lim else "allowed: true or false"})
    sheet = {"label": LABEL, "model": M.MODEL_STATUS,
             "what": "Next real round: run each plate with water or dye, read it, and save the reading as a CSV. "
                     "Paired plates (expert and policy) on the same day, same reagents.",
             "inside_envelope": True, "policy": getattr(policy, "kind", "policy"), "plates": plates}
    (out_dir / "proposal.json").write_text(json.dumps(sheet, indent=1) + "\n")
    with open(out_dir / "proposal.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return sheet


# ------------------------------------------------------------------ CLI


def _print(msg: str) -> None:
    print(msg, flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m flexbench.lhpolicy", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="train the residual policy on dev tasks (SIMULATED)")
    tr.add_argument("--iterations", type=int, default=30)
    tr.add_argument("--population", type=int, default=32)
    tr.add_argument("--batch", type=int, default=12)      # the committed policy was trained with 12
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--out", default=str(OUT / "policy.json"))
    ev = sub.add_parser("eval", help="hidden tasks: expert vs naive vs policy vs oracle (SIMULATED)")
    ev.add_argument("--policy", default=str(TRAINED_PATH))
    ev.add_argument("--seeds", type=int, default=len(E.HIDDEN_SEEDS))
    ev.add_argument("--no-oracle", action="store_true")
    ev.add_argument("--out", default=str(OUT / "eval.json"))
    pr = sub.add_parser("propose", help="write the next real round as a sheet of settings inside the envelope")
    pr.add_argument("--policy", default=str(TRAINED_PATH))
    pr.add_argument("--task", choices=["dye", "hidden"], default="dye",
                    help="dye: my dye plate; hidden: every hidden task")
    pr.add_argument("--measured", default=None, help="CSV of the last real plate of the dye task (ingest format)")
    pr.add_argument("--protocols", action="store_true", help="also write the protocols (opentrons_simulate, local)")
    pr.add_argument("--out", default=str(OUT / "proposal"))
    a = ap.parse_args(argv)
    if a.cmd == "train":
        env = E.LiquidHandlingEnv(E.DEV_TASKS, seed=a.seed)
        pol = train_cem(env, a.iterations, a.population, a.seed, batch=a.batch, log=_print)
        path = pol.save(a.out)
        _print(f"SIMULATED: saved {path} (validation {pol.meta['valid_mean_return']:.4f} vs expert "
               f"{pol.meta['valid_expert_return']:.4f})")
        return 0
    if a.cmd == "eval":
        env = E.LiquidHandlingEnv(E.HIDDEN_TASKS)
        pols = {"naive": naive(), "policy": load(a.policy)}
        if not a.no_oracle:
            pols["oracle"] = oracle()
        t0 = time.time()
        res = compare(env, pols, E.HIDDEN_SEEDS[:a.seeds])
        res["seconds"] = round(time.time() - t0, 1)
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n")
        _print(f"SIMULATED, hidden tasks, {res['n_episodes']} paired episodes (model ASSUMED):")
        for name, p in res["policies"].items():
            d = p["diff_vs_expert"]
            ci = f"[{d['lo']:+.4f}, {d['hi']:+.4f}]" if d["lo"] is not None else ""
            c = p["diff_vs_committed"]
            cc = f"[{c['lo']:+.4f}, {c['hi']:+.4f}]" if c["lo"] is not None else ""
            _print(f"  {name:9s} mean reward {p['mean_return']:.4f}  vs expert {d['mean']:+.4f} {ci}  "
                   f"vs committed {c['mean']:+.4f} {cc}")
        _print(f"wrote {out}")
        return 0
    if a.cmd == "propose":
        pol = load(a.policy) if pathlib.Path(a.policy).exists() else expert()
        tasks = [E.HIDDEN_TASKS[0]] if a.task == "dye" else list(E.HIDDEN_TASKS)
        measured = None
        if a.measured:
            from .ingest import read_plate_csv
            measured = {E.HIDDEN_TASKS[0].label(): read_plate_csv(pathlib.Path(a.measured))}
        sheet = propose(pol, tasks, a.out, measured=measured, protocols=a.protocols)
        _print(f"SIMULATED predictions; wrote {a.out}/proposal.json and proposal.csv ({len(sheet['plates'])} plates). "
               "Nothing was sent to a robot.")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
