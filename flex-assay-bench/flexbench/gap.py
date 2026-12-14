"""Sim-to-real gap of the liquid-handling twin, fixed before any real run.

Dimensions and units (DIMS) are fixed here, before the first plate:
- volume_ul: mean delivered volume per well of a plate, uL (gravimetric, or dye calibrated against weighed
  standards);
- cv_pct: CV across the wells of one plate, percent;
- signal_rel: a plate's mean blank-subtracted reading relative to its reference (the top dilution point
  for a dilution, the expert plate of the same session for a uniform fill), unitless;
- seconds: robot time of the run, or per step as {step key: s}, s;
- log2_error and replicate_cv_pct: for serial dilutions, per point (lists), log2 units and percent.
DEFAULT_DIMS are all 6: a dimension with no data fails, so a twin never passes on what was not checked.
List and dict values compare element by element.

Tolerance: the spread of repeat real runs of the same condition across sessions (pooled standard
deviation of the runs about their condition mean). Gap per dimension = the twin's error (root mean square
over conditions of prediction minus the real mean) / that spread. A dimension passes when the one-sided
95 percent upper bound of its gap (bootstrap over sessions) is at most 1. Fewer than MIN_RUNS real runs
or fewer than MIN_SESSIONS sessions: not enough data, whatever the numbers say. agreement() checks the
command state and errors step by step (same commands, same errors at the same step key). Level 2c needs
every dimension and that agreement to pass.

Nothing here runs anything: compute() takes the twin's predictions and the real runs as numbers, and
runs_needed() names the plates to run (I run them; the twin never talks to a robot).
"""
from __future__ import annotations

import math

import numpy as np

DIMS = {
    "volume_ul": {"unit": "uL per well", "what": "mean delivered volume per well of the plate"},
    "cv_pct": {"unit": "percent", "what": "CV across the wells of the plate"},
    "signal_rel": {"unit": "fraction of the reference", "what": "mean blank-subtracted reading / reference"},
    "seconds": {"unit": "s", "what": "robot time of the run, or per step as {step key: s}"},
    "log2_error": {"unit": "log2 units", "what": "serial dilution: log2(measured / planned) per point, a list"},
    "replicate_cv_pct": {"unit": "percent", "what": "serial dilution: CV across replicate rows per point, a list"},
}
DEFAULT_DIMS = tuple(DIMS)
MIN_RUNS = 20
MIN_SESSIONS = 3
PASS_BOUND = 1.0


def _items(cond, value) -> list:
    """A value as (key, number) pairs: a number, a list (per point) or a dict (per step key)."""
    if value is None:
        return []
    if isinstance(value, dict):
        pairs = [((cond, str(k)), v) for k, v in value.items()]
    elif isinstance(value, (list, tuple, np.ndarray)):
        pairs = [((cond, i), v) for i, v in enumerate(value)]
    else:
        pairs = [((cond,), value)]
    out = []
    for k, v in pairs:
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            out.append((k, x))
    return out


def _gap(pred: dict, runs: list[dict], dim: str):
    """(gap, rms error, spread, conditions used) or None when there is nothing to compare. List and dict
    values compare element by element (each point or step is its own condition)."""
    by: dict = {}
    for r in runs:
        for k, x in _items(r["condition"], r.get(dim)):
            by.setdefault(k, []).append(x)
    want = {k: x for c, d in pred.items() for k, x in _items(c, d.get(dim))}
    errs, ss, dof = [], 0.0, 0
    for c, xs in by.items():
        m = float(np.mean(xs))
        if c in want:
            errs.append(want[c] - m)
        if len(xs) >= 2:
            ss += float(np.sum((np.array(xs) - m) ** 2))
            dof += len(xs) - 1
    if not errs or dof == 0:
        return None
    spread = math.sqrt(ss / dof)
    rms = math.sqrt(float(np.mean(np.square(errs))))
    return (rms / spread if spread > 0 else math.inf), rms, spread, len(errs)


def compute(twin_predictions: dict, real_runs: list[dict], dims=DEFAULT_DIMS, n_boot: int = 2000,
            seed: int = 0, step_agreement: dict | None = None) -> dict:
    """twin_predictions: {condition: {dim: value}} from the twin (made before the runs are seen);
    real_runs: [{"condition", "session", "day", <dim>: value, ...}], one entry per real plate;
    step_agreement: agreement() of the same runs. Level 2c passes only when every dimension and the step
    agreement pass; with the dimensions passing and no step agreement given, it is not decided.
    Returns the gap per dimension with its 95 percent upper bound, pass or fail, and the data status."""
    dims = tuple(dims)
    unknown = [d for d in dims if d not in DIMS]
    if unknown:
        raise ValueError(f"dimensions are fixed before any run: {tuple(DIMS)}; not {unknown}")
    runs = [r for r in real_runs if r.get("condition") is not None]
    sessions = sorted({str(r.get("session")) for r in runs})
    days = sorted({str(r.get("day")) for r in runs if r.get("day") is not None})
    enough = len(runs) >= MIN_RUNS and len(sessions) >= MIN_SESSIONS
    status = "ok" if enough else (f"not enough data: {len(runs)} runs over {len(sessions)} sessions "
                                  f"(need at least {MIN_RUNS} runs over {MIN_SESSIONS} sessions)")
    rng = np.random.default_rng([seed, 13])
    out = {"label": "MEASURED runs vs twin predictions", "status": status, "runs": len(runs),
           "sessions": len(sessions), "days": len(days), "dims": {}, "rule": "pass when the 95 percent upper "
           "bound of (twin error / spread of repeat real runs across sessions) is at most 1"}
    for d in dims:
        g = _gap(twin_predictions, runs, d)
        if g is None:
            out["dims"][d] = {"unit": DIMS[d]["unit"], "gap": None, "upper95": None, "pass": False,
                              "note": "no condition with both a prediction and repeat real runs"}
            continue
        gap, rms, spread, n_cond = g
        boots = []
        if len(sessions) >= 2:
            by_s = {s: [r for r in runs if str(r.get("session")) == s] for s in sessions}
            for _ in range(n_boot):
                pick = rng.choice(sessions, size=len(sessions), replace=True)
                sample = [r for s in pick for r in by_s[s]]
                gb = _gap(twin_predictions, sample, d)
                if gb is not None and math.isfinite(gb[0]):
                    boots.append(gb[0])
        upper = float(np.percentile(boots, 95)) if len(boots) >= 20 else math.inf
        out["dims"][d] = {"unit": DIMS[d]["unit"], "gap": round(gap, 4), "upper95": round(upper, 4)
                          if math.isfinite(upper) else None, "twin_rms_error": round(rms, 6),
                          "real_spread": round(spread, 6), "conditions": n_cond,
                          "pass": bool(enough and math.isfinite(upper) and upper <= PASS_BOUND)}
    out["dims_pass"] = bool(enough and all(v["pass"] for v in out["dims"].values()))
    out["step_agreement"] = step_agreement
    out["pass"] = bool(out["dims_pass"] and step_agreement is not None and step_agreement.get("pass"))
    if out["pass"]:
        out["level_2c"] = "twin within tolerance"
    elif out["dims_pass"] and step_agreement is None:
        out["level_2c"] = "not decided: the dimensions pass, but no step-by-step agreement was given"
    else:
        out["level_2c"] = "twin not yet within tolerance"
    return out


def runs_needed() -> dict:
    """The real plates that decide the gap: 3 sessions on 3 different days, 7 plates each (21 runs), uniform
    and dilution plates, each condition repeated across sessions so the spread is measurable. The twin's
    predictions for every condition are written down before session 1 (lhmodel.run_plate with the fitted
    Theta; conditions marked held_out are never used to fit it)."""
    plates = [
        {"condition": "U1", "task": "uniform dye 100 uL plate96", "settings": "expert", "purpose": "fit and repeat"},
        {"condition": "U1", "task": "uniform dye 100 uL plate96", "settings": "expert",
         "purpose": "repeat within the session (reader and plate-to-plate noise)"},
        {"condition": "U2", "task": "uniform dye 100 uL plate96", "settings": "expert with dispense 6 mm above the bottom",
         "purpose": "held out: dispense height effect"},
        {"condition": "U3", "task": "uniform water 50 uL plate96, weighed", "settings": "expert",
         "purpose": "absolute volume (gravimetric): the reading alone cannot give it"},
        {"condition": "D1", "task": "dye plate: 11-point 2-fold dilution, 8 rows, water column",
         "settings": "as committed (protocols/dye_96_p1000.py)", "purpose": "fit and repeat"},
        {"condition": "D2", "task": "dye plate", "settings": "expert class (lhmodel.EXPERT)",
         "purpose": "held out: in-liquid height and flows"},
        {"condition": "D3", "task": "dye plate", "settings": "maker defaults guarded (lhpolicy.naive)",
         "purpose": "held out: far from the expert"},
    ]
    sessions = [{"session": f"S{i}", "day_rule": rule, "plates": plates} for i, rule in
                ((1, "day 1"), (2, "a different day from S1"), (3, "a different day from S1 and S2"))]
    return {"runs": len(plates) * len(sessions), "sessions": sessions, "dims": DIMS,
            "rule": f"at least {MIN_RUNS} runs over {MIN_SESSIONS} sessions on different days; "
                    "same reagents lot, reader settings and plate type throughout"}



def agreement(twin_steps: list[dict], real_steps: list[dict]) -> dict:
    """Command state and error agreement, joined by step key: the same commands and the same errors at
    the same step. Each list holds {"step": key, "command": name, "error": None or text}. Passes only when
    every step matches and no step is missing on either side."""
    tw = {str(s["step"]): s for s in twin_steps}
    rl = {str(s["step"]): s for s in real_steps}
    keys = sorted(set(tw) | set(rl))
    bad = []
    for k in keys:
        a, b = tw.get(k), rl.get(k)
        if a is None or b is None:
            bad.append({"step": k, "twin": a, "real": b, "why": "missing on one side"})
        elif a.get("command") != b.get("command"):
            bad.append({"step": k, "twin": a.get("command"), "real": b.get("command"), "why": "different command"})
        elif bool(a.get("error")) != bool(b.get("error")) or (a.get("error") or "") != (b.get("error") or ""):
            bad.append({"step": k, "twin": a.get("error"), "real": b.get("error"), "why": "different error"})
    n = len(keys)
    return {"steps": n, "matched": n - len(bad), "agreement": round((n - len(bad)) / n, 4) if n else None,
            "mismatches": bad, "pass": bool(n and not bad)}
