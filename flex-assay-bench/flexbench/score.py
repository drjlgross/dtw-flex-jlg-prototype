"""Score a decision against the hidden cause.

- fault_call: the genuine / handling_error call is right.
- localization: F1 of suspect wells against the wells the fault materially changed.
- next_choice: after a fault, repeating a materially changed well; when genuine,
  testing a new concentration.
- recovery: refit the focal compound with the policy's exclusions plus its one
  extra experiment; 1 if EC50 is within 0.5 log units AND Emax within 0.2 of the
  truth, 0.5 if one of the two, else 0.
"""
from __future__ import annotations

import math
import random

from . import analyze, pharm

EC50_TOL_LOG = 0.5
EMAX_TOL = 0.2


def extra_well_response(case: dict, compound: str, final_uM: float, rng: random.Random) -> float:
    """Simulate one fresh, fault-free well and read it out in the same units."""
    plan, hidden = case["plan"], case["hidden"]
    t = hidden["truths"].get(compound)
    resp = pharm.response(t, final_uM) if t else 0.0
    cells = 1.0 + rng.gauss(0, 0.02)
    assay = plan["assay"]
    if assay == "barr":
        return pharm.lum_rlu(cells, 1.0, resp) * (1 + rng.gauss(0, pharm.LUM_CV))
    an = pharm.analyte_nM(assay, cells, resp, 1.0)
    ratio = pharm.htrf_ratio(assay, an, 1.0) * (1 + rng.gauss(0, pharm.READ_CV * 1.4))
    sc = hidden.get("std_curve") or {}
    if sc.get("ok"):
        return min(pharm.inverse_4pl(ratio, sc["bottom"], sc["top"], sc["ic50_nM"], sc["hill"]), 1e5)
    return ratio


# An external model's answer can hold anything; a field in the wrong shape scores as wrong
# instead of crashing the whole benchmark run.
def _wells(x):
    """The well names in an answer field; None when it is not a list of names."""
    if not x:
        return set()      # missing, null or empty, as before
    if isinstance(x, (list, tuple, set)) and all(isinstance(w, str) for w in x):
        return set(x)
    return None


def _next(d: dict) -> dict:
    nxt = d.get("next")
    return nxt if isinstance(nxt, dict) else {}


def _well(nxt: dict):
    w = nxt.get("well")
    return w if isinstance(w, str) else None


def _positive(x) -> bool:
    """A number above 0 that a float can hold: not a bool, NaN, infinity or an int too big for a float."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x) and x > 0
    except OverflowError:       # JSON allows an int of any length; float() of it would raise
        return False


def apply_decision(case: dict, d: dict, seed: int = 0):
    plan, resp = case["plan"], dict(case["resp"])
    focal = case["packet"]["focal_compound"]
    rng = random.Random(seed + 104729)
    exclude = _wells(d.get("exclude_wells")) or set()
    extra = []
    nxt = _next(d)
    if nxt.get("type") == "repeat" and _well(nxt) in plan["assay_map"]:
        m = plan["assay_map"][nxt["well"]]
        if m.get("compound"):
            resp[nxt["well"]] = extra_well_response(case, m["compound"], m.get("final_uM", 0.0), rng)
            exclude.discard(nxt["well"])
    elif nxt.get("type") == "new_concentration" and _positive(nxt.get("final_uM")):
        c = float(nxt["final_uM"])
        extra.append((c, extra_well_response(case, focal, c, rng)))
    return analyze.summarize(plan, resp, exclude=exclude, extra_by_compound={focal: extra})


def score(case: dict, d: dict) -> dict:
    h = case["hidden"]
    focal = case["packet"]["focal_compound"]
    # an unparseable or invalid call is wrong, not a free "genuine" on the genuine half of the cases
    valid = d.get("call") in ("genuine", "handling_error")
    call_ok = valid and (d.get("call") == "handling_error") == h["is_fault"]
    sus, aff = _wells(d.get("suspect_wells")), set(h["affected"])
    if sus is None or not valid:   # no valid call, or suspect_wells not a list of well names
        loc = 0.0
    elif h["is_fault"]:
        tp = len(sus & aff)
        prec = tp / len(sus) if sus else 0.0
        rec = tp / len(aff) if aff else 0.0
        loc = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    else:
        loc = 1.0 if valid and not sus else 0.0
    nxt = _next(d)
    if h["is_fault"]:
        nxt_ok = nxt.get("type") == "repeat" and _well(nxt) in aff
    else:
        nxt_ok = nxt.get("type") == "new_concentration" and _positive(nxt.get("final_uM"))
    nxt_ok = nxt_ok and valid      # no valid call: no credit for the rest of the answer either
    summ = apply_decision(case, d, seed=h["seed"])
    f = summ["fits"].get(focal, {})
    t = h["truths"][focal]
    if valid and f.get("ok") and t["emax"] > 0.05:
        e_ec = abs(math.log10(f["ec50_uM"]) - math.log10(t["ec50_uM"]))
        e_em = abs(f.get("emax_rel", float("nan")) - t["emax"])
        rec_score = (1.0 if e_ec <= EC50_TOL_LOG else 0.0) * 0.5 + (1.0 if e_em <= EMAX_TOL else 0.0) * 0.5
    else:
        e_ec = e_em = float("nan")
        rec_score = 0.0
    return {"fault_call": float(call_ok), "localization": round(loc, 3), "next_choice": float(nxt_ok),
            "recovery": rec_score, "ec50_err_log": None if math.isnan(e_ec) else round(e_ec, 3),
            "emax_err": None if math.isnan(e_em) else round(e_em, 3),
            "overall": round((float(call_ok) + float(nxt_ok) + rec_score) / 3.0, 3)}
