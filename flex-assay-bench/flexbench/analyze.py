"""Reader export -> per-well response -> EC50 and Emax.

HTRF: ratio = 665/620 x 10^4 (kit manuals). The standard curve (Std0..Std7) is
fitted with a 4-parameter logistic and inverted to give IP1 or cAMP in nM.
beta-arrestin: luminescence RLU is the response. Dye: absorbance-like units.

Potency and efficacy are functional: EC50 and Emax relative to the reference
agonist's fitted span. They are not binding constants.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.optimize import curve_fit

from . import pharm


def four_pl(x, bottom, top, log_ec50, hill):
    return bottom + (top - bottom) / (1.0 + 10.0 ** ((log_ec50 - x) * hill))


def fit_4pl(conc_uM, y, vehicle_y=None, fixed_bottom=None):
    """Fit y vs log10(conc). Vehicle points (conc 0) anchor the bottom.
    Returns dict(bottom, top, ec50_uM, hill, ok)."""
    x = np.array([math.log10(c) for c in conc_uM if c > 0], float)
    yy = np.array([v for c, v in zip(conc_uM, y) if c > 0], float)
    if len(x) < 3:
        return {"ok": False, "reason": "fewer than 3 dosed points"}
    xmin, xmax = float(x.min()), float(x.max())
    if vehicle_y:
        x = np.concatenate([x, np.full(len(vehicle_y), xmin - 2.0)])
        yy = np.concatenate([yy, np.array(vehicle_y, float)])
    lo, hi = float(yy.min()), float(yy.max())
    span = max(hi - lo, 1e-9)
    b0 = float(np.mean(vehicle_y)) if vehicle_y else lo
    order = np.argsort(x)
    t0 = float(np.mean(yy[order][-2:]))
    p0 = [b0, t0, (xmin + xmax) / 2.0, 1.0]
    lb = [lo - span, lo - span, xmin - 3.0, 0.3]
    ub = [hi + span, hi + span, xmax + 3.0, 4.0]
    if fixed_bottom is not None:
        f = lambda xx, top, le, h: four_pl(xx, fixed_bottom, top, le, h)
        p0, lb, ub = p0[1:], lb[1:], ub[1:]
    else:
        f = four_pl
    p0 = [min(max(p, l + 1e-9), u - 1e-9) for p, l, u in zip(p0, lb, ub)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(f, x, yy, p0=p0, bounds=(lb, ub), maxfev=20000)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"fit failed: {e}"}
    if fixed_bottom is not None:
        popt = [fixed_bottom, *popt]
    bottom, top, le, h = (float(v) for v in popt)
    resid = yy - four_pl(x, bottom, top, le, h)
    return {"ok": True, "bottom": bottom, "top": top, "ec50_uM": 10.0 ** le, "log_ec50": le,
            "hill": h, "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "ec50_in_range": bool(xmin - 0.5 <= le <= xmax + 0.5)}


def htrf_ratios(reads: dict) -> dict:
    return {w: (r["665"] / r["620"] * 1e4 if r.get("620", 0) > 0 else float("nan")) for w, r in reads.items()}


def standard_curve(plan: dict, ratios: dict) -> dict:
    """Fit ratio vs final nM on the standards (decreasing curve)."""
    pts = [(m["final_nM"], ratios[w]) for w, m in plan["assay_map"].items()
           if m.get("kind") == "standard" and w in ratios and not math.isnan(ratios[w])]
    zero = [r for c, r in pts if c == 0]
    nz = [(c, r) for c, r in pts if c > 0]
    if len(nz) < 4:
        return {"ok": False}
    x = np.log10([c for c, _ in nz])
    y = np.array([r for _, r in nz])
    top0 = float(np.mean(zero)) if zero else float(y.max())
    f = lambda xx, bottom, le, h: bottom + (top0 - bottom) / (1.0 + 10.0 ** ((xx - le) * h))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            popt, _ = curve_fit(f, x, y, p0=[float(y.min()), float(np.median(x)), 1.0],
                                bounds=([0, x.min() - 2, 0.3], [top0, x.max() + 2, 3.0]), maxfev=20000)
    except Exception:  # noqa: BLE001
        return {"ok": False}
    bottom, le, h = (float(v) for v in popt)
    return {"ok": True, "top": top0, "bottom": bottom, "ic50_nM": 10 ** le, "hill": h}


def responses(plan: dict, reads: dict) -> tuple[dict, dict]:
    """Per-well response in assay units plus a summary (standard curve, Z')."""
    assay = plan["assay"]
    info: dict = {}
    if assay == "dye":
        return {w: r["abs"] for w, r in reads.items()}, info
    if assay == "barr":
        return {w: r["rlu"] for w, r in reads.items()}, info
    ratios = htrf_ratios(reads)
    sc = standard_curve(plan, ratios)
    info["standard_curve"] = sc
    out = {}
    for w, r in ratios.items():
        if sc.get("ok") and not math.isnan(r):
            out[w] = min(pharm.inverse_4pl(r, sc["bottom"], sc["top"], sc["ic50_nM"], sc["hill"]), 1e5)
        else:
            out[w] = r
    info["ratio"] = ratios
    return out, info


def compound_points(plan: dict, resp: dict, compound: str, exclude=(), series=None):
    pts, veh = [], []
    for w, m in plan["assay_map"].items():
        if w in exclude or w not in resp:
            continue
        if m.get("compound") != compound or m.get("kind") not in ("dose", "vehicle"):
            continue
        if series is not None and m.get("series") != series:
            continue
        if m["final_uM"] > 0:
            pts.append((m["final_uM"], resp[w]))
        else:
            veh.append(resp[w])
    return pts, veh


def fit_compound(plan, resp, compound, exclude=(), extra=(), series=None):
    pts, veh = compound_points(plan, resp, compound, exclude, series)
    pts = pts + list(extra)
    if not veh:
        # vehicle wells of every compound share the same matched diluent
        veh = [resp[w] for w, m in plan["assay_map"].items() if m.get("kind") == "vehicle" and w in resp]
    return fit_4pl([c for c, _ in pts], [y for _, y in pts], vehicle_y=veh)


def summarize(plan: dict, resp: dict, exclude=(), extra_by_compound=None) -> dict:
    extra_by_compound = extra_by_compound or {}
    names = []
    for r in plan["rows"]:
        if r["role"] != "vehicle" and r["compound"] not in names:
            names.append(r["compound"])
    fits = {n: fit_compound(plan, resp, n, exclude, extra_by_compound.get(n, ())) for n in names}
    ref = next((r["compound"] for r in plan["rows"] if r["role"] == "reference"), names[0] if names else None)
    rs = fits.get(ref, {})
    ref_span = (rs.get("top", 0) - rs.get("bottom", 0)) if rs.get("ok") else None
    for n, f in fits.items():
        if f.get("ok") and ref_span:
            f["emax_rel"] = (f["top"] - f["bottom"]) / ref_span
    return {"reference": ref, "fits": fits}
