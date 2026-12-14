"""Simulated biology and reader physics. Every number here is SIMULATED.

Kit-derived values: standard-curve IC50 and signal-to-background (manuals p5).
Everything else (basal and maximal analyte, counts, noise) is a made-up but
plausible choice that keeps basal and maximal signal between the standard
curve's IC10 and IC90, as the manuals ask cell density to be tuned to.
"""
from __future__ import annotations

import math

from .vendor import kit

HTRF = {
    #             ratio with no analyte, S/B, IC50 nM, basal nM, max nM (final, in-well)
    "ip1":     {"r_top": 20000.0, "sb": kit("ip1")["standard_curve_sb"], "ic50": 100.0,
                "basal": 25.0, "max": 800.0},
    "camp_gs": {"r_top": 15000.0, "sb": kit("camp_gs")["standard_curve_sb"], "ic50": 5.6,
                "basal": 1.0, "max": 40.0},
    # Gi: forskolin raises cAMP to `fsk`; a full agonist pulls it down to `floor`
    "camp_gi": {"r_top": 31000.0, "sb": kit("camp_gi")["standard_curve_sb"], "ic50": 3.0,
                "basal": 0.5, "fsk": 25.0, "floor": 2.0},
}
R_NEG = 350.0          # ratio with no acceptor (cryptate only)
K620 = 30000.0         # donor channel counts at full donor
LUM = {"bg": 150.0, "basal": 2000.0, "span": 30000.0}
READ_CV = 0.03
LUM_CV = 0.05


def hill(c_uM: float, ec50_uM: float, h: float) -> float:
    if c_uM <= 0:
        return 0.0
    try:
        return 1.0 / (1.0 + (ec50_uM / c_uM) ** h)
    except OverflowError:       # a concentration so low that (ec50/c)^h is past a float: no response
        return 0.0


def response(truth: dict, c_uM: float) -> float:
    """Fraction of the reference agonist's maximal response."""
    return truth["emax"] * hill(c_uM, truth["ec50_uM"], truth["hill"])


def htrf_ratio(assay: str, analyte_nM: float, acceptor_frac: float) -> float:
    p = HTRF[assay]
    r_bot = p["r_top"] / p["sb"]
    if acceptor_frac <= 1e-6:
        return R_NEG
    spec = r_bot + (p["r_top"] - r_bot) / (1.0 + max(analyte_nM, 0.0) / p["ic50"])
    return R_NEG + (spec - R_NEG) * min(acceptor_frac, 1.5)


def analyte_nM(assay: str, cell_frac: float, resp: float, fsk_frac: float = 1.0) -> float:
    p = HTRF[assay]
    if assay == "camp_gi":
        raised = p["fsk"] * min(fsk_frac, 1.5)
        level = p["basal"] + max(raised - p["basal"], 0.0) * (1.0 - resp * (1.0 - p["floor"] / p["fsk"]))
        return cell_frac * level
    return cell_frac * (p["basal"] + (p["max"] - p["basal"]) * resp)


def lum_rlu(cell_frac: float, det_frac: float, resp: float) -> float:
    return LUM["bg"] + cell_frac * min(det_frac, 1.5) * (LUM["basal"] + LUM["span"] * resp)


def inverse_4pl(y: float, bottom: float, top: float, ic50: float, h: float) -> float:
    """Standard-curve inverse for a decreasing curve y = bottom + (top-bottom)/(1+(x/ic50)^h)."""
    if y >= top:
        return 0.0
    if y <= bottom:
        return float("inf")
    return ic50 * ((top - bottom) / (y - bottom) - 1.0) ** (1.0 / h)


def log10(x: float) -> float:
    return math.log10(x) if x > 0 else float("-inf")
