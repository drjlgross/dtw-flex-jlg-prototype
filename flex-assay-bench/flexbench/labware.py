"""Labware, deck slots and well geometry.

Geometry is copied from the Opentrons labware definitions shipped with the
opentrons 10.1.0 package (opentrons_shared_data, schema 2). Each physical item
on the bench is a stand-in until Labware Position Check and a measured custom
definition say otherwise; `stand_in_for` names what we will really put down.
"""
from __future__ import annotations

import math

LABWARE = {
    "plate96": {
        "load_name": "corning_96_wellplate_360ul_flat",
        "rows": 8, "cols": 12, "depth": 10.668, "area_mm2": math.pi * (6.858 / 2) ** 2,
        "max_ul": 360.0,
        "stand_in_for": "white solid 96-well TC plate (kit plate or Corning 3917); clear Weysat "
                        "plates for the dye run",
        "dye_run": "clear Weysat 96-well plates",
    },
    "plate384": {
        "load_name": "corning_384_wellplate_112ul_flat",
        "rows": 16, "cols": 24, "depth": 11.43, "area_mm2": 3.632 * 3.632,
        "max_ul": 112.0,
        "stand_in_for": "384-well low volume white plate (e.g. Greiner 784075); a measured "
                        "custom definition is needed before biology",
    },
    "deep96": {
        "load_name": "nest_96_wellplate_2ml_deep",
        "rows": 8, "cols": 12, "depth": 38.05, "area_mm2": 8.2 * 8.2,
        "max_ul": 2000.0,
        "stand_in_for": "PEKYBIO 2 mL round U-bottom deep-well plate (in hand)",
        "dye_run": "PEKYBIO 2 mL round U-bottom deep-well plate",
    },
    "pcr96": {
        "load_name": "nest_96_wellplate_100ul_pcr_full_skirt",
        "rows": 8, "cols": 12, "depth": 14.78, "area_mm2": math.pi * (5.34 / 2) ** 2,
        "max_ul": 100.0,
        "stand_in_for": "NEST full-skirt PCR plate holding compound stocks",
    },
    "res12": {
        "load_name": "nest_12_reservoir_15ml",
        "rows": 1, "cols": 12, "depth": 26.85, "area_mm2": 8.35 * 71.25,
        "max_ul": 15000.0,
        "stand_in_for": "NEST 12-well reservoir, 15 mL",
    },
}

# the HTRF standards plate (96-well format) is a second copy of plate96 in slot B3
LABWARE["plate96s"] = dict(LABWARE["plate96"], stand_in_for="second white 96-well plate for the "
                           "HTRF standard curve")

TIPS = {
    "t50": {"load_name": "opentrons_flex_96_filtertiprack_50ul", "max_ul": 50.0},
    "t200": {"load_name": "opentrons_flex_96_filtertiprack_200ul", "max_ul": 200.0},
    "t1000": {"load_name": "opentrons_flex_96_filtertiprack_1000ul", "max_ul": 1000.0},
}

PIPETTES = {
    # min/max are what the Opentrons 10.1.0 simulator reports (6 Dec 2026)
    "p1000": {"load_name": "flex_8channel_1000", "min_ul": 5.0, "max_ul": 1000.0,
              "tips": ["t50", "t200", "t1000"]},
    "p50": {"load_name": "flex_8channel_50", "min_ul": 1.0, "max_ul": 50.0,
            "low_volume_min_ul": 0.5, "low_volume_max_ul": 30.0, "tips": ["t50"]},
}

# Explicit flow rates (uL/s) per tip size. Opentrons' simulator reports 716 uL/s
# for the 8-channel 1000 uL pipette whatever the tip, which is far too fast for
# 5 uL. These are starting points to tune at the bench, set on every stroke.
FLOW = {
    "t50": {"aspirate": 25.0, "dispense": 50.0},
    "t200": {"aspirate": 80.0, "dispense": 120.0},
    "t1000": {"aspirate": 300.0, "dispense": 400.0},
    "cells": {"aspirate": 40.0, "dispense": 40.0},
}

# Deck: slot -> role. Trash in A3. Tip racks fill the TIP_SLOTS in order.
DECK = {
    "source": "D1",      # compound intermediate stocks, column 1
    "reservoir": "D2",
    "dilution": "C2",
    "assay": "B2",
    "standards": "B3",   # HTRF in 96-well format only
    "read": "B2",        # dye run: the clear read plate sits where the assay plate would
}
TIP_SLOTS = ["A1", "A2", "B1", "C1", "C3", "D3"]
TRASH_SLOT = "A3"

ROWS = "ABCDEFGHIJKLMNOP"


def liquid_height_mm(lw: str, volume_ul: float) -> float:
    """Flat-bottom estimate: volume over well area. The dye plans and the follow-up use it; the assay plans use
    inner_height_mm (the maker's well shape)."""
    return max(0.0, volume_ul) / LABWARE[lw]["area_mm2"]


# The inside of one well, floor up, from the maker's definitions: the innerLabwareGeometry in opentrons_shared_data
# 10.1.0. The versions apiLevel 2.20 loads carry none, so each entry is the first later version of the load name
# with the same well: (definition version, sections). A section is (shape, bottom mm, top mm, bottom, top): x and y
# in mm for "cuboidal", diameters for "conical", the radius of curvature twice for "spherical" (a cap on the floor).
WELL_SHAPE = {
    "res12": (3, (("cuboidal", 0.0, 2.05, (1.87, 64.45), (7.95, 70.53)),
                  ("cuboidal", 2.05, 26.85, (7.95, 70.53), (8.35, 71.25)))),
    "deep96": (3, (("cuboidal", 0.0, 1.67, (2.63, 2.63), (7.4, 7.4)),
                   ("cuboidal", 1.67, 38.05, (7.4, 7.4), (8.2, 8.2)))),
    "pcr96": (3, (("spherical", 0.0, 0.2, 3.015, 3.015),
                  ("conical", 0.2, 9.89, 2.16, 5.26),
                  ("conical", 9.89, 14.7, 5.26, 5.34))),
    "plate96": (3, (("conical", 0.0, 10.668, 6.35, 6.858),)),
    "plate384": (4, (("cuboidal", 0.0, 11.43, (2.667, 2.667), (3.632, 3.632)),)),
}
WELL_SHAPE["plate96s"] = WELL_SHAPE["plate96"]


def inner_volume_ul(lw: str, h_mm: float) -> float:
    """What one well (one trough) holds up to h_mm over its floor, by the maker's well shape."""
    out = 0.0
    for shape, lo, hi, a, b in WELL_SHAPE[lw][1]:
        t = min(h_mm, hi) - lo
        if t <= 0:
            continue
        if shape == "cuboidal":
            ax, ay = (b[0] - a[0]) / (hi - lo), (b[1] - a[1]) / (hi - lo)
            out += a[0] * a[1] * t + (a[0] * ay + a[1] * ax) * t * t / 2 + ax * ay * t ** 3 / 3
        elif shape == "conical":
            r0, k = a / 2, (b - a) / 2 / (hi - lo)
            out += math.pi * (r0 * r0 * t + r0 * k * t * t + k * k * t ** 3 / 3)
        else:                                   # spherical cap on the floor
            out += math.pi * t * t * (3 * a - t) / 3
    return out


def inner_height_mm(lw: str, volume_ul: float) -> float:
    """The liquid height over the floor that volume_ul makes in one well (one trough), by the maker's well shape."""
    lo, hi = 0.0, WELL_SHAPE[lw][1][-1][2]
    if volume_ul <= 0:
        return 0.0
    if volume_ul >= inner_volume_ul(lw, hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if inner_volume_ul(lw, mid) < volume_ul else (lo, mid)
    return (lo + hi) / 2


# What each stand-in really is, for the assay protocols' headers and run cards (the dye run's are in "dye_run").
STAND_IN = {
    "plate96": "a white solid 96-well plate (full area) on the Corning 360 uL flat definition",
    "plate96s": "a second white solid 96-well plate (HTRF standards) on the Corning 360 uL flat definition",
    "plate384": "a standard-depth Corning 384 flat plate that matches the definition (3640, 3662, 3680, 3700, "
                "3701 or 3702). The kits' 384-well low-volume white plate (e.g. Greiner 784075) has a higher floor "
                "and narrower wells: never put it here before it has a measured definition, or the tips will hit its "
                "floor. WATER RUNS ONLY until a measured definition replaces it",
    "deep96": "the PEKYBIO 2 mL round U-bottom deep-well plate in hand on the NEST 2 mL deep-well definition (a "
              "tapered square well): dead volumes and heights assume the NEST well, so use NEST plates or a "
              "measured definition for cell runs. The plan is computed for this 2 mL definition only: do not swap "
              "in a 1 mL or 500 uL deep-well plate",
}


def well_name(lw: str, channel: int, col: int, off: int = 0) -> str:
    """Well that channel `channel` (0 = rear, A1 nozzle) reaches when the 8-channel
    is sent to column `col` (1-based) with row offset `off` (384 only)."""
    if lw == "res12":
        return f"A{col}"
    if LABWARE[lw]["rows"] == 16:
        return f"{ROWS[2 * channel + off]}{col}"
    return f"{ROWS[channel]}{col}"


def target_well(lw: str, col: int, off: int = 0) -> str:
    """The well the 8-channel is addressed to (its A1 nozzle) in the Opentrons API."""
    if lw == "res12":
        return f"A{col}"
    return f"{ROWS[off]}{col}"


def well_key(w: str) -> tuple:
    """Sort key for well names in plate order: A1, A2, ..., A10 (not A1, A10, A2). Keeps a "prefix:" if any."""
    prefix, _, name = w.rpartition(":")
    row, col = name[:1], name[1:]
    return (prefix, row, int(col)) if col.isdigit() else (prefix, name, 0)
