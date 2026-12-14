"""Liquid-handling outcome model: the twin's physics tier for liquid. SIMULATED; model ASSUMED until fitted.

What it predicts. One plate run on the Flex 8-channel 1000 uL head (flex_8channel_1000, filter tips):
per-well delivered volume and tracer concentration, the plate reading with readout noise, robot
seconds and tips used, for a task (a uniform fill or a serial dilution) run with one liquid class.

How it is built. The structure is plain physics for an air-displacement head; every coefficient
is an assumption (Theta and the module constants below) until calibrate.fit revises Theta from
measured plates. Nothing here is a measurement and no output is a hardware result.

Sources that are not assumptions:
- liquid height from volume: the maker's inner-well geometry (innerLabwareGeometry) in the
  labware definitions of opentrons_shared_data 10.1.0, the same frustum math as
  opentrons/protocol_engine/state/inner_well_math_utils.py;
- flow rates, delays, push-out and air gap of the maker's liquid classes (water and glycerol_50,
  version 3) for flex_8channel_1000 with Flex filter tips, liquid-class/definitions/1 in
  opentrons_shared_data 10.1.0;
- the pipette's default flow per tip (the maker's maximum here) and its push-out travel
  (blowout minus bottom plunger position times the shaft uL/mm) from the pipette definitions;
- my doctrine: aspirate 1.0 mm above the bottom on flat plates, dispense low but
  above the liquid where a tip goes back to a shared reagent, about 10 percent blowout, no dwell
  for water-like liquids (flexbench/design.py: ASP_Z, ABOVE_LIQUID_MM, _push_out).

Effects modelled, per stroke and per channel:
- under-aspiration when the tip is near or above the remaining liquid (geometry: air enters once
  the surface falls S_MARGIN below the tip; a near-surface loss grows as the tip ends close to it);
- occlusion near the bottom (aspirate or dispense gap under G_OCC);
- flow and viscosity (random CV grows with flow; viscous lag at high flow unless a delay lets the
  liquid column settle);
- droplet retention and blowout (inner wall film by a Landau-Levich law, a hanging drop on a free
  dispense, a dry-tip film on the first stroke that pre-wetting removes, push-out recovery);
- dispense height (contact, just above the surface where the drop is wicked off, or high above it
  where drops hang and jets splash; push-out or an air gap under the liquid leaves bubbles);
- incomplete mixing in serial dilutions (an unmixed fraction that each mix cycle reduces; the next
  carry draws from it);
- carryover (liquid on the tip's outside, proportional to immersion depth);
- per-channel volume bias on the 8-channel head; evaporation from open wells (edges faster);
- cells settle in an unstirred trough; drips of low surface tension liquids in transit;
- time from flow rates and moves (the timing constants of flexbench/sim.py).
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import pathlib
from dataclasses import dataclass, field

import numpy as np

from . import labware as L
from .design import ABOVE_LIQUID_MM, ASP_Z, DEAD_RES_UL, DISP_Z_CONTACT, WASTE_Z
from .sim import T_DROP, T_MOVE, T_PICK

LABEL = "SIMULATED"
MODEL_STATUS = "ASSUMED"       # until calibrate.fit has revised Theta from real plates
PIPETTE = "flex_8channel_1000"
ROWS = 8
COLS = 12

# ------------------------------------------------------------------ maker data (opentrons_shared_data 10.1.0)


def shared_data_dir() -> pathlib.Path:
    """opentrons_shared_data's data folder, found without importing the package."""
    spec = importlib.util.find_spec("opentrons_shared_data")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("opentrons_shared_data is not installed (pyproject pins opentrons==10.1.0)")
    return pathlib.Path(list(spec.submodule_search_locations)[0]) / "data"


def _load(rel: str) -> dict:
    return json.loads((shared_data_dir() / rel).read_text())


# role: (load name, version the protocol loads at API 2.20, newest version with innerLabwareGeometry)
LABWARE_DEFS = {
    "plate96": ("corning_96_wellplate_360ul_flat", 2, 5),
    "deep96": ("nest_96_wellplate_2ml_deep", 2, 5),
    "res12": ("nest_12_reservoir_15ml", 1, 3),
}
PLATES = ("plate96", "deep96")
TIPS = ("t50", "t200", "t1000")
TIP_MAX = {t: L.TIPS[t]["max_ul"] for t in TIPS}
TIPRACK_URI = {t: f"opentrons/{L.TIPS[t]['load_name']}/1" for t in TIPS}


def _section_poly(sec: dict) -> tuple[float, float, float, float]:
    """(a, b, c, height) with volume(x) = a x^3 + b x^2 + c x for x in [0, height] above the section's
    bottom: the frustum polynomials of the maker's inner_well_math_utils."""
    hgt = sec["topHeight"] - sec["bottomHeight"]
    if sec["shape"] == "conical":
        rb, rt = sec["bottomDiameter"] / 2.0, sec["topDiameter"] / 2.0
        return (math.pi * (rt - rb) ** 2 / (3 * hgt ** 2), math.pi * rb * (rt - rb) / hgt, math.pi * rb ** 2, hgt)
    if sec["shape"] == "cuboidal":
        lb, wb = sec["bottomYDimension"], sec["bottomXDimension"]
        lt, wt = sec["topYDimension"], sec["topXDimension"]
        return ((lt - lb) * (wt - wb) / (3 * hgt ** 2), (lb * (wt - wb) + wb * (lt - lb)) / (2 * hgt), lb * wb, hgt)
    if sec["shape"] == "spherical":     # bottom cap: pi x^2 (3R - x) / 3
        r = sec["radiusOfCurvature"]
        return (-math.pi / 3.0, math.pi * r, 0.0, hgt)
    raise ValueError(f"well section shape {sec['shape']!r} is not modelled")


class WellGeometry:
    """Height from volume and back, for one well of a labware, from the maker's inner-well geometry."""

    def __init__(self, role: str):
        load_name, v_api, v_inner = LABWARE_DEFS[role]
        d = _load(f"labware/definitions/2/{load_name}/{v_inner}.json")
        a1 = d["wells"]["A1"]
        self.role, self.load_name, self.version_loaded, self.version_inner = role, load_name, v_api, v_inner
        self.source = f"opentrons_shared_data 10.1.0 labware/definitions/2/{load_name}/{v_inner}.json"
        self.sections = sorted(d["innerLabwareGeometry"][a1["geometryDefinitionId"]]["sections"],
                               key=lambda s: s["bottomHeight"])
        self.depth = float(a1["depth"])
        self.max_ul = float(a1["totalLiquidVolume"])
        top = self.sections[-1]
        if top["shape"] == "conical":
            self.top_area = math.pi * (top["topDiameter"] / 2.0) ** 2
        else:
            self.top_area = top["topXDimension"] * top["topYDimension"]
        self.h_tab = np.linspace(0.0, self.depth, 4001)
        self.v_tab = np.array([self._volume_exact(h) for h in self.h_tab])

    def _volume_exact(self, h: float) -> float:
        total = 0.0
        for sec in self.sections:
            a, b, c, hgt = _section_poly(sec)
            x = min(max(h - sec["bottomHeight"], 0.0), hgt)
            total += a * x ** 3 + b * x ** 2 + c * x
        return total

    def height(self, v):
        """Liquid height (mm above the well bottom) for a volume (uL); clamps at 0 and the rim."""
        return np.interp(v, self.v_tab, self.h_tab)

    def volume(self, h):
        """Volume (uL) below a height (mm above the well bottom)."""
        return np.interp(h, self.h_tab, self.v_tab)


_GEOM: dict[str, WellGeometry] = {}


def geometry(role: str) -> WellGeometry:
    if role not in _GEOM:
        _GEOM[role] = WellGeometry(role)
    return _GEOM[role]


_MAKER: dict = {}


def _pipette_data() -> dict:
    """Default flow per tip (the fastest flow any maker class uses) and push-out limit, 8-ch 1000."""
    if "pipette" not in _MAKER:
        gen = _load("pipette/definitions/2/general/eight_channel/p1000/3_6.json")
        liq = _load("pipette/definitions/2/liquid/eight_channel/p1000/default/3_6.json")
        pp = gen["plungerPositionsConfigurations"]["default"]
        _MAKER["pipette"] = {
            "qmax": {t: float(liq["supportedTips"][t]["defaultAspirateFlowRate"]["default"]) for t in TIPS},
            "push_max_ul": round((pp["blowout"] - pp["bottom"]) * float(gen["shaftULperMM"]), 2),
            "min_ul": float(liq["minVolume"]), "max_ul": float(liq["maxVolume"]),
            "source": "opentrons_shared_data 10.1.0 pipette/definitions/2 eight_channel/p1000 3_6",
        }
    return _MAKER["pipette"]


def qmax(tip: str) -> float:
    return _pipette_data()["qmax"][tip]


def push_max_ul() -> float:
    """Largest push-out the plunger can travel (blowout - bottom) x shaft uL/mm: 79.52 uL."""
    return _pipette_data()["push_max_ul"]


def maker_class(name: str, tip: str) -> dict:
    """The maker's liquid class (version 3) for flex_8channel_1000 with this Flex filter tip."""
    key = (name, tip)
    if key not in _MAKER:
        d = _load(f"liquid-class/definitions/1/{name}/3.json")
        bp = next(p for p in d["byPipette"] if p["pipetteModel"] == PIPETTE)
        bt = next(t for t in bp["byTipType"] if t["tiprack"] == TIPRACK_URI[tip])
        _MAKER[key] = {"name": name, "version": d["version"], "aspirate": bt["aspirate"],
                       "dispense": bt["singleDispense"],
                       "source": f"opentrons_shared_data 10.1.0 liquid-class/definitions/1/{name}/3.json"}
    return _MAKER[key]


def by_volume(pairs, volume: float) -> float:
    """The maker's by-volume lookup: linear between listed volumes, flat past the ends (numpy.interp,
    as opentrons/protocol_api/_liquid_properties.py get_for_volume does)."""
    pts = sorted((float(v), float(x)) for v, x in pairs)
    return float(np.interp(volume, [p[0] for p in pts], [p[1] for p in pts]))


# ------------------------------------------------------------------ liquids (textbook values, ASSUMED)

# mu cP, sigma mN/m, rho g/mL at 20-25 C. Factors scale the film, drop, drip and carryover terms
# relative to water; persist is the share of pushed-in air that stays as bubbles; strat scales how
# strongly an unmixed carry layers at the bottom. maker = the maker's class for flows (None: the
# my cells preset in labware.FLOW, since the maker ships no cell class).
LIQUIDS = {
    "water": dict(mu=1.0, sigma=72.0, rho=1.00, maker="water", water_like=True, ext=1.0, film=1.0, drop=1.0,
                  drip=0.05, persist=0.3, strat=1.0, settles=False, diluent="water"),
    "dye": dict(mu=1.0, sigma=70.0, rho=1.00, maker="water", water_like=True, ext=1.0, film=1.0, drop=1.0,
                drip=0.05, persist=0.3, strat=1.0, settles=False, diluent="water"),
    "dmso": dict(mu=2.0, sigma=43.0, rho=1.10, maker="water", water_like=True, ext=2.0, film=1.6, drop=1.4,
                 drip=1.0, persist=0.2, strat=1.5, settles=False, diluent="dmso"),
    "cells": dict(mu=1.2, sigma=55.0, rho=1.01, maker=None, water_like=True, ext=1.2, film=1.2, drop=1.1,
                  drip=0.1, persist=1.0, strat=1.0, settles=True, diluent="water"),
    "viscous": dict(mu=6.0, sigma=67.0, rho=1.13, maker="glycerol_50", water_like=False, ext=2.5, film=2.0,
                    drop=1.5, drip=0.0, persist=1.0, strat=2.0, settles=False, diluent="viscous"),
}

# ------------------------------------------------------------------ structural constants (ASSUMED)
Z_SD = 0.10          # mm: tip seating and nozzle height scatter, drawn per tip pickup
G_OCC = 0.5          # mm: an orifice closer than this to the bottom is partly occluded
K_OCC = 0.03         # fraction lost at full occlusion and the maker's maximum flow
CV_OCC = 0.02        # extra CV at full occlusion
S_MARGIN = 0.2       # mm: suction pulls the surface this far below the orifice before air enters
LIQUID_MARGIN_MM = 0.5  # my rule: the tip stays this far under the liquid left after an aspirate (envelope.json)
D0 = 0.5             # mm: decay length of the near-surface loss
K_LAG = 0.01         # viscous lag fraction per cP at the maximum flow with no settling time
T_RETRACT = 0.15     # s: the tip takes this long to leave the liquid, which lets the column settle
TAU0 = 0.05          # s per cP: settling time constant of the liquid column
K_FILM = 0.004       # inner wall film per uL for water at the maximum dispense flow
K_DRY = 0.015        # uL per uL^(2/3): film the first stroke leaves in a dry tip
PREWET_KEEP = 0.35   # share of the dry-tip film left after each pre-wet cycle
DROP_UL = {"t50": 0.3, "t200": 0.6, "t1000": 1.0}    # hanging drop after a free dispense
DROP_REACH = 1.0     # mm: a drop this close to the surface (or the bottom) touches it and is wicked off
K_SPLASH = 0.01      # fraction splashed at 8 mm above the surface and maximum flow
PUSH_SCALE = {"t50": 1.0, "t200": 2.0, "t1000": 5.0}  # uL of push-out that clears 63% of the retained liquid
DRIP_UL = {"t50": 0.2, "t200": 0.5, "t1000": 1.0}     # drip in transit (scaled by the liquid's drip factor)
AG_SCALE = 2.0       # uL of air gap that cuts the drip by 63%
U0_JET = 400.0       # uL/s: dispense flow at which the incoming jet mixes 63% by itself
TOUCH_EFF = 0.85     # share of a hanging drop or outside film a touch tip moves into the well
EPS = 1.5            # signal per mm of path per unit of stock concentration (absorbance-like): a dilution's
                     # top well (half the stock, 100 uL in the Corning plate) reads about 2.0
BLANK = 0.04         # reader background of a well with no tracer
UNIFORM_SIGNAL = 1.0 # uniform fills: the tracer is made up so a full well reads about 1.0
LOQ = 0.03           # limit of quantification above the blank (10 x the prior's absolute read noise)
BUBBLE_CV_PER_UL = 0.002   # extra relative reading noise per uL of air left under the liquid
READ_DELAY_MIN = 5.0       # minutes from the last stroke to the read
EDGE_FACTOR = 1.6          # edge wells evaporate this much faster
K_SETTLE = 0.02      # per minute: extra cells drawn near the bottom of an unstirred trough
Z_SED = 1.0          # mm: height scale of the settled layer
K_SHEAR = 0.01       # cells lost per multiple of Q_SAFE above it
Q_SAFE = 100.0       # uL/s
T_TOUCH, T_AIRGAP, T_BLOW, T_PREWET = 2.5, 0.5, 0.5, 0.6     # seconds
RESUSPEND_EVERY = 4  # cells: the trough is mixed (2 cycles) before every 4th column, a fixed rule
CV_SCALE, BIAS_SCALE = 5.0, 5.0          # uniform reward scales, percent
LOG2_SCALE, REP_CV_SCALE = 0.25, 10.0    # dilution reward scales
W_TIME, W_TIPS = 0.10, 0.05              # cost per robot hour and per 96 tips
LOG2_TOL = 0.5                           # a point is in range within 1.4-fold (as ingest uses)

# ------------------------------------------------------------------ dataclasses

FIELDS = ("asp_z_mm", "disp_z_mm", "asp_flow_ul_s", "disp_flow_ul_s", "blowout_frac", "prewet_cycles",
          "mix_cycles", "mix_frac", "delay_s", "touch_tip", "air_gap_ul")


@dataclass
class LiquidClass:
    """One setting of every handling knob. Heights in mm above the well bottom (well.bottom(z)),
    flows in uL/s, blowout as a fraction of the stroke volume (sent as push_out uL), mix volume as a
    fraction of the destination well's volume, delay in s after each aspirate, air gap in uL."""
    asp_z_mm: float
    disp_z_mm: float
    asp_flow_ul_s: float
    disp_flow_ul_s: float
    blowout_frac: float
    prewet_cycles: int
    mix_cycles: int
    mix_frac: float
    delay_s: float
    touch_tip: bool
    air_gap_ul: float

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["prewet_cycles"], d["mix_cycles"], d["touch_tip"] = int(self.prewet_cycles), int(self.mix_cycles), bool(
            self.touch_tip)
        return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "LiquidClass":
        return cls(**{k: d[k] for k in FIELDS})

    def replace(self, **kw) -> "LiquidClass":
        return dataclasses.replace(self, **kw)


KINDS = ("uniform", "dilution")


@dataclass(frozen=True)
class Task:
    """A plate the robot makes. uniform: volume_ul of the liquid (with its tracer) into every well of
    `cols` columns, onto base_ul of diluent the robot puts in first. dilution: an in-plate serial
    dilution like my dye plan: columns 1..points end at volume_ul each, column `points` is the
    top (top_fraction of the stock), each step `fold`; column 12 is a diluent-only blank. Replicate rows
    are the 8 channels of the head, one row each."""
    kind: str = "uniform"
    liquid: str = "dye"
    volume_ul: float = 100.0
    plate: str = "plate96"
    fold: float = 2.0
    points: int = 11
    rows: int = ROWS
    base_ul: float = 0.0
    cols: int = COLS
    top_fraction: float = 0.5
    name: str = ""

    @property
    def carry_ul(self) -> float:
        return self.volume_ul / (self.fold - 1.0)

    @property
    def well_ul(self) -> float:
        """Volume in a working well after its main dispense (the mix volume is a fraction of it)."""
        if self.kind == "uniform":
            return self.base_ul + self.volume_ul
        return self.volume_ul + self.carry_ul

    def label(self) -> str:
        if self.name:
            return self.name
        if self.kind == "uniform":
            base = f" onto {self.base_ul:g} uL" if self.base_ul else ""
            return f"uniform {self.liquid} {self.volume_ul:g} uL{base} {self.plate}"
        return f"dilution {self.liquid} {self.fold:g}-fold {self.points} pts {self.volume_ul:g} uL {self.plate}"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        return cls(**{f.name: d[f.name] for f in dataclasses.fields(cls) if f.name in d})

    def validate(self) -> "Task":
        if self.kind not in KINDS:
            raise ValueError(f"task kind {self.kind!r}: one of {KINDS}")
        if self.liquid not in LIQUIDS:
            raise ValueError(f"liquid {self.liquid!r}: one of {tuple(LIQUIDS)}")
        if self.plate not in PLATES:
            raise ValueError(f"plate {self.plate!r}: one of {PLATES}")
        if self.rows != ROWS:
            raise ValueError("replicate rows are the 8 channels of the head: rows must be 8")
        g = geometry(self.plate)
        if self.kind == "uniform":
            if not 1 <= self.cols <= COLS:
                raise ValueError("cols must be 1 to 12")
            if self.volume_ul < 2 * _pipette_data()["min_ul"]:
                raise ValueError(f"uniform volume {self.volume_ul:g} uL is under 10 uL (2x the pipette minimum)")
            if self.base_ul < 0 or (0 < self.base_ul < 10):
                raise ValueError("base_ul is 0 or at least 10 uL")
        else:
            if not 3 <= self.points <= 11:
                raise ValueError("points must be 3 to 11 (column 12 is the blank)")
            if not 1.5 <= self.fold <= 10:
                raise ValueError("fold must be 1.5 to 10")
            if not 0 < self.top_fraction <= 1:
                raise ValueError("top_fraction must be in (0, 1]")
            if self.carry_ul < 2 * _pipette_data()["min_ul"]:
                raise ValueError(f"carry {self.carry_ul:.3g} uL is under 10 uL (2x the pipette minimum)")
        if self.well_ul > 0.9 * g.max_ul:
            raise ValueError(f"{self.well_ul:g} uL per well is over 90% of the {self.plate} well ({g.max_ul:g} uL)")
        if self.kind == "uniform" and float(g.height(self.well_ul)) + ABOVE_LIQUID_MM > g.depth - 2.0:
            raise ValueError(f"{self.well_ul:g} uL fills the {self.plate} well too high to dispense above the "
                             "liquid with the tip 2 mm inside the well")
        if self.kind == "dilution":
            # the last carry leaves volume_ul in the source well; the tip must stay 0.5 mm under it at 0.8 mm
            if g.height(self.volume_ul) - 0.5 < 0.8:
                raise ValueError(f"{self.volume_ul:g} uL leaves {float(g.height(self.volume_ul)):.2f} mm of liquid: "
                                 "too shallow to aspirate at 0.8 mm with a 0.5 mm liquid margin")
        return self


PRIORS = {
    # name: (distribution, centre, spread, meaning). normal: mean, sd. lognormal: median, sd of the log.
    # logitnormal: median, sd of the logit. All ASSUMED (typical of an 8-channel air-displacement head).
    "channel_bias": ("normal", 0.0, 0.006, "fractional volume bias of each of the 8 channels"),
    "cv_t50": ("lognormal", 0.015, 0.3, "random volume CV per stroke, 50 uL tips, at half their capacity"),
    "cv_t200": ("lognormal", 0.008, 0.3, "random volume CV per stroke, 200 uL tips"),
    "cv_t1000": ("lognormal", 0.005, 0.3, "random volume CV per stroke, 1000 uL tips"),
    "k_flow": ("lognormal", 1.0, 0.5, "sensitivity to flow rate (CV growth and viscous lag)"),
    "k_height": ("lognormal", 0.02, 0.5, "loss when the tip ends at the remaining liquid's surface"),
    "k_disp": ("lognormal", 1.0, 0.5, "sensitivity to dispense height (hanging drop size)"),
    "blowout_eff": ("logitnormal", 0.8, 0.5, "share of retained liquid a full push-out recovers"),
    "mix_eff": ("lognormal", 3.0, 0.4, "mixing per cycle per unit mix fraction"),
    "carryover_ul_mm": ("lognormal", 0.03, 0.5, "liquid on the tip's outside per mm of immersion, uL"),
    "evap_ul_min": ("lognormal", 0.02, 0.5, "evaporation per open 96-well per minute, uL"),
    "read_cv": ("lognormal", 0.01, 0.3, "readout noise, relative"),
    "read_sd": ("lognormal", 0.003, 0.3, "readout noise, absolute (signal units)"),
}
SCALARS = tuple(k for k in PRIORS if k != "channel_bias")
NAMES = tuple([f"channel_bias[{i}]" for i in range(ROWS)] + list(SCALARS))


def _prior_of(name: str):
    return PRIORS["channel_bias" if name.startswith("channel_bias") else name]


def to_u(name: str, x: float) -> float:
    """Parameter to the unconstrained scale its prior is normal on."""
    dist = _prior_of(name)[0]
    if dist == "lognormal":
        return math.log(max(x, 1e-12))
    if dist == "logitnormal":
        x = min(max(x, 1e-9), 1 - 1e-9)
        return math.log(x / (1 - x))
    return float(x)


def from_u(name: str, u: float) -> float:
    dist = _prior_of(name)[0]
    if dist == "lognormal":
        return math.exp(min(u, 50.0))
    if dist == "logitnormal":
        return 1.0 / (1.0 + math.exp(-u))
    return float(u)


def prior_u(name: str) -> tuple[float, float]:
    """(mean, sd) of the prior on the unconstrained scale."""
    dist, centre, spread, _ = _prior_of(name)
    return to_u(name, centre), float(spread)


@dataclass
class Theta:
    """Twin parameters to fit from real plates (calibrate.fit). Defaults are the prior medians."""
    channel_bias: np.ndarray = field(default_factory=lambda: np.zeros(ROWS))
    cv_t50: float = 0.015
    cv_t200: float = 0.008
    cv_t1000: float = 0.005
    k_flow: float = 1.0
    k_height: float = 0.02
    k_disp: float = 1.0
    blowout_eff: float = 0.8
    mix_eff: float = 3.0
    carryover_ul_mm: float = 0.03
    evap_ul_min: float = 0.02
    read_cv: float = 0.01
    read_sd: float = 0.003

    PRIORS = PRIORS
    NAMES = NAMES

    def __post_init__(self):
        self.channel_bias = np.asarray(self.channel_bias, dtype=float).reshape(ROWS)

    @classmethod
    def prior(cls) -> "Theta":
        return cls()

    @classmethod
    def sample(cls, rng) -> "Theta":
        """One draw from the priors (an instrument and liquid the twin has never seen)."""
        rng = np.random.default_rng(rng) if not isinstance(rng, np.random.Generator) else rng
        kw = {"channel_bias": rng.normal(0.0, PRIORS["channel_bias"][2], ROWS)}
        for k in SCALARS:
            m, s = prior_u(k)
            kw[k] = from_u(k, rng.normal(m, s))
        return cls(**kw)

    def get(self, name: str) -> float:
        if name.startswith("channel_bias["):
            return float(self.channel_bias[int(name[13:-1])])
        return float(getattr(self, name))

    def to_vector(self, names=NAMES) -> np.ndarray:
        return np.array([self.get(n) for n in names])

    def with_values(self, names, values) -> "Theta":
        t = self.copy()
        for n, v in zip(names, values):
            if n.startswith("channel_bias["):
                t.channel_bias[int(n[13:-1])] = float(v)
            else:
                setattr(t, n, float(v))
        return t

    def copy(self) -> "Theta":
        return dataclasses.replace(self, channel_bias=np.array(self.channel_bias, dtype=float))

    def to_dict(self) -> dict:
        d = {k: round(float(getattr(self, k)), 6) for k in SCALARS}
        d["channel_bias"] = [round(float(x), 6) for x in self.channel_bias]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Theta":
        return cls(**{k: d[k] for k in ("channel_bias", *SCALARS) if k in d})

    def cv_tip(self, tip: str) -> float:
        return {"t50": self.cv_t50, "t200": self.cv_t200, "t1000": self.cv_t1000}[tip]


@dataclass
class PlateResult:
    """One simulated plate. Arrays are 8 rows x 12 columns; NaN where a well is not used."""
    task: Task
    lc: LiquidClass
    volume_ul: np.ndarray
    conc: np.ndarray
    signal: np.ndarray
    delivered_ul: np.ndarray
    bubbles_ul: np.ndarray
    seconds: float
    tips_used: int
    tips: str
    trough_load_ul: dict
    strokes: int
    label: str = LABEL
    model: str = MODEL_STATUS

    def well_values(self, which: str = "signal") -> dict:
        a = getattr(self, which)
        return {f"{L.ROWS[r]}{c + 1}": float(a[r, c]) for r in range(ROWS) for c in range(COLS)
                if math.isfinite(a[r, c])}

    def to_dict(self) -> dict:
        def arr(a):
            return [[None if not math.isfinite(x) else round(float(x), 5) for x in row] for row in a]
        return {"label": self.label, "model": self.model, "task": self.task.to_dict(), "lc": self.lc.to_dict(),
                "volume_ul": arr(self.volume_ul), "conc": arr(self.conc), "signal": arr(self.signal),
                "delivered_ul": arr(self.delivered_ul), "seconds": round(self.seconds, 1),
                "tips_used": self.tips_used, "tips": self.tips, "trough_load_ul": self.trough_load_ul}


# ------------------------------------------------------------------ controllers


def tip_for(task: Task, lc: LiquidClass) -> str:
    """Smallest Flex filter tip whose 90% holds every stroke (plus air gap) and the mix volume."""
    need = max(_stroke_volumes(task)) + max(lc.air_gap_ul, 0.0)
    if lc.mix_cycles > 0:
        need = max(need, min(lc.mix_frac * task.well_ul, 0.9 * TIP_MAX["t1000"]))
    for t in TIPS:
        if need <= 0.9 * TIP_MAX[t]:
            return t
    return "t1000"


def _stroke_volumes(task: Task) -> list[float]:
    if task.kind == "uniform":
        return [task.volume_ul] + ([task.base_ul] if task.base_ul else [])
    d, t = task.volume_ul, task.carry_ul
    v_stock = (d + t) * task.top_fraction
    return [d, t, v_stock, (d + t) - v_stock]


def main_volume(task: Task) -> float:
    """The stroke the liquid class is tuned for: the fill volume, or the dilution's carry."""
    return task.volume_ul if task.kind == "uniform" else task.carry_ul


def _maker_flows(task: Task, tip: str, liquid: str | None = None) -> tuple[float, float, float]:
    """(aspirate, dispense, aspirate delay) from the maker's class for this liquid, tip and volume."""
    liq = LIQUIDS[liquid or task.liquid]
    name = liq["maker"] or "water"
    mc = maker_class(name, tip)
    v = main_volume(task)
    a = by_volume(mc["aspirate"]["flowRateByVolume"], v)
    d = by_volume(mc["dispense"]["flowRateByVolume"], v)
    dl = mc["aspirate"]["delay"]
    return a, d, float(dl["params"]["duration"]) if dl["enable"] else 0.0


def EXPERT(task: Task) -> LiquidClass:
    """My expert liquid class: the doctrine on top of the maker's flow rates.
    - aspirate 1.0 mm above the bottom (design.ASP_Z);
    - uniform fill (one tip set going back to the shared trough): dispense low but above the liquid,
      ABOVE_LIQUID_MM (0.8 mm) over the post-dispense surface; dilution carries (fresh tips each step):
      in the liquid, halfway down plus 0.5 mm, as my dye plan does (design.build, in_liquid);
    - blowout about 10 percent (push-out 10% of the stroke, design._push_out's rule without its 5 uL cap);
    - no dwell for water-like liquids; the maker's aspirate delay for the viscous one;
    - flows: the maker's class for the liquid, tip and volume (water, or glycerol_50 for the viscous
      liquid); cells use my cells preset (labware.FLOW["cells"]), the maker has no cell class;
    - dilutions mix 5 cycles at 60% of the well, as the dye plan does; no pre-wet, touch tip or air gap."""
    task.validate()
    liq = LIQUIDS[task.liquid]
    g = geometry(task.plate)
    if task.kind == "dilution":
        mix_cycles, mix_frac = 5, 0.6
        disp_z = round(float(g.height(task.volume_ul)) * 0.5 + 0.5, 2)
    else:
        mix_cycles, mix_frac = 0, 0.6
        disp_z = round(float(g.height(task.well_ul)) + ABOVE_LIQUID_MM, 2)
    draft = LiquidClass(ASP_Z, disp_z, 100.0, 100.0, 0.1, 0, mix_cycles, mix_frac, 0.0, False, 0.0)
    tip = tip_for(task, draft)
    if liq["maker"] is None:
        qa, qd, delay = L.FLOW["cells"]["aspirate"], L.FLOW["cells"]["dispense"], 0.0
    else:
        qa, qd, delay = _maker_flows(task, tip)
    if liq["water_like"]:
        delay = 0.0
    return draft.replace(asp_flow_ul_s=round(qa, 2), disp_flow_ul_s=round(qd, 2), delay_s=delay)


def maker_default(task: Task) -> LiquidClass:
    """The maker's defaults without my doctrine: the maker's class positions (2 mm above the
    bottom for aspirate and dispense), flows, aspirate delay, push-out and air gap for this tip and volume.
    The maker's classes turn mixing off; a dilution cannot skip mixing, so this mixes 3 cycles at 25% of
    the well (a generic default, ASSUMED, not the maker's)."""
    task.validate()
    liq = LIQUIDS[task.liquid]
    name = liq["maker"] or "water"
    mix_cycles, mix_frac = (3, 0.25) if task.kind == "dilution" else (0, 0.25)
    draft = LiquidClass(2.0, 2.0, 100.0, 100.0, 0.1, 0, mix_cycles, mix_frac, 0.0, False, 0.0)
    tip = tip_for(task, draft)
    mc = maker_class(name, tip)
    v = main_volume(task)
    qa, qd, delay = _maker_flows(task, tip, liquid=task.liquid if liq["maker"] else "water")
    push = by_volume(mc["dispense"]["pushOutByVolume"], v)
    gap = by_volume(mc["aspirate"]["retract"]["airGapByVolume"], v)
    return LiquidClass(
        asp_z_mm=float(mc["aspirate"]["aspiratePosition"]["offset"]["z"]),
        disp_z_mm=float(mc["dispense"]["dispensePosition"]["offset"]["z"]),
        asp_flow_ul_s=round(qa, 2), disp_flow_ul_s=round(qd, 2), blowout_frac=round(push / v, 4),
        prewet_cycles=int(bool(mc["aspirate"]["preWet"])), mix_cycles=mix_cycles, mix_frac=mix_frac,
        delay_s=delay, touch_tip=bool(mc["dispense"]["retract"]["touchTip"]["enable"]), air_gap_ul=round(gap, 2))


# ------------------------------------------------------------------ the stroke list (shared with lhproto)


TROUGH_POOLS = {                  # 12-well reservoir columns per role; a role moves to its next column when full
    "fill": (1, 4, 5, 6, 7, 8),
    "diluent": (1, 4, 5, 6, 7, 8),
    "base": (2, 9, 10, 11),
    "stock": (3,),
}
TROUGH_WASTE = 12
TROUGH_FILL_MAX = 0.9             # of a reservoir column's 15 mL


def trough_dead_ul(asp_z: float) -> float:
    """Dead volume a reservoir column needs at this aspirate height: my 600 uL, or more when the
    height needs it to keep the liquid margin (plus the suction dip S_MARGIN)."""
    return max(DEAD_RES_UL, float(geometry("res12").volume(asp_z + LIQUID_MARGIN_MM + S_MARGIN)))


def plan_strokes(task: Task, lc: LiquidClass, steps: dict | None = None) -> dict:
    """The exact strokes one plate run performs; run_plate and lhproto.render both execute this list.

    Fixed rules (plain code, the same in the twin and the protocol):
    - wells that are empty get their first liquid by contact at DISP_Z_CONTACT (1.0 mm): the base fill of a
      uniform task and the diluent of a dilution, with the same liquid class otherwise and no mixing;
    - a uniform fill keeps one tip set unless a tip would touch other liquid and go back to the shared
      trough (a dispense into the liquid or a mix onto a base): then fresh tips per column;
    - dilutions take fresh tips for the top and every carry, and send the last carry to an empty waste
      column (A12) at WASTE_Z, so every well ends at the same volume;
    - cells: the trough is mixed 2 cycles before every 4th column (cells settle);
    - each reservoir column holds what its strokes draw plus trough_dead_ul, rounded up to 50 uL, at most
      90 percent of 15 mL; a role moves on to its next column (TROUGH_POOLS) when one is full.
    `steps` may override the liquid class per step (base, fill, diluent, top, carry, waste) to describe a
    run that used different settings per step (calibrate does this for the committed dye protocol)."""
    task.validate()
    steps = steps or {}
    g = geometry(task.plate)
    rg = geometry("res12")
    tip = tip_for(task, lc)
    for s_lc in steps.values():
        if TIPS.index(tip_for(task, s_lc)) > TIPS.index(tip):
            tip = tip_for(task, s_lc)
    cap = 0.9 * TIP_MAX[tip]
    cache: dict = {}

    def lc_for(step: str) -> LiquidClass:
        if step not in cache:
            if step in steps:
                slc = steps[step]
            elif step in ("base", "diluent"):
                slc = lc.replace(disp_z_mm=DISP_Z_CONTACT, mix_cycles=0)
            elif step == "waste":
                slc = lc.replace(disp_z_mm=WASTE_Z, mix_cycles=0, touch_tip=False)
            else:
                slc = lc
            cache[step] = (slc, slc.to_dict())
        return cache[step][0]

    def mix_of(slc: LiquidClass, well_ul: float):
        if slc.mix_cycles <= 0:
            return None
        return [int(slc.mix_cycles), round(min(slc.mix_frac * well_ul, cap), 2)]

    out: list = []
    pools = {role: list(cols) for role, cols in TROUGH_POOLS.items()}
    drawn: dict = {}
    zmax: dict = {}
    role_of: dict = {}
    trough_cap = TROUGH_FILL_MAX * rg.max_ul
    pmax = push_max_ul()

    def trough(role: str, vol: float, z: float) -> dict:
        while True:
            c = pools[role][0]
            need = drawn.get(c, 0.0) + ROWS * vol + trough_dead_ul(max(zmax.get(c, 0.0), z))
            if need <= trough_cap:
                drawn[c] = drawn.get(c, 0.0) + ROWS * vol
                zmax[c] = max(zmax.get(c, 0.0), z)
                role_of[c] = role
                return {"lw": "res12", "col": c}
            if len(pools[role]) == 1:
                raise ValueError(f"{task.label()}: needs more {role} than the 12-well reservoir holds")
            pools[role].pop(0)

    def add(step, liquid, src, dst, vol, new_tips, drop_after, mix_after=None, mix_before=None):
        slc = lc_for(step)
        if isinstance(src, str):                     # a reservoir role
            src = trough(src, vol, slc.asp_z_mm)
        out.append({"step": step, "liquid": liquid, "src": src, "dst": dst, "vol": round(float(vol), 3),
                    "tips": tip, "new_tips": bool(new_tips), "drop_after": bool(drop_after),
                    "lc": dict(cache[step][1]), "push_out_ul": round(min(slc.blowout_frac * vol, pmax), 3),
                    "mix_after": mix_after, "mix_before": mix_before})

    P = task.plate
    if task.kind == "uniform":
        cols = list(range(1, task.cols + 1))
        if task.base_ul > 0:
            for i, c in enumerate(cols):
                add("base", "water", "base", {"lw": P, "col": c}, task.base_ul, i == 0, i == len(cols) - 1)
        f = lc_for("fill")
        mix = mix_of(f, task.well_ul)
        above = f.disp_z_mm >= float(g.height(task.well_ul)) + ABOVE_LIQUID_MM - 1e-9
        shared = task.base_ul == 0 or (above and mix is None)
        for i, c in enumerate(cols):
            mb = None
            if LIQUIDS[task.liquid]["settles"] and i % RESUSPEND_EVERY == 0:
                mb = [2, round(min(150.0, cap), 2)]
            add("fill", task.liquid, "fill", {"lw": P, "col": c}, task.volume_ul,
                (i == 0) or not shared, (i == len(cols) - 1) or not shared, mix_after=mix, mix_before=mb)
    else:
        d, t, top = task.volume_ul, task.carry_ul, task.points
        v_stock = round((d + t) * task.top_fraction, 3)
        v_dil_top = round((d + t) - v_stock, 3)
        dil = LIQUIDS[task.liquid]["diluent"]
        targets = [(c, d) for c in range(1, top)] + ([(top, v_dil_top)] if v_dil_top > 0 else []) + [(COLS, d)]
        for i, (c, v) in enumerate(targets):
            add("diluent", dil, "diluent", {"lw": P, "col": c}, v, i == 0, i == len(targets) - 1)
        add("top", task.liquid, "stock", {"lw": P, "col": top}, v_stock, True, True,
            mix_after=mix_of(lc_for("top"), d + t))
        for c in range(top, 1, -1):
            add("carry", task.liquid, {"lw": P, "col": c}, {"lw": P, "col": c - 1}, t, True, c != 2,
                mix_after=mix_of(lc_for("carry"), d + t))
        add("waste", task.liquid, {"lw": P, "col": 1}, {"lw": "res12", "col": TROUGH_WASTE}, t, False, True)
    loads = {f"A{c}": float(math.ceil((drawn[c] + trough_dead_ul(zmax[c])) / 50.0) * 50.0) for c in sorted(drawn)}
    contents = {f"A{c}": role_of[c] for c in sorted(drawn)}
    tracer = [w for w, r in contents.items() if r in ("fill", "stock")]
    return {"label": LABEL, "task": task.to_dict(), "tips": tip, "strokes": out, "trough_load_ul": loads,
            "trough_contents": contents, "tracer_wells": tracer,
            "waste": [f"A{TROUGH_WASTE}"] if task.kind == "dilution" else []}


# ------------------------------------------------------------------ the simulator


class _State:
    def __init__(self, task: Task, plan: dict):
        self.vol = np.zeros((ROWS, COLS))
        self.amt = np.zeros((ROWS, COLS))
        self.u = np.zeros((ROWS, COLS))          # unmixed fraction of the last incoming liquid
        self.c_in = np.zeros((ROWS, COLS))       # concentration of that incoming liquid
        self.t_first = np.full((ROWS, COLS), np.nan)
        self.bub = np.zeros((ROWS, COLS))
        self.delivered = np.zeros((ROWS, COLS))
        self.tvol = np.zeros(COLS + 1)           # troughs A1..A12 at index 1..12
        self.tamt = np.zeros(COLS + 1)
        for w, v in plan["trough_load_ul"].items():
            c = int(w[1:])
            self.tvol[c] = v
            # tracer wells: the uniform fill's liquid (made up to read UNIFORM_SIGNAL) or the dilution's stock (1.0)
            if w in plan["tracer_wells"]:
                self.tamt[c] = v * (tracer_conc(task) if task.kind == "uniform" else 1.0)
        self.t = 0.0
        self.t_resusp = 0.0
        self.tips_used = 0
        self.wet = False
        self.film = np.zeros(ROWS)
        self.film_amt = np.zeros(ROWS)
        self.dz = np.zeros(ROWS)


def _cv_base(theta: Theta, tip: str, v: float) -> float:
    vref = 0.5 * TIP_MAX[tip]
    return theta.cv_tip(tip) * (0.5 + 0.5 * math.sqrt(vref / max(v, 0.1)))


def _ca23(mu: float, sigma: float, q: float, tip: str) -> float:
    """Landau-Levich film scale (capillary number to the 2/3) relative to water at the maximum flow."""
    return ((mu * q / qmax(tip)) / (sigma / 72.0)) ** (2.0 / 3.0)


def _stroke(s: dict, st: _State, th: Theta, rng, noise: bool, plate_geom: WellGeometry, res_geom: WellGeometry):
    lc = s["lc"]
    V, tip = s["vol"], s["tips"]
    liq = LIQUIDS[s["liquid"]]
    mu, sig = liq["mu"], liq["sigma"]
    qm = qmax(tip)
    qa, qd = float(lc["asp_flow_ul_s"]), float(lc["disp_flow_ul_s"])
    if s["new_tips"]:
        st.t += T_PICK
        st.tips_used += ROWS
        st.wet = False
        st.film[:] = 0.0
        st.film_amt[:] = 0.0
        st.dz = rng.normal(0.0, Z_SD, ROWS) if noise else np.zeros(ROWS)
    src, dst = s["src"], s["dst"]
    from_trough = src["lw"] == "res12"
    za = float(lc["asp_z_mm"]) + st.dz
    if s.get("mix_before") and from_trough:          # resuspend the trough (cells)
        n, m = s["mix_before"]
        st.t += n * (m / qa + m / qd) + T_MOVE
        st.t_resusp = st.t
    # ---------------- aspirate
    if from_trough:
        c0 = src["col"]
        v_src = st.tvol[c0]
        c_mean = st.tamt[c0] / v_src if v_src > 0 else 0.0
        h0 = float(res_geom.height(v_src))
        h_end = float(res_geom.height(max(v_src - ROWS * V, 0.0)))
        avail = (v_src - res_geom.volume(np.maximum(za - S_MARGIN, 0.0))) / ROWS
        c_draw = np.full(ROWS, c_mean)
        if liq["settles"]:
            minutes = (st.t - st.t_resusp) / 60.0
            c_draw = c_mean * (1.0 + K_SETTLE * minutes * np.exp(-np.maximum(za, 0.0) / Z_SED))
        c_ext = np.full(ROWS, c_mean)
    else:
        ci = src["col"] - 1
        v_src = st.vol[:, ci]
        c_mean = np.where(v_src > 0, st.amt[:, ci] / np.maximum(v_src, 1e-12), 0.0)
        h0 = plate_geom.height(v_src)
        h_end = plate_geom.height(np.maximum(v_src - V, 0.0))
        avail = v_src - plate_geom.volume(np.maximum(za - S_MARGIN, 0.0))
        lo, hi = np.minimum(c_mean, st.c_in[:, ci]), np.maximum(c_mean, st.c_in[:, ci])
        c_draw = _clip(c_mean + liq["strat"] * st.u[:, ci] * (st.c_in[:, ci] - c_mean), lo, hi)
        c_ext = c_mean
    n_pre = int(lc["prewet_cycles"])
    if n_pre:
        st.t += n_pre * (V / qa + V / qd + T_PREWET)
    d_end = h_end - za
    near = th.k_height * np.exp(-np.maximum(d_end, 0.0) / D0)
    short = _clip(V - avail, 0.0, V)
    occl = _clip((G_OCC - za) / G_OCC, 0.0, 1.0) ** 2
    qa_r = qa / qm
    lag = K_LAG * th.k_flow * mu * qa_r * math.exp(-(float(lc["delay_s"]) + T_RETRACT) / (TAU0 * mu))
    cv = (_cv_base(th, tip, V) * (1.0 + 0.5 * th.k_flow * qa_r ** 2 * math.sqrt(mu)) + 0.5 * near + CV_OCC * occl)
    eps = rng.normal(0.0, 1.0, ROWS) * cv if noise else 0.0
    drawn = V * (1.0 + th.channel_bias) * (1.0 + eps) * (1.0 - lag - near - K_OCC * occl * qa_r) - short
    drawn = _clip(drawn, 0.0, 1.5 * V)
    ext = th.carryover_ul_mm * np.maximum(h0 - za, 0.0) * liq["ext"]
    if from_trough:
        take = float(np.sum(drawn + ext))
        st.tamt[c0] = max(st.tamt[c0] - float(np.sum(c_draw * drawn + c_ext * ext)), 0.0)
        st.tvol[c0] = max(st.tvol[c0] - take, 0.0)
    else:
        st.vol[:, ci] = np.maximum(st.vol[:, ci] - drawn - ext, 0.0)
        st.amt[:, ci] = np.maximum(st.amt[:, ci] - c_draw * drawn - c_ext * ext, 0.0)
    st.t += T_MOVE + V / qa + float(lc["delay_s"])
    gap_ul = float(lc["air_gap_ul"])
    if gap_ul > 0:
        st.t += T_AIRGAP
    drip = np.minimum(DRIP_UL[tip] * liq["drip"] * math.exp(-gap_ul / AG_SCALE), drawn)
    in_tip = drawn - drip + st.film
    amt_tip = c_draw * (drawn - drip) + st.film_amt
    c_tip = np.where(in_tip > 0, amt_tip / np.maximum(in_tip, 1e-12), 0.0)
    # ---------------- dispense
    push = float(s["push_out_ul"])
    rec_frac = th.blowout_eff * (1.0 - math.exp(-push / PUSH_SCALE[tip])) if push > 0 else 0.0
    film_new = V * K_FILM * liq["film"] * _ca23(mu, sig, qd, tip)
    dry = 0.0 if st.wet else K_DRY * V ** (2.0 / 3.0) * liq["film"] * PREWET_KEEP ** n_pre
    zd = float(lc["disp_z_mm"]) + st.dz
    restr = _clip((G_OCC - zd) / G_OCC, 0.0, 1.0) ** 2 * K_OCC * V * (qd / qm)
    st.t += T_MOVE + V / qd + (T_BLOW if push > 0 else 0.0)
    if dst["lw"] == "res12":                         # waste: nothing is read
        st.film = (film_new + restr) * (1.0 - rec_frac) * np.ones(ROWS)
        st.film_amt = st.film * c_tip
        st.wet = True
        if s["drop_after"]:
            st.t += T_DROP
        return
    di = dst["col"] - 1
    v0 = st.vol[:, di]
    out_nom = np.maximum(in_tip - film_new - dry, 0.0)
    h1 = plate_geom.height(v0 + out_nom)
    sub = h1 - zd
    contact = (sub > 0) | ((v0 <= 1e-9) & (zd < DROP_REACH))
    gap = np.maximum(zd - h1, 0.0)
    w = _clip((gap - DROP_REACH) / 2.0, 0.0, 1.0)
    drop = np.where(contact, 0.0, th.k_disp * DROP_UL[tip] * liq["drop"] * w * (1.0 - 0.5 * qd / qm))
    splash = np.where(contact, 0.0, V * K_SPLASH * _clip((gap - 3.0) / 5.0, 0.0, 1.0) * (qd / qm) ** 2)
    touch = bool(lc["touch_tip"])
    drop_left = drop * (1.0 - rec_frac)
    touched = TOUCH_EFF * drop_left if touch else 0.0
    film_left = (film_new + restr) * (1.0 - rec_frac)
    out = np.maximum(in_tip - film_left - drop_left + touched - dry - splash, 0.0)
    ext_in = ext * np.where(contact, 1.0, 0.5 + (0.5 * TOUCH_EFF if touch else 0.0))
    viab = 1.0
    if liq["settles"]:
        viab = 1.0 - K_SHEAR * max(0.0, max(qa, qd) / Q_SAFE - 1.0)
    add_v = out + ext_in
    add_a = (c_tip * out + c_ext * ext_in) * viab
    had = v0 > 1e-9
    c_new = np.where(add_v > 0, add_a / np.maximum(add_v, 1e-12), 0.0)
    st.c_in[:, di] = np.where(had, c_new, st.c_in[:, di])
    u0 = np.where(contact, 1.0, 0.5) * math.exp(-qd / U0_JET)
    st.u[:, di] = np.where(had, u0, 0.0)
    st.vol[:, di] = v0 + add_v
    st.amt[:, di] = st.amt[:, di] + add_a
    if s["step"] == "fill":
        st.delivered[:, di] += add_v
    st.t_first[:, di] = np.where(np.isnan(st.t_first[:, di]), st.t, st.t_first[:, di])
    under = sub > 0
    st.bub[:, di] += np.where(under, (push + gap_ul) * liq["persist"], 0.0)
    if touch:
        st.t += T_TOUCH
    # the tip leaves the liquid with an outside film of this well's liquid
    pick = th.carryover_ul_mm * np.maximum(sub, 0.0) * liq["ext"]
    c_here = np.where(st.vol[:, di] > 0, st.amt[:, di] / np.maximum(st.vol[:, di], 1e-12), 0.0)
    pick = np.minimum(pick, st.vol[:, di])
    st.vol[:, di] -= pick
    st.amt[:, di] = np.maximum(st.amt[:, di] - pick * c_here, 0.0)
    st.film = film_left
    st.film_amt = film_left * c_tip
    st.wet = True
    # ---------------- mix in the destination (explicit cycles at the aspirate height, push-out 0)
    if s.get("mix_after"):
        n, m = s["mix_after"]
        v = st.vol[:, di]
        zm = float(lc["asp_z_mm"]) + st.dz
        avail_m = v - plate_geom.volume(np.maximum(zm - S_MARGIN, 0.0))
        air = np.maximum(m - avail_m, 0.0)
        st.bub[:, di] += air * n * liq["persist"] * 0.5
        frac = np.minimum(m / np.maximum(v, 1e-9), 1.0)
        k = th.mix_eff * frac * n / math.sqrt(mu) * math.sqrt(0.5 + 0.5 * min(qa, qd) / qm)
        st.u[:, di] *= np.exp(-k)
        keep = m * K_FILM * liq["film"] * _ca23(mu, sig, qd, tip)
        c_here = np.where(v > 0, st.amt[:, di] / np.maximum(v, 1e-12), 0.0)
        keep = np.minimum(keep, v)
        st.vol[:, di] = v - keep
        st.amt[:, di] = np.maximum(st.amt[:, di] - keep * c_here, 0.0)
        st.t += n * (m / qa + m / qd) + T_PREWET
    if s["drop_after"]:
        st.t += T_DROP


def _clip(x, lo, hi):
    return np.minimum(np.maximum(x, lo), hi)


def edge_mask() -> np.ndarray:
    e = np.zeros((ROWS, COLS), dtype=bool)
    e[0, :] = e[-1, :] = e[:, 0] = e[:, -1] = True
    return e


def run_plate(task: Task, lc: LiquidClass, theta: Theta | None = None, seed: int = 0, steps: dict | None = None,
              noise: bool = True) -> PlateResult:
    """Simulate one plate (SIMULATED). noise=False gives the expected plate: every random draw at its
    mean, which calibrate fits against. The liquid class is used as given; callers that act on a
    policy's output pass it through envelope.guard first."""
    theta = theta if theta is not None else Theta.prior()
    plan = plan_strokes(task, lc, steps)
    rng = np.random.default_rng(seed)
    st = _State(task, plan)
    pg, rg = geometry(task.plate), geometry("res12")
    for s in plan["strokes"]:
        _stroke(s, st, theta, rng, noise, pg, rg)
    used = ~np.isnan(st.t_first)
    # evaporation from first fill to the read
    minutes = np.where(used, (st.t + READ_DELAY_MIN * 60.0 - np.nan_to_num(st.t_first)) / 60.0, 0.0)
    area = pg.top_area / geometry("plate96").top_area
    evap = theta.evap_ul_min * np.where(edge_mask(), EDGE_FACTOR, 1.0) * area * minutes
    v_now = np.maximum(st.vol - evap, 0.0)
    c_now = np.where(v_now > 0, st.amt / np.maximum(v_now, 1e-12), 0.0)
    vol = np.where(used, v_now, np.nan)
    conc = np.where(used, c_now, np.nan)
    dye = EPS * c_now * pg.height(v_now)
    if noise:
        n1, n2, n3 = (rng.normal(0.0, 1.0, (ROWS, COLS)) for _ in range(3))
    else:
        n1 = n2 = n3 = 0.0
    sig = BLANK + dye * (1.0 + theta.read_cv * n1 + BUBBLE_CV_PER_UL * st.bub * n2) + theta.read_sd * n3
    signal = np.where(used, sig, np.nan)
    delivered = np.where(used, st.delivered, np.nan) if task.kind == "uniform" else np.full((ROWS, COLS), np.nan)
    return PlateResult(task=task, lc=lc, volume_ul=vol, conc=conc, signal=signal, delivered_ul=delivered,
                       bubbles_ul=np.where(used, st.bub, np.nan), seconds=round(st.t, 2), tips_used=st.tips_used,
                       tips=plan["tips"], trough_load_ul=plan["trough_load_ul"], strokes=len(plan["strokes"]))


# ------------------------------------------------------------------ reading a plate back and scoring it


def expected_conc(task: Task) -> np.ndarray:
    """Planned concentration (fraction of the stock) for columns 1..points of a dilution."""
    k = np.arange(1, task.points + 1)
    return task.top_fraction / task.fold ** (task.points - k)


def tracer_conc(task: Task) -> float:
    """Uniform fills: tracer concentration in the trough (fraction of the dye stock), made up so a well
    with the planned volume reads UNIFORM_SIGNAL above the blank."""
    g = geometry(task.plate)
    tot = task.well_ul
    return UNIFORM_SIGNAL * tot / (task.volume_ul * EPS * float(g.height(tot)))


def quantifiable(task: Task) -> np.ndarray:
    """Dilution points whose planned reading is at least LOQ above the blank: the expected dose range
    the reading can score. Points below it are reported but not scored."""
    g = geometry(task.plate)
    return EPS * expected_conc(task) * float(g.height(task.volume_ul)) >= LOQ


def estimates(task: Task, signal: np.ndarray) -> dict:
    """What a person would compute from the plate reading alone (the reader's blank and gain known).
    uniform: delivered uL per well; dilution: concentration per well and the blank read on column 12."""
    g = geometry(task.plate)
    if task.kind == "uniform":
        s = (signal[:, :task.cols] - BLANK) / (EPS * tracer_conc(task))
        if task.base_ul == 0:
            vol = g.volume(np.maximum(s, 0.0))
        else:
            tot = task.well_ul
            vol = np.maximum(s, 0.0) * tot / float(g.height(tot))
        return {"delivered_ul": vol}
    blank = float(np.nanmedian(signal[:, COLS - 1]))
    c = (signal[:, :task.points] - blank) / (EPS * float(g.height(task.volume_ul)))
    return {"conc": c, "blank": blank}


def _longest_run(mask) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def score(task: Task, plate: PlateResult) -> dict:
    """Plate metrics from the reading and the reward, bounded in [0, 1] (in my words: a uniform plate
    scores on low CV and low bias; a serial dilution on covering the expected dose range with low
    variability across replicate rows; small costs for time and tips). SIMULATED."""
    est = estimates(task, plate.signal)
    out: dict = {"label": LABEL, "model": MODEL_STATUS, "kind": task.kind}
    if task.kind == "uniform":
        v = est["delivered_ul"]
        mean = float(np.mean(v))
        cv = 100.0 * float(np.std(v, ddof=1)) / mean if mean > 0 else 100.0
        bias = 100.0 * (mean / task.volume_ul - 1.0)
        quality = math.exp(-cv / CV_SCALE) * math.exp(-abs(bias) / BIAS_SCALE)
        out.update(cv_pct=round(cv, 3), bias_pct=round(bias, 3), mean_ul=round(mean, 3))
    else:
        c = est["conc"]
        want = expected_conc(task)
        q = quantifiable(task)
        med = np.median(c, axis=0)
        log2e = np.log2(np.maximum(med, 1e-9) / want)
        means = np.mean(c, axis=0)
        sds = np.std(c, axis=0, ddof=1)
        rep_cv = np.where(means > 0, 100.0 * sds / np.maximum(means, 1e-12), 100.0)
        n_q = int(q.sum())
        if n_q >= 2:
            slope = float(np.polyfit(np.log2(want[q]), np.log2(np.maximum(med[q], 1e-9)), 1)[0])
            inside = np.abs(log2e[q]) <= LOG2_TOL
            covered = max((_longest_run(inside) - 1) / (n_q - 1), 0.0) if inside.any() else 0.0
            mae = float(np.mean(np.abs(log2e[q])))
            cv = float(np.mean(rep_cv[q]))
            quality = covered * math.exp(-mae / LOG2_SCALE) * math.exp(-cv / REP_CV_SCALE)
        else:
            slope, covered, mae, cv, quality = 0.0, 0.0, float("inf"), 100.0, 0.0
        out.update(cv_pct=round(cv, 3), bias_pct=round(100.0 * (2.0 ** float(np.mean(log2e[q])) - 1.0), 3)
                   if n_q else 0.0,
                   log2_error=[round(float(x), 4) for x in log2e], slope=round(slope, 4),
                   range_covered=round(covered, 4), replicate_cv_pct=[round(float(x), 3) for x in rep_cv],
                   points_scored=n_q, points_below_loq=int(task.points - n_q),
                   mean_abs_log2_error=round(mae, 4), blank=round(est["blank"], 5))
    cost_time = W_TIME * plate.seconds / 3600.0
    cost_tips = W_TIPS * plate.tips_used / 96.0
    out.update(quality=round(quality, 5), cost_time=round(cost_time, 5), cost_tips=round(cost_tips, 5),
               seconds=round(plate.seconds, 1), tips_used=plate.tips_used,
               reward=round(min(max(quality - cost_time - cost_tips, 0.0), 1.0), 5))
    return out


def summary(task: Task, plate: PlateResult, scored: dict | None = None) -> dict:
    """The plate as an observer sees it: per-column and per-channel mean relative error and CV."""
    est = estimates(task, plate.signal)
    col = np.zeros(COLS)
    if task.kind == "uniform":
        rel = est["delivered_ul"] / task.volume_ul - 1.0
        col[:task.cols] = np.mean(rel, axis=0)
    else:
        q = quantifiable(task)
        rel = np.clip(est["conc"] / expected_conc(task) - 1.0, -1.0, 3.0)
        col[:task.points] = np.where(q, np.mean(rel, axis=0), 0.0)
        rel = rel[:, q] if q.any() else np.zeros((ROWS, 1))
    ch = np.mean(rel, axis=1)
    s = scored if scored is not None else score(task, plate)
    return {"column_mean": col, "channel_mean": ch, "cv": s["cv_pct"] / 100.0, "bias": s["bias_pct"] / 100.0}
