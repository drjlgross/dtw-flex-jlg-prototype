"""Plan one assay run on the Flex: plate map, dilution math, step list, checks.

The plan is plain JSON-able data. The same `ops` list drives
- render_flex.py: the protocol file the Opentrons App imports,
- sim.py: the seeded simulator,
- plr_flex.py: the PyLabRobot runner.

Layout (96-well format, 8-channel pipette, 1 column per stroke):
- Dilution plate (deep well, C2): rows A-D = compounds 1-4, series 1;
  rows E-H = the same compounds, series 2 (an independent dilution series).
  Column 1 = vehicle (diluent only). Columns 2..top = 3-fold steps, top highest.
  HTRF: column 12 holds Std0..Std7 (rows A-H), loaded by hand from the manual's
  standard dilution.
- Assay plate (B2): assay column c receives dilution column c. HTRF column 12 =
  negative control (no acceptor). beta-arrestin uses all 12 columns as the kit
  manual does (tube 1 = no agonist, tube 12 = top).
- 384-well format: dilution column c goes to assay column c twice (row offsets
  0 and 1), so each series has 2 technical wells. Columns 13-14 = standards,
  column 12 = negative control, column 15 (offset 0) = standard negative control.

Two rule sets. Assay plans follow the bench rules (plan["ready"]): dead volumes and heights come from the
maker's well shape (labware.WELL_SHAPE), sized so that Raise heights up to the plan's largest value never draws
air; push-out only where the tip ends above the liquid; pauses name every off-deck step; cells and detection
reagents go in at pauses. The dye plans, and assay plans built with Config(legacy=True) (the diagnosis
benchmark's cases), keep the earlier rules exactly.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

from . import labware as L
from .targets import target
from .vendor import kit

DEAD_DEEP_UL = 20.0       # left behind in a deep well after the last 8-channel aspirate (estimate)
DEAD_RES_UL = 600.0       # left in a NEST 12-well trough (estimate; measure at the bench)
DEAD_PCR_UL = 8.0
ASP_Z = 1.0               # Di's doctrine: aspirate low, 1.0 mm on flat bottoms
DISP_Z_CONTACT = 1.0      # dispense low when the tip is fresh or the well is empty
ABOVE_LIQUID_MM = 0.8     # shared tips stay this far above the post-dispense liquid
WASTE_Z = 10.0            # dispense waste high in the trough: no contact
MIN_DILUENT_UL = 60.0     # the beta-arrestin manual's 60 uL per tube; also good for mixing
STOCK_UL_TARGET = {"p1000": 10.0, "p50": 2.0}

# bench rules (assay plans)
OVER_TIP_MM = 0.5         # liquid kept over the tip at a well's last draw and at the lowest point of every mix
LIFT_STEP_MM = 0.5        # Raise heights is offered from 0 up to the plan's largest value in these steps
LIFT_MAX_MM = 0.5         # HTRF plans: the loads cover Raise heights up to this (beta-arrestin: 0, see build)
CELL_MIX_EVERY = 2        # the cells trough is resuspended before every 2nd stroke
CELL_MIX_MIN_UL = {"p1000": 50.0, "p50": 20.0}    # the last resuspension still moves this much per channel
_NEW_FIELDS = ("cells_per_well", "max_lift_mm", "legacy")
# where the stimulation time in a pause comes from
STIM_SOURCE = {"ip1": "manual p5: 30 min to 2 h, to optimize",
               "camp_gs": "manual p6: the appropriate time; 30 min is a starting point",
               "camp_gi": "manual p6 step 3: the appropriate time; 30 min is a starting point",
               "barr": "kit p10"}


@dataclass
class Compound:
    name: str
    role: str = "test"            # "reference" | "test" | "vehicle"
    top_final_uM: float = 10.0    # highest concentration in the assay well
    master_stock_mM: float = 10.0 # operator's stock in 100% DMSO


@dataclass
class Config:
    assay: str = "ip1"
    fmt: str = "96"               # "96" | "384"
    pipette: str = "p1000"        # "p1000" (8-ch 1000 uL) | "p50" (8-ch 50 uL)
    compounds: list = field(default_factory=list)
    fold: float = 3.0
    final_dmso_pct: float = 0.5
    stim_minutes: float | None = None
    fsk_minutes: float | None = None
    fsk_final_uM: float | None = None
    plating_hours: float = 24.0
    dye_top_fraction: float = 0.5  # dye run: top well = this fraction of the dye stock
    dye_layout: str = "plate"      # dye run: "plate" = dilute in the 96-well plate itself (12-well
                                   # reservoir + 96-well plates only); "deep_well" = dilute in a 2 mL
                                   # deep-well plate, then stamp 100 uL into the read plate
    cells_per_well: float | None = None  # operator input (the manuals: optimize it); recorded in the plan
    max_lift_mm: float | None = None     # largest Raise heights the loads cover; None: 0.5 HTRF, 0 beta-arrestin
    legacy: bool = False                 # the earlier rules: the diagnosis benchmark's cases (dye plans always)


def default_compounds(assay: str) -> list:
    ref = target(assay)["reference"]
    if assay == "dye":
        return [Compound("dye stock", "reference", 1.0, 1.0)]  # relative units: stock = 1
    return [
        Compound(ref, "reference", 10.0, 10.0),
        Compound("test-1", "test", 10.0, 10.0),
        Compound("test-2", "test", 10.0, 10.0),
        Compound("test-3", "test", 10.0, 10.0),
    ]


# ----------------------------------------------------------------------------- helpers

def _ceil5(x: float) -> float:
    return float(math.ceil(x / 5.0) * 5.0)


def _floor(x: float, step: float) -> float:
    return float(math.floor(x / step + 1e-9) * step)


def ceil50(x: float) -> float:
    """A trough load: up to the next 50 uL."""
    return float(math.ceil(x / 50.0 - 1e-9) * 50.0)


def _push_out(vol: float) -> float:
    """About 10 percent of the volume (Di's blowout rule), at least 0.5, at most 5 uL."""
    return round(min(5.0, max(0.5, 0.1 * vol)), 2)


def lift_max_mm(cfg: Config) -> float:
    """The largest Raise heights an assay plan's loads cover: 0.5 mm for HTRF; 0 for beta-arrestin, whose kit
    (20 mL of CP reagent) and 60 uL dilution steps leave no room for the dead volumes a lift needs."""
    x = cfg.max_lift_mm if cfg.max_lift_mm is not None else (0.0 if cfg.assay == "barr" else LIFT_MAX_MM)
    if x < 0 or abs(x / LIFT_STEP_MM - round(x / LIFT_STEP_MM)) > 1e-9:
        raise ValueError(f"max_lift_mm {x}: 0 or more, in {LIFT_STEP_MM} mm steps")
    return float(x)


def dead_volumes(lift_mm: float) -> dict:
    """What each source keeps so that 0.5 mm of liquid stays over a tip at ASP_Z + lift_mm (the maker's well shape),
    never less than the earlier estimates."""
    floor = {"res12": DEAD_RES_UL, "deep96": DEAD_DEEP_UL, "pcr96": DEAD_PCR_UL}
    return {lw: max(f, math.ceil(L.inner_volume_ul(lw, ASP_Z + lift_mm + OVER_TIP_MM) * 10 - 1e-6) / 10)
            for lw, f in floor.items()}


class OpBuilder:
    def __init__(self, cfg: Config, pip: dict):
        self.cfg, self.pip = cfg, pip
        self.ops: list[dict] = []
        self.n = 0

    def _tip_for(self, vol: float, mix_vol: float = 0.0) -> str:
        need = max(vol, mix_vol)
        if self.cfg.pipette == "p50":
            return "t50"
        for t in ("t50", "t200", "t1000"):
            if need <= L.TIPS[t]["max_ul"] * 0.9:
                return t
        return "t1000"

    def trip_max(self, tips: str, vol_hint: float) -> float:
        cap = L.TIPS[tips]["max_ul"]
        if self.cfg.pipette == "p50" and vol_hint < 5.0:
            cap = min(cap, L.PIPETTES["p50"]["low_volume_max_ul"])
        return cap * 0.95

    def group(self, step: str, transfers: list[dict], tips: str | None = None, day: int = 1,
              note: str = "") -> dict:
        self.n += 1
        if tips is None:
            biggest = max(max(t["vol"], (t.get("mix_after") or [0, 0])[1],
                              (t.get("mix_before") or [0, 0])[1]) for t in transfers)
            tips = self._tip_for(biggest)
        # never mix more than the tip holds
        mix_cap = round(L.TIPS[tips]["max_ul"] * 0.9, 1)
        for t in transfers:
            for m in ("mix_before", "mix_after"):
                if t.get(m) and t[m][1] > mix_cap:
                    t[m] = [t[m][0], mix_cap]
        # split any transfer larger than one tip-load into trips
        out = []
        for t in transfers:
            cap = self.trip_max(tips, t["vol"])
            if t["vol"] <= cap:
                out.append(t)
                continue
            k = int(math.ceil(t["vol"] / cap))
            part = round(t["vol"] / k, 3)
            for i in range(k):
                tt = copy.deepcopy(t)
                tt["vol"] = part
                tt["push_out"] = _push_out(part)
                if i < k - 1:
                    tt["mix_after"] = None
                if i > 0:
                    tt["mix_before"] = None
                out.append(tt)
        g = {"op": "group", "id": f"g{self.n:03d}", "step": step, "day": day, "tips": tips,
             "transfers": out, "note": note}
        self.ops.append(g)
        return g

    def pause(self, step: str, text: str, minutes: float | None = None, where: str = "",
              day: int = 1, fill: list | None = None) -> None:
        self.n += 1
        op = {"op": "pause", "id": f"p{self.n:03d}", "step": step, "day": day,
              "text": text, "minutes": minutes, "where": where}
        if fill:
            op["fill"] = fill          # troughs filled at this pause: finalize adds their loads to the text
        self.ops.append(op)


def xfer(src, dst, vol, asp_z=ASP_Z, disp_z=DISP_Z_CONTACT, flow=None, mix_before=None,
         mix_after=None, note=""):
    return {"src": {"lw": src[0], "col": src[1], "off": src[2] if len(src) > 2 else 0},
            "dst": {"lw": dst[0], "col": dst[1], "off": dst[2] if len(dst) > 2 else 0},
            "vol": round(float(vol), 3), "asp_z": asp_z, "disp_z": round(disp_z, 2),
            "flow": flow, "mix_before": mix_before, "mix_after": mix_after,
            "push_out": _push_out(vol), "note": note}


def _up(mm: float) -> float:
    """A height rounded up to 0.01 mm, so a height plus a margin keeps the whole margin."""
    return math.ceil(mm * 100 - 1e-6) / 100


def _heights_and_push_outs(ops: list[dict]) -> None:
    """Bench rules on the maker's well shape, in plan order: a tip that goes back to a shared source ends each
    dispense into a filled well ABOVE_LIQUID_MM above the liquid it leaves; push-out only where the tip ends above
    the liquid, so a dispense that ends in the liquid blows no air into cells, standards or dilutions."""
    vol: dict = {}
    for op in ops:
        if op["op"] != "group":
            continue
        for i, tr in enumerate(op["transfers"]):
            s, d = tr["src"], tr["dst"]
            sk = (s["lw"], L.target_well(s["lw"], s["col"], s["off"]))
            dk = (d["lw"], L.target_well(d["lw"], d["col"], d["off"]))
            vol[sk] = vol.get(sk, 0.0) - tr["vol"]
            before = vol.get(dk, 0.0)
            vol[dk] = before + tr["vol"]
            if d["lw"] == "res12":
                continue
            h = L.inner_height_mm(d["lw"], vol[dk])
            if i < len(op["transfers"]) - 1 and before > 0:
                tr["disp_z"] = max(tr["disp_z"], _up(h + ABOVE_LIQUID_MM))
            tr["push_out"] = _push_out(tr["vol"]) if tr["disp_z"] > h else 0.0


def _cell_mixes(n_strokes: int, stroke_uL: float, planned: float, min_mix: float, dead: float,
                floor_load: float = 0.0) -> tuple[float, list]:
    """The cells trough load and the resuspension before each stroke: before every CELL_MIX_EVERY-th stroke, as much
    as planned, but never so much that the trough drops under its dead volume at the bottom of the mix; the load
    keeps the last mix at min_mix or more per channel."""
    at = list(range(0, n_strokes, CELL_MIX_EVERY))
    load = max(ceil50(n_strokes * stroke_uL + dead), ceil50(dead + 8 * min_mix + at[-1] * stroke_uL), floor_load)
    mixes = [None] * n_strokes
    for i in at:
        mixes[i] = [2, min(planned, _floor((load - i * stroke_uL - dead) / 8, 10.0))]
    return load, mixes


def _density(cfg: Config, cells_uL: float, buffer: str) -> str:
    n = cfg.cells_per_well
    if n is None:
        return (f"Add the cells now, in {buffer}, at the density you chose (cells per well is an operator input: "
                "the manual says to optimize it).")
    return f"Add the cells now: {n:g} cells per well, that is {round(n / cells_uL * 1000)} cells per mL of {buffer}."


# ----------------------------------------------------------------------------- planner

def build(cfg: Config) -> dict:
    k = kit(cfg.assay)
    pip = L.PIPETTES[cfg.pipette]
    assay = cfg.assay
    htrf = assay in ("ip1", "camp_gs", "camp_gi")
    ready = assay != "dye" and not cfg.legacy
    if not cfg.compounds:
        cfg.compounds = default_compounds(assay)
    if assay == "barr" and cfg.fmt != "96":
        raise ValueError("PathHunter eXpress is a 96-well kit; 384 needs DiscoverX's modified protocol")
    if assay == "dye" and cfg.fmt != "96":
        raise ValueError("the dye run uses a clear 96-well read plate")
    if cfg.fmt == "384" and cfg.pipette != "p50":
        # 3 uL (IP-One) and 1 uL (Gi forskolin) are below the 1000 uL pipette's 5 uL minimum
        pass  # reported by the pipette-range check below rather than refused here
    fold = 2.0 if assay == "dye" and cfg.fold == 3.0 else cfg.fold
    # liquid heights: the maker's well shape for assay plans, the flat estimate for the earlier rules
    hz = (lambda lw, ul: _up(L.inner_height_mm(lw, ul))) if ready else L.liquid_height_mm
    lift = lift_max_mm(cfg) if ready else 0.0
    dead = dead_volumes(lift) if ready else {"res12": DEAD_RES_UL, "deep96": DEAD_DEEP_UL, "pcr96": DEAD_PCR_UL}

    # -- compounds per dilution row: rows A-D series 1, rows E-H series 2
    comps = list(cfg.compounds)[:4]
    while len(comps) < 4:
        comps.append(Compound("vehicle", "vehicle", 0.0, 0.0))
    rows = []
    for series in (1, 2):
        for i, c in enumerate(comps):
            rows.append({"row": L.ROWS[(series - 1) * 4 + i], "compound": c.name, "role": c.role,
                         "series": series, "idx": i})

    # -- volumes per well
    plate_lw = "plate384" if cfg.fmt == "384" else "plate96"
    if assay == "barr":
        scale = 1.0
        v = {"cells": 100.0, "compound": 10.0, "detection": 55.0}
        final_vol = 165.0
        n_dose_cols = 12
    elif assay == "dye":
        if cfg.dye_layout not in ("plate", "deep_well"):
            raise ValueError("dye_layout is 'plate' or 'deep_well'")
        scale = 1.0
        v = {"well": 100.0} if cfg.dye_layout == "plate" else {"stamp": 100.0}
        final_vol = 100.0
        n_dose_cols = 11
    else:
        scale = 1.0 if cfg.fmt == "384" else 5.0
        v = {name: vol * scale for name, vol, _ in k["steps_384"] if vol is not None}
        final_vol = 20.0 * scale
        n_dose_cols = 11
    top_col = n_dose_cols
    dose_cols = list(range(1, n_dose_cols + 1))
    # assays: column 1 = vehicle. Dye: all 11 columns carry dye (Di: an 11-point curve),
    # and the read plate's column 12 is a water blank.
    vehicle_col = assay != "dye"
    dye_in_plate = assay == "dye" and cfg.dye_layout == "plate"
    wells_per_dil = 2 if cfg.fmt == "384" else 1
    factor = k["compound_factor"]

    # -- serial dilution volumes
    if dye_in_plate:
        # every well ends at the final volume: water D, carry T in and T out
        D = final_vol
        T = round(D / (fold - 1.0), 3)
    else:
        add_vol = v["stamp"] if assay == "dye" else v["compound"]
        needed = wells_per_dil * add_vol + dead["deep96"]
        D = max(MIN_DILUENT_UL, _ceil5(needed))
        T = round(D / (fold - 1.0), 3)

    # -- compound prep: stock (in DMSO) + buffer -> top working concentration
    if dye_in_plate:
        p_work = None
        V_prep = round(D + T, 3)
        v_stock = round(V_prep * cfg.dye_top_fraction, 3)
    elif assay == "dye":
        p_work = None
        v_stock = None
        V_prep = _ceil5(D + T + DEAD_DEEP_UL)
        v_stock = round(V_prep * cfg.dye_top_fraction, 3)
    else:
        p_work = cfg.final_dmso_pct / 100.0 * factor      # DMSO fraction in working solutions
        v_stock = STOCK_UL_TARGET[cfg.pipette]
        V_prep = round(v_stock / p_work, 3)
        while V_prep < D + T + dead["deep96"]:
            v_stock += 1.0
            V_prep = round(v_stock / p_work, 3)
    v_buffer = round(V_prep - v_stock, 3)

    src_rows = []
    for r in rows:
        c = comps[r["idx"]]
        if assay == "dye":
            inter_mM = None
            working_top = cfg.dye_top_fraction        # in units of the dye stock
        elif c.role == "vehicle":
            inter_mM = 0.0
            working_top = 0.0
        else:
            working_top = c.top_final_uM * factor               # uM in the working solution
            inter_mM = working_top / p_work / 1000.0             # mM intermediate in 100% DMSO
        src_rows.append({**r, "intermediate_mM": inter_mM, "working_top_uM": working_top})

    # -- dilution plate map
    dil_map = {}
    for r in src_rows:
        for col in dose_cols:
            steps_down = top_col - col
            conc_w = 0.0 if (col == 1 and vehicle_col) else r["working_top_uM"] / (fold ** steps_down)
            final = conc_w / factor if assay != "dye" else conc_w
            dil_map[f"{r['row']}{col}"] = {"compound": r["compound"], "role": r["role"],
                                          "series": r["series"], "col": col,
                                          "working_uM": conc_w, "final_uM": final}
    if htrf:
        for i, s in enumerate(k["standards_working_nM"]):
            dil_map[f"{L.ROWS[i]}12"] = {"compound": f"Std{i}", "role": "standard",
                                         "working_nM": s, "final_nM": k["standards_final_nM"][i]}

    ob = OpBuilder(cfg, pip)
    # reservoir wells
    RES = {"buffer": 1, "diluent": 2, "cells": 3, "acceptor": 4, "donor": 5, "ldb": 6,
           "forskolin": 7, "detection": 4, "water": 1, "dye": 3, "waste": 12}
    day2 = 2 if assay == "barr" else 1
    min_load: dict[str, float] = {}

    # ---------------------------------------------------------------- day 1 (barr): plate cells
    if assay == "barr":
        if ready:
            load, mixes = _cell_mixes(12, 8 * v["cells"], 150.0, CELL_MIX_MIN_UL["p1000"], dead["res12"],
                                      k["cell_suspension_uL"])
            min_load["A3"] = load
            ob.pause("add_cells", f"Add the cells now: {k['cell_thaw']}. Pour the whole suspension (about "
                     f"{load / 1000:g} mL) into reservoir A3 (slot {L.DECK['reservoir']}) and resume at once; "
                     "cells settle, so the robot mixes the trough before every second stroke.", None, "deck", day=1,
                     fill=["A3"])
        else:
            mixes = [[2, 150.0] if i % 4 == 0 else None for i in range(12)]
        tr = [xfer(("res12", RES["cells"]), (plate_lw, c), v["cells"], flow="cells",
                   mix_before=mixes[i],
                   note="empty well, so one tip set is fine") for i, c in enumerate(range(1, 13))]
        ob.group("plate_cells", tr, tips="t200", day=1,
                 note="kit p9: 100 uL eXpress cells per well")
        if ready:
            ob.pause("plate_cells", f"Take the plate off B2, put its lid on and incubate it {cfg.plating_hours:g} h "
                     "at 37 C, 5% CO2 (kit p9: 24 or 48 h, per the cell-line datasheet). Resume to end this run; "
                     "run the day-2 file after the incubation.", cfg.plating_hours * 60, "37 C, 5% CO2 incubator",
                     day=1)
        else:
            ob.pause("plate_cells", f"Lid the plate. Incubate {cfg.plating_hours:g} h at 37 C, 5% CO2 "
                     "(kit p9: 24 or 48 h, per the cell-line datasheet). Then run day 2.",
                     cfg.plating_hours * 60, "37 C, 5% CO2 incubator", day=1)

    if dye_in_plate:
        # ------------------------------------------------------------ dye, diluted in the 96-well plate itself
        # Needs only a 12-well reservoir and a 96-well plate. Water first into every well (empty wells,
        # one tip set), then the dye stock onto the top column's water, then 10 two-fold carries with fresh
        # tips. The last carry's extra volume goes to an empty waste trough, so every well ends at the same
        # volume (same liquid height = same path length for the camera).
        in_liquid = round(L.liquid_height_mm("plate96", D) * 0.5 + 0.5, 2)
        tr = [xfer(("res12", RES["water"]), ("plate96", c), v_buffer if c == top_col else D,
                   disp_z=DISP_Z_CONTACT, note="empty well") for c in [*range(1, top_col + 1), 12]]
        ob.group("diluent", tr, note="water into columns 1-11 and the column 12 blank, one tip set")
        ob.group("compound_prep", [xfer(("res12", RES["dye"]), ("plate96", top_col), v_stock,
                                        disp_z=in_liquid, mix_after=[5, round(min(0.6 * V_prep, 180.0), 1)],
                                        note="dye stock into the water, then mix")],
                 note="dye stock into column 11's water and mixed: half the stock's strength")
        for c in range(top_col, 1, -1):
            trs = [xfer(("plate96", c), ("plate96", c - 1), T, disp_z=in_liquid,
                        mix_after=[5, round(min(0.6 * (D + T), 180.0), 1)],
                        note=f"{fold:g}-fold step, fresh tips")]
            if c == 2:
                trs.append(xfer(("plate96", 1), ("res12", RES["waste"]), T, disp_z=WASTE_Z,
                                note="extra volume to the waste trough: every well ends at the same volume"))
            ob.group("serial_dilution", trs, note=f"column {c} -> {c - 1}" + (", then column 1 -> waste"
                                                                             if c == 2 else ""))
    else:
        # ------------------------------------------------------------ compound prep
        stock_note = ("dye stock" if assay == "dye"
                      else f"intermediate stock in 100% DMSO ({v_stock:g} uL -> {p_work*100:.2f}% DMSO)")
        stock_src = ("res12", RES["dye"]) if assay == "dye" else ("pcr96", 1)
        ob.group("compound_prep", [xfer(stock_src, ("deep96", top_col), v_stock,
                                        disp_z=DISP_Z_CONTACT, note=stock_note)], day=day2,
                 note=(f"dye stock first, into the empty column {top_col} well" if assay == "dye"
                       else "stock first, into the empty top well"))
        buf_src = RES["water"] if assay == "dye" else RES["buffer"]
        mixv = min(0.6 * V_prep, 800.0)
        prep_mix = [8, round(mixv, 1)]
        if ready:
            # the top well, which every dose comes from, turns over at least 3 times, and keeps its dead volume
            cap = L.TIPS[ob._tip_for(v_buffer, mixv)]["max_ul"] * 0.9
            mv = round(min(mixv, cap, V_prep - dead["deep96"]), 1)
            prep_mix = [max(8, math.ceil(3 * V_prep / mv - 1e-9)), mv]
        ob.group("compound_prep", [xfer(("res12", buf_src), ("deep96", top_col), v_buffer,
                                        disp_z=hz("deep96", V_prep) + ABOVE_LIQUID_MM,
                                        mix_after=prep_mix,
                                        note="buffer onto the stock, then mix")], day=day2,
                 note=("water onto the dye stock, then mix: half the stock's strength" if assay == "dye"
                       else "buffer onto the stock, then mix"))

        # ------------------------------------------------------------ diluent into columns 1..top-1
        dil_src = RES["water"] if assay == "dye" else RES["diluent"]
        tr = [xfer(("res12", dil_src), ("deep96", c), D, disp_z=DISP_Z_CONTACT,
                   note="empty well") for c in range(1, top_col)]
        ob.group("diluent", tr, day=day2,
                 note=(f"water into columns 1-{top_col - 1}, one tip set" if assay == "dye"
                       else "buffer with matched DMSO, so every well carries the same solvent"))

        # ------------------------------------------------------------ serial dilution, top -> col 2 (dye: col 1)
        last_dest = 2 if vehicle_col else 1
        for c in range(top_col, last_dest, -1):
            mv = round(min(0.75 * (D + T), 180.0 if cfg.pipette == "p1000" else 45.0), 1)
            cycles = 5
            if ready:   # the mix leaves the well's dead volume under the tip
                mv = _floor(min(mv, D + T - dead["deep96"]), 5.0)
                cycles = max(5, math.ceil(2.5 * (D + T) / mv - 1e-9))
            ob.group("serial_dilution",
                     [xfer(("deep96", c), ("deep96", c - 1), T,
                           disp_z=hz("deep96", D) * 0.5 + 0.5,
                           mix_after=[cycles, mv], note=f"{fold:g}-fold step, fresh tips (kit: clean tip each step)")],
                     day=day2, note=f"column {c} -> {c - 1}")

    # ---------------------------------------------------------------- assay plate
    assay_map: dict[str, dict] = {}
    exp_vol: dict[str, float] = {}

    def assay_targets(col):
        return [(plate_lw, col, 0)] + ([(plate_lw, col, 1)] if cfg.fmt == "384" else [])

    std_recipe_need = None
    if assay == "dye":
        if not dye_in_plate:
            tr = [xfer(("res12", RES["water"]), ("plate96", 12), v["stamp"], disp_z=DISP_Z_CONTACT,
                       note="water blank first, then dye from lowest to highest with the same tips")]
            tr += [xfer(("deep96", c), ("plate96", c), v["stamp"], disp_z=DISP_Z_CONTACT,
                        note="low to high, one tip set, empty wells") for c in dose_cols]
            ob.group("stamp", tr, day=day2, note="read plate: column 12 water blank, columns 1-11 dye")
        ob.pause("read", "Take the READ plate off the deck. Photograph it from above beside the hand-made "
                 "STD plate, both on the white card or light box. Read absorbance too if a reader is free.",
                 None, "bench")
        for c in dose_cols:
            for ch in range(8):
                assay_map[L.well_name("plate96", ch, c)] = {"kind": "dose", **dil_map[f"{L.ROWS[ch]}{c}"]}
        for ch in range(8):
            assay_map[f"{L.ROWS[ch]}12"] = {"kind": "blank", "compound": "water", "final_uM": 0.0}
    else:
        neg_col = 12 if htrf else None
        cell_cols = list(range(1, 13)) if not htrf else list(range(1, 13))
        if htrf:
            # cells into every assay column (dose + negative control)
            n_str = len(cell_cols) * len(assay_targets(1))
            planned = 150.0 if cfg.pipette == "p1000" else 40.0
            if ready:
                load, mixes = _cell_mixes(n_str, 8 * v["cells"], planned, CELL_MIX_MIN_UL[cfg.pipette],
                                          dead["res12"])
                min_load["A3"] = load
                ob.pause("add_cells", f"{_density(cfg, v['cells'], k['buffer_label'])} Resuspend them gently and pour "
                         f"{load:g} uL into reservoir A3 (slot {L.DECK['reservoir']}). Resume at once: cells settle, "
                         "so the robot mixes the trough before every second stroke.", None, "deck", day=day2,
                         fill=["A3"])
            else:
                mixes = [[2, planned] if i % 4 == 0 else None for i in range(n_str)]
            tr = []
            for i, c in enumerate(cell_cols):
                for tgt in assay_targets(c):
                    tr.append(xfer(("res12", RES["cells"]), tgt, v["cells"], flow="cells",
                                   mix_before=mixes[len(tr)], note="empty well"))
            ob.group("cells", tr, tips="t200" if cfg.pipette == "p1000" else "t50", day=day2,
                     note=("resuspend the trough every 2 strokes; cells settle" if ready
                           else "resuspend the trough every 4 strokes; cells settle"))
        elif ready:     # barr day 2: the plated cells come from the incubator only now
            ob.pause("bring_plate", "Bring the cell plate now: take it from the incubator, take its lid off and put "
                     f"it in B2 with A1 at the back left, in place of the empty plate used for Labware Position "
                     "Check. Then resume.", None, "deck", day=day2)
        # compound: dilution col c -> assay col c, fresh tips per column
        for c in dose_cols:
            tgts = assay_targets(c)
            tr = []
            for j, tgt in enumerate(tgts):
                if assay == "barr":
                    z = 2.0  # inside the 100 uL medium, clear of the cell layer
                    note = "into medium above the cell layer; do not touch the bottom"
                else:
                    after = v["cells"] + v["compound"]
                    z = (DISP_Z_CONTACT if j == 0 and cfg.fmt == "96"
                         else hz(plate_lw, after) + ABOVE_LIQUID_MM)
                    note = "fresh tips per column"
                tr.append(xfer(("deep96", c), tgt, v["compound"], disp_z=z, note=note))
            ob.group("compound", tr, day=day2, note=f"{factor:g}X working solution")
        if htrf:
            ob.group("compound", [xfer(("res12", RES["diluent"]), tgt, v["compound"],
                                       disp_z=hz(plate_lw, v["cells"] + v["compound"]) + ABOVE_LIQUID_MM,
                                       note="matched vehicle for the negative control")
                                  for tgt in assay_targets(neg_col)], day=day2,
                     note="matched vehicle into the negative-control wells")

        # standards (HTRF)
        std_lw, std_targets, stdneg_targets, tot = None, [], [], 0.0
        if htrf:
            std_v = k["standard_well_uL_384"] * scale
            std_buf = k.get("standard_buffer_uL_384", 0.0) * scale
            if cfg.fmt == "96":
                std_lw = "plate96s"
                std_targets = [(std_lw, c, 0) for c in (1, 2, 3)]
                stdneg_targets = [(std_lw, 4, 0)]
            else:
                std_lw = plate_lw
                std_targets = [(plate_lw, c, o) for c in (13, 14) for o in (0, 1)]
                stdneg_targets = [(plate_lw, 15, 0)]
            tot = std_v + std_buf
            std_recipe_need = len(std_targets) * std_v

        def standards():
            ob.group("standards", [xfer(("deep96", 12), t, std_v,
                                        disp_z=DISP_Z_CONTACT if cfg.fmt == "96" else ASP_Z + 0.5,
                                        note="empty wells")
                                   for t in std_targets], day=day2,
                     note="Std0..Std7 down rows A-H, made by hand from the kit's standard dilution")
            ob.group("standards", [xfer(("res12", RES["buffer"]), t, std_v + std_buf,
                                        disp_z=DISP_Z_CONTACT, note="standard negative control")
                                   for t in stdneg_targets], day=day2,
                     note="buffer only: the standard curve's negative control")
            if std_buf:
                ob.group("standards", [xfer(("res12", RES["buffer"]), t, std_buf,
                                            disp_z=hz(plate_lw if cfg.fmt == "384" else "plate96", std_v + std_buf) + ABOVE_LIQUID_MM,
                                            note="kit: 5 uL stimulation buffer on each standard")
                                       for t in std_targets], day=day2,
                         note=f"{std_buf:g} uL stimulation buffer on each standard (kit step)")

        if htrf and not ready:
            standards()

        # incubate with compound
        stim = cfg.stim_minutes or k.get("stim_minutes_default") or k.get("compound_minutes")
        where = "37 C"
        if not ready:
            ob.pause("stimulate", f"Seal the assay plate, incubate {stim:g} min at {where} "
                     f"({k.get('stim_minutes_range', 'kit: 90 min at 37 C')}). Return it to {L.DECK['assay']} "
                     "in the same orientation, then resume.", stim, where, day=day2)
        elif htrf:
            filt = f" {k['cryptate_filter'][0].upper()}{k['cryptate_filter'][1:]}." if k.get("cryptate_filter") else ""
            detect = (f" While it incubates, pour the detection reagents into reservoir {L.DECK['reservoir']}: "
                      f"{{loads}}.{filt} Load the standards into column 12 of the dilution plate "
                      f"({L.DECK['dilution']}): {{standards}} uL of each, Std0 in A12 down to Std7 in H12.")
            meanwhile = (" Meanwhile make the forskolin working solution (just before use, manual p2) and fill "
                         "{loads}." if assay == "camp_gi" else detect)
            ob.pause("stimulate", f"Seal the assay plate, take it off {L.DECK['assay']} and incubate it {stim:g} min "
                     f"at 37 C ({STIM_SOURCE[assay]}).{meanwhile} Then remove the seal, put the plate back in "
                     f"{L.DECK['assay']} with A1 at the back left, and resume.", stim, where, day=day2,
                     fill=["A7"] if assay == "camp_gi" else ["A4", "A5", "A6"])
        else:
            ob.pause("stimulate", f"Take the assay plate off {L.DECK['assay']}, put its lid on and incubate it "
                     f"{stim:g} min at 37 C ({STIM_SOURCE[assay]}). Then take the lid off, put the plate back in "
                     f"{L.DECK['assay']} with A1 at the back left, and resume.", stim, where, day=day2)

        def reagent_add(step, res_key, vol, cols_targets, note):
            # one tip set, dispense above the post-dispense liquid (carryover guard)
            tr = []
            for tgt, before in cols_targets:
                z = hz(tgt[0] if tgt[0] != "plate96s" else "plate96", before + vol) + ABOVE_LIQUID_MM
                tr.append(xfer(("res12", RES[res_key]), tgt, vol, disp_z=z, note=note))
            ob.group(step, tr, day=day2, note=note)

        if assay == "camp_gi":
            fsk = v["forskolin"]
            before = v["cells"] + v["compound"]
            if ready:   # a 1-5 uL drop goes into the well's liquid, so fresh tips for each set of wells
                for c in dose_cols:
                    for t in assay_targets(c):
                        ob.group("forskolin", [xfer(("res12", RES["forskolin"]), t, fsk, disp_z=DISP_Z_CONTACT,
                                                    note="into the liquid, fresh tips")], day=day2,
                                 note="forskolin to dose wells (kit step 4), fresh tips")
                for t in assay_targets(neg_col):
                    ob.group("forskolin", [xfer(("res12", RES["buffer"]), t, fsk, disp_z=DISP_Z_CONTACT,
                                                note="into the liquid, fresh tips")], day=day2,
                             note="negative control gets buffer instead of forskolin, fresh tips")
            else:
                reagent_add("forskolin", "forskolin", fsk,
                            [(t, before) for c in dose_cols for t in assay_targets(c)],
                            "forskolin to dose wells (kit step 4)")
                reagent_add("forskolin", "buffer", fsk, [(t, before) for t in assay_targets(neg_col)],
                            "negative control gets buffer instead of forskolin")
            fsk_min = cfg.fsk_minutes or k["fsk_minutes_default"]
            if ready:
                ob.pause("forskolin", f"Seal the assay plate, take it off {L.DECK['assay']} and incubate it "
                         f"{fsk_min:g} min at 37 C (manual p6 step 5).{detect} Then remove the seal, put the plate "
                         f"back in {L.DECK['assay']} with A1 at the back left, and resume.", fsk_min, "37 C",
                         day=day2, fill=["A4", "A5", "A6"])
            else:
                ob.pause("forskolin", f"Seal, incubate {fsk_min:g} min at 37 C (kit step 5), return, resume.",
                         fsk_min, "37 C", day=day2)

        if htrf:
            if ready:   # the standards right before the detection reagents, both loaded during the last incubation
                standards()
            before = sum(x for n, x in v.items() if n in ("cells", "compound", "forskolin"))
            std_before = tot
            dose_t = [(t, before) for c in dose_cols for t in assay_targets(c)]
            neg_t = [(t, before) for t in assay_targets(neg_col)]
            std_t = [(t, std_before) for t in std_targets]
            sneg_t = [(t, std_before) for t in stdneg_targets]
            order = ["donor", "acceptor"] if assay == "camp_gi" else ["acceptor", "donor"]
            added = 0.0
            for reag in order:
                vol = v[reag]
                bump = lambda lst: [(t, b + added) for t, b in lst]
                if reag == "acceptor":
                    reagent_add("detection", "acceptor", vol, bump(dose_t) + bump(std_t),
                                "acceptor conjugate")
                    reagent_add("detection", "ldb", vol, bump(neg_t) + bump(sneg_t),
                                "negative controls: Lysis & Detection Buffer instead of acceptor")
                else:
                    reagent_add("detection", "donor", vol, bump(dose_t) + bump(neg_t) + bump(std_t) + bump(sneg_t),
                                "donor cryptate to every well")
                added += vol
            if ready:
                cover = k["detect_cover"]
                both = " and the standards plate (B3)" if cfg.fmt == "96" else " (it holds the standards too)"
                them = "them" if cfg.fmt == "96" else "it"
                put = "Put the lid on" if cover == "lid" else "Seal"
                off = "take the lid" if cover == "lid" else "remove the seal"
                off += "s off" if (cover == "lid" and cfg.fmt == "96") else (" off" if cover == "lid" else
                                                                             ("s" if cfg.fmt == "96" else ""))
                ob.pause("detect", f"{put} the assay plate{both} and leave {them} {k['detect_minutes']} min at room "
                         f"temperature ({'manual p5' if assay == 'ip1' else 'manual p6'}). Then {off} and read HTRF "
                         "at 665 nm and 620 nm. Resume to end the run.", k["detect_minutes"], "room temperature",
                         day=day2)
            else:
                ob.pause("detect", f"Lid or seal, {k['detect_minutes']} min at room temperature, then read "
                         f"HTRF 665/620 ({k['readout']}).", k["detect_minutes"], "room temperature", day=day2)
        else:  # barr
            reagent_add("detection", "detection", v["detection"],
                        [(t, v["cells"] + v["compound"]) for c in range(1, 13) for t in assay_targets(c)],
                        "detection working solution; no mixing in the well (kit p22)")
            if ready:
                ob.pause("detect", f"Put the lid on the assay plate without shaking it and leave it "
                         f"{k['detect_minutes']} min at room temperature (kit p22: do not shake the plate or pipette "
                         "up and down). Then take the lid off and read luminescence. Resume to end the run.",
                         k["detect_minutes"], "room temperature", day=day2)
            else:
                ob.pause("detect", f"{k['detect_minutes']} min at room temperature, then read luminescence. "
                         "Do not shake the plate (kit p22).", k["detect_minutes"], "room temperature", day=day2)

        # assay plate map
        for c in range(1, 13):
            for off in ((0, 1) if cfg.fmt == "384" else (0,)):
                for ch in range(8):
                    w = L.well_name(plate_lw, ch, c, off)
                    if htrf and c == neg_col:
                        assay_map[w] = {"kind": "neg_control", "compound": "vehicle", "final_uM": 0.0}
                    else:
                        d = dil_map[f"{L.ROWS[ch]}{c}"]
                        kind = "vehicle" if c == 1 or d["role"] == "vehicle" else "dose"
                        assay_map[w] = {"kind": kind, **d, "tech_rep": off + 1}
        if htrf:
            for (lw_, c, off) in std_targets:
                for ch in range(8):
                    w = L.well_name(lw_ if lw_ != "plate96s" else "plate96", ch, c, off)
                    key = ("standards:" if lw_ == "plate96s" else "") + w
                    s = dil_map[f"{L.ROWS[ch]}12"]
                    assay_map[key] = {"kind": "standard", "compound": s["compound"],
                                      "final_nM": s["final_nM"]}
            for (lw_, c, off) in stdneg_targets:
                for ch in range(8):
                    w = L.well_name(lw_ if lw_ != "plate96s" else "plate96", ch, c, off)
                    key = ("standards:" if lw_ == "plate96s" else "") + w
                    assay_map[key] = {"kind": "std_neg_control", "compound": "buffer"}

    if ready:
        _heights_and_push_outs(ob.ops)
    config = {**asdict(cfg), "compounds": [asdict(c) for c in cfg.compounds]}
    if not ready:
        for key in _NEW_FIELDS:
            config.pop(key)
    plan = {
        "schema": "flexbench.plan/1",
        "config": config,
        "assay": assay, "fmt": cfg.fmt, "pipette": cfg.pipette,
        "kit": {kk: k[kk] for kk in ("kit", "manual", "url", "readout", "plate") if kk in k},
        "kit_not_in_manual": k.get("not_in_manual", []),
        "target": target(assay),
        "volumes_uL": {**v, "final": final_vol, "scale_vs_384": scale},
        "dilution": {"fold": fold, "diluent_uL": D, "carry_uL": T, "top_col": top_col,
                     "prep_volume_uL": V_prep, "stock_uL": v_stock, "buffer_uL": v_buffer,
                     "dmso_working_pct": None if p_work is None else round(p_work * 100, 4),
                     "dmso_final_pct": None if p_work is None else round(p_work * 100 / factor, 4),
                     "compound_factor": factor},
        "plate_lw": plate_lw,
        # pause whose snapshot holds the concentration the cells see (Gi: after forskolin)
        "conc_snapshot": "forskolin" if assay == "camp_gi" else "stimulate",
        # dye run: an independent standard made by hand on a second clear plate, column 1
        "hand_standard": ([{"well": f"{L.ROWS[i]}1", "fraction_of_stock": cfg.dye_top_fraction / (2 ** i)}
                           for i in range(8)] if assay == "dye" else []),
        "rows": src_rows,
        "dilution_map": dil_map,
        "assay_map": assay_map,
        "reservoir": {},   # filled by finalize()
        "ops": ob.ops,
    }
    if ready:
        plan["ready"] = _ready_facts(cfg, k, plan, lift, dead, min_load, std_recipe_need)
    from .checks import finalize
    finalize(plan)
    return plan


def _ready_facts(cfg: Config, k: dict, plan: dict, lift: float, dead: dict, min_load: dict,
                 std_need: float | None) -> dict:
    """What the bench rules add to an assay plan: the Raise heights the loads cover, the dead volumes, the stand-ins,
    the operator's open inputs."""
    used = {tr[s]["lw"] for op in plan["ops"] if op["op"] == "group" for tr in op["transfers"] for s in ("src", "dst")}
    what = dict(L.STAND_IN)
    if cfg.assay == "barr":
        what["plate96"] = ("the kit's 96-well tissue-culture plate on the Corning 360 uL flat definition (day 2: "
                           "Labware Position Check on an empty plate of the same type)")
    else:
        what["plate96"] = (f"a white solid 96-well plate, full area, 100 uL per well ({k['plate_96']}), on the Corning "
                           "360 uL flat definition")
    stand_ins = [{"role": lw, "load_name": L.LABWARE[lw]["load_name"], "what": what[lw]}
                 for lw in ("plate96", "plate384", "plate96s", "deep96") if lw in used]
    inputs = []
    if cfg.assay != "barr":
        inputs.append({"name": "cells per well", "value": cfg.cells_per_well,
                       "note": "the manual: optimize so basal and stimulated signals fall between the standard "
                               "curve's IC10 and IC90" + (f"; {k['plate_96']}" if cfg.fmt == "96" else "")})
        inputs.append({"name": "stimulation (min)", "value": cfg.stim_minutes or k["stim_minutes_default"],
                       "note": STIM_SOURCE[cfg.assay]})
        ref = next((c for c in cfg.compounds if c.role == "reference"), None)
        if cfg.assay == "ip1" and ref is not None:
            inputs.append({"name": f"{ref.name} top dose (uM)", "value": ref.top_final_uM,
                           "note": "open call: check the cell line's EC50 first; at an EC50 of 1 uM, a 10 uM top "
                                   "reaches about 90 percent of the maximum"})
    else:
        inputs.append({"name": "plating time (h)", "value": cfg.plating_hours,
                       "note": "kit p9: 24 or 48 h, per the cell-line datasheet"})
    if cfg.assay == "camp_gi":
        inputs.append({"name": "forskolin final (uM)", "value": cfg.fsk_final_uM,
                       "note": "the manual leaves it open (optimize); A7 is 10X it, made just before use"})
    why_lift = ("the loads cover it" if lift else "the kit's 20 mL of CP reagent and the manual's 60 uL "
                "dilution steps leave no room for the dead volumes a lift needs; use the NEST deep-well plate the "
                "definition describes, or a measured definition")
    return {"rules": "bench", "lift_max_mm": lift, "lift_step_mm": LIFT_STEP_MM,
            "lift_choices_mm": [round(i * LIFT_STEP_MM, 3) for i in range(int(round(lift / LIFT_STEP_MM)) + 1)],
            "lift_note": why_lift, "over_tip_mm": OVER_TIP_MM, "dead_uL": dead, "min_load_uL": min_load,
            "standards_need_uL": std_need, "stand_ins": stand_ins, "operator_inputs": inputs,
            "cells_ok": cfg.fmt != "384",
            "cells_note": ("WATER RUNS ONLY, on a standard-depth Corning 384 flat plate: the kits' low-volume "
                           "plate needs a measured definition first" if cfg.fmt == "384" else "")}
