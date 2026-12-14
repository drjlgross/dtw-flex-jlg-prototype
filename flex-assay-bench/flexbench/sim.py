"""Seeded simulator that executes a plan's ops channel by channel.

It tracks per-well volume and contents (compound pmol, DMSO, cells, reagents,
standards), applies pipetting error and injected faults, and emits:
- a Flex-style run log (commands with start and end times from a timing model),
- top-down camera volume estimates per well,
- an assay-specific reader export (HTRF 620/665 counts or luminescence RLU),
- snapshots at each pause.

The robot log, like the real Flex log, does NOT say which nozzle missed: the
Flex tip sensor is per pipette, not per nozzle. Faults are visible only through
their consequences (volumes, signals).
"""
from __future__ import annotations

import copy
import random
from collections import defaultdict

from . import labware as L
from . import pharm

GEOM = L.LABWARE

# pipetting error: systematic bias and per-stroke CV, by tip size (simulated)
PIP_CV = {"t50": 0.020, "t200": 0.012, "t1000": 0.010}
PIP_CV_LOW = 0.05     # P50 below 5 uL
CAM = {"plate96": (0.06, 1.0), "plate96s": (0.06, 1.0), "plate384": (0.10, 0.8),
       "deep96": (0.10, 3.0)}

T_PICK, T_DROP, T_MOVE = 7.0, 5.0, 2.5


class Well:
    __slots__ = ("vol", "s")

    def __init__(self, vol=0.0, s=None):
        self.vol = vol
        self.s = defaultdict(float, s or {})

    def take(self, v):
        v = min(v, max(self.vol, 0.0))
        if self.vol <= 0:
            return 0.0, {}
        f = v / self.vol
        part = {k: a * f for k, a in self.s.items()}
        for k in part:
            self.s[k] -= part[k]
        self.vol -= v
        return v, part

    def add(self, v, part):
        self.vol += v
        for k, a in part.items():
            self.s[k] += a


def initial_contents(plan: dict, infinite: bool = False) -> dict:
    """Source wells as the operator loads them. `infinite` = enough of everything
    (used once to measure how much each source well must hold)."""
    big = 1e9
    W: dict[tuple, Well] = {}
    d = plan["dilution"]
    p_work = (d["dmso_working_pct"] or 0.0) / 100.0
    assay = plan["assay"]
    res = plan.get("reservoir_load_uL", {})

    def rv(i, default):
        return big if infinite else res.get(f"A{i}", default)

    # reservoir troughs
    if assay == "dye":
        W[("res12", "A1")] = Well(rv(1, 0.0), {"water": 1.0})
        W[("res12", "A3")] = Well(rv(3, 0.0), {"dye": 1.0})          # dye per uL = stock units
    else:
        W[("res12", "A1")] = Well(rv(1, 0.0), {})
        W[("res12", "A2")] = Well(rv(2, 0.0), {"dmso": p_work})
        W[("res12", "A3")] = Well(rv(3, 0.0), {"cells": 1.0})
        if assay == "barr":
            W[("res12", "A4")] = Well(rv(4, 0.0), {"detection": 1.0})
        else:
            W[("res12", "A4")] = Well(rv(4, 0.0), {"acceptor": 1.0})
            W[("res12", "A5")] = Well(rv(5, 0.0), {"donor": 1.0})
            W[("res12", "A6")] = Well(rv(6, 0.0), {"ldb": 1.0})
        if assay == "camp_gi":
            W[("res12", "A7")] = Well(rv(7, 0.0), {"forskolin": 1.0})
    # per-uL contents -> scale by volume
    for key, w in W.items():
        w.s = defaultdict(float, {k: a * w.vol for k, a in w.s.items()})
    # compound intermediate stocks, source plate column 1
    src = plan.get("source_load_uL", {})
    for r in plan["rows"]:
        if assay == "dye":
            continue
        well = f"{r['row']}1"
        vol = big if infinite else src.get(well, 0.0)
        s = {"dmso": vol}
        if r["role"] != "vehicle":
            s[f"cmp:{r['compound']}"] = r["intermediate_mM"] * 1000.0 * vol  # uM * uL = pmol
        W[("pcr96", well)] = Well(vol, s)
    # HTRF standards, dilution plate column 12 (fmol = nM * uL)
    if assay in ("ip1", "camp_gs", "camp_gi"):
        for i in range(8):
            vol = big if infinite else plan.get("standards_load_uL", 0.0)
            nM = plan["dilution_map"][f"{L.ROWS[i]}12"]["working_nM"]
            W[("deep96", f"{L.ROWS[i]}12")] = Well(vol, {"analyte_fmol": nM * vol})
    return W


class Sim:
    def __init__(self, plan: dict, seed: int = 0, faults: list | None = None, nominal: bool = False,
                 infinite: bool = False):
        self.plan = plan
        self.rng = random.Random(seed)
        self.nominal = nominal
        self.faults = {(f["group"], f["transfer"], f["channel"]): f for f in (faults or [])}
        self.W = initial_contents(plan, infinite=infinite)
        self.events: list[dict] = []
        self.t = 0.0
        self.snapshots: dict[str, dict] = {}
        self.underflows: list[dict] = []
        self.drawn: dict[tuple, float] = defaultdict(float)
        self.bias = 0.0 if nominal else self.rng.gauss(0.0, 0.01)   # this pipette's systematic error
        self.trace: list | None = None    # set to [] to record well states after each stroke (digital twin)

    # ------------------------------------------------------------------ helpers
    def well(self, lw, name):
        key = (lw, name)
        if key not in self.W:
            self.W[key] = Well()
        return self.W[key]

    def _log(self, ctype, params, dur, status="succeeded"):
        ev = {"id": f"c{len(self.events):05d}", "commandType": ctype, "params": params,
              "startedAt": round(self.t, 2), "completedAt": round(self.t + dur, 2), "status": status}
        self.t += dur
        self.events.append(ev)

    def _flow(self, tr, tips):
        key = tr.get("flow") or tips
        return L.FLOW.get(key, L.FLOW[tips])

    def _delivered(self, vol, tips, low):
        if self.nominal:
            return vol
        cv = PIP_CV_LOW if low else PIP_CV[tips]
        return max(0.0, vol * (1.0 + self.bias + self.rng.gauss(0.0, cv)))

    # ------------------------------------------------------------------ run
    def run(self, days=None) -> "Sim":
        for op in self.plan["ops"]:
            if days is not None and op.get("day", 1) not in days:
                continue
            if op["op"] == "pause":
                self.snapshots[op["step"]] = {f"{lw}:{w}": (x.vol, dict(x.s)) for (lw, w), x in self.W.items()}
                self._log("waitForResume", {"message": op["text"], "step": op["step"]}, 0.0)
                if op.get("minutes"):
                    self.t += op["minutes"] * 60.0   # off-deck time, not robot time
                continue
            self._group(op)
        return self

    def _group(self, g):
        tips = g["tips"]
        self._log("pickUpTip", {"group": g["id"], "step": g["step"], "tipRack": tips}, T_PICK)
        for ti, tr in enumerate(g["transfers"]):
            fl = self._flow(tr, tips)
            low = self.plan["pipette"] == "p50" and tr["vol"] < 5.0
            src, dst = tr["src"], tr["dst"]
            if tr.get("mix_before"):
                reps, mv = tr["mix_before"]
                self._log("mix", {"group": g["id"], "labware": src["lw"], "column": src["col"], "off": src["off"],
                                  "volume": mv, "repetitions": reps},
                          T_MOVE + reps * 2 * mv / fl["aspirate"])
            vols = []
            parts = []
            for ch in range(8):
                f = self.faults.get((g["id"], ti, ch))
                v = self._delivered(tr["vol"], tips, low)
                if f is not None:
                    v = v * f.get("fraction", 0.0)
                sw = self.well(src["lw"], L.well_name(src["lw"], ch, src["col"], src["off"]))
                avail = sw.vol
                got, part = sw.take(v)
                self.drawn[(src["lw"], L.well_name(src["lw"], ch, src["col"], src["off"]))] += v
                if got + 1e-9 < v:
                    self.underflows.append({"group": g["id"], "step": g["step"], "lw": src["lw"],
                                            "well": L.well_name(src["lw"], ch, src["col"], src["off"]),
                                            "wanted": round(v, 2), "had": round(avail, 2)})
                vols.append(got)
                parts.append(part)
            self._log("aspirate", {"group": g["id"], "labware": src["lw"],
                                   "wellName": L.target_well(src["lw"], src["col"], src["off"]),
                                   "volume": tr["vol"], "flowRate": fl["aspirate"], "z": tr["asp_z"],
                                   "col": src["col"], "off": src["off"]},
                      T_MOVE + tr["vol"] / fl["aspirate"])
            self._snap(src, vols=vols, parts=parts)
            for ch in range(8):
                dw = self.well(dst["lw"], L.well_name(dst["lw"], ch, dst["col"], dst["off"]))
                dw.add(vols[ch], parts[ch])
            self._log("dispense", {"group": g["id"], "labware": dst["lw"],
                                   "wellName": L.target_well(dst["lw"], dst["col"], dst["off"]),
                                   "volume": tr["vol"], "flowRate": fl["dispense"], "z": tr["disp_z"],
                                   "pushOut": tr["push_out"], "col": dst["col"], "off": dst["off"]},
                      T_MOVE + tr["vol"] / fl["dispense"] + 0.5)
            self._snap(dst)
            if tr.get("mix_after"):
                reps, mv = tr["mix_after"]
                self._log("mix", {"group": g["id"], "labware": dst["lw"], "column": dst["col"], "off": dst["off"],
                                  "volume": mv, "repetitions": reps},
                          reps * 2 * mv / fl["aspirate"])
        self._log("dropTipInPlace", {"group": g["id"]}, T_DROP)

    def _snap(self, loc: dict, vols=None, parts=None) -> None:
        """Twin trace: the touched wells' state after the stroke just logged (and, on an
        aspirate, what each channel's tip now holds)."""
        if self.trace is None:
            return
        names = list(dict.fromkeys(L.well_name(loc["lw"], ch, loc["col"], loc["off"]) for ch in range(8)))
        wells = [(loc["lw"], w, self.W[(loc["lw"], w)].vol, dict(self.W[(loc["lw"], w)].s)) for w in names]
        tips = None
        if vols is not None:
            tips = [(v, dict(p)) for v, p in zip(vols, parts)]
        self.trace.append({"event": len(self.events) - 1, "wells": wells, "tips": tips})

    # ------------------------------------------------------------------ observations
    def robot_seconds(self) -> float:
        return sum(e["completedAt"] - e["startedAt"] for e in self.events if e["commandType"] != "waitForResume")

    def camera(self, lws=("plate96", "plate384", "plate96s", "deep96")) -> dict:
        """Top-down volume estimate per well (uL). Noise grows in narrow or deep wells."""
        out: dict[str, dict] = {}
        for (lw, w), x in sorted(self.W.items()):
            if lw not in lws:
                continue
            rel, absn = CAM[lw]
            if self.nominal:
                obs = x.vol
            else:
                obs = max(0.0, x.vol * (1.0 + self.rng.gauss(0.0, rel)) + self.rng.gauss(0.0, absn))
            out.setdefault(lw, {})[w] = round(obs, 1)
        return out

    def reader(self, truths: dict) -> dict:
        """Reader export for the assay plate (and standards plate). truths: compound -> truth dict."""
        plan = self.plan
        assay = plan["assay"]
        v = plan["volumes_uL"]
        stim = self.snapshots.get(plan.get("conc_snapshot", "stimulate"), {})
        out = {}
        for key, meta in plan["assay_map"].items():
            if key.startswith("standards:"):
                lw, w = "plate96s", key.split(":", 1)[1]
            else:
                lw, w = plan["plate_lw"], key
            x = self.W.get((lw, w))
            if x is None:
                continue
            if assay == "dye":
                conc = x.s.get("dye", 0.0) / x.vol if x.vol > 0 else 0.0
                path = L.liquid_height_mm(lw, x.vol)
                a = 1.2 * conc * path       # absorbance-like, arbitrary units
                noise = 1.0 if self.nominal else (1.0 + self.rng.gauss(0.0, 0.02))
                out[key] = {"abs": round(a * noise + (0 if self.nominal else self.rng.gauss(0.0, 0.003)), 4)}
                continue
            # compound concentration during stimulation (uM)
            snap = stim.get(f"{lw}:{w}")
            if snap:
                svol, sspec = snap
            else:
                svol, sspec = x.vol, dict(x.s)
            resp = 0.0
            for k_, a in sspec.items():
                if k_.startswith("cmp:") and svol > 0:
                    c = a / svol
                    t = truths.get(k_[4:])
                    if t:
                        resp = max(resp, pharm.response(t, c))
            cell_frac = x.s.get("cells", 0.0) / v["cells"] if v.get("cells") else 0.0
            if assay == "barr":
                det = x.s.get("detection", 0.0) / v["detection"]
                rlu = pharm.lum_rlu(cell_frac, det, resp)
                if not self.nominal:
                    rlu *= 1.0 + self.rng.gauss(0.0, pharm.LUM_CV)
                out[key] = {"rlu": round(rlu, 1)}
                continue
            # HTRF
            final_vol = v["final"]
            if meta.get("kind") in ("standard", "std_neg_control"):
                an = x.s.get("analyte_fmol", 0.0) / x.vol if x.vol > 0 else 0.0
            else:
                fsk = x.s.get("forskolin", 0.0) / v["forskolin"] if "forskolin" in v else 1.0
                an_nominal = pharm.analyte_nM(assay, cell_frac, resp, fsk)
                an = an_nominal * final_vol / x.vol if x.vol > 0 else 0.0
            acc = x.s.get("acceptor", 0.0) / v["acceptor"]
            don = x.s.get("donor", 0.0) / v["donor"]
            ratio = pharm.htrf_ratio(assay, an, acc)
            c620 = pharm.K620 * don
            if not self.nominal:
                c620 *= 1.0 + self.rng.gauss(0.0, pharm.READ_CV)
            c665 = c620 * ratio / 1e4
            if not self.nominal:
                c665 *= 1.0 + self.rng.gauss(0.0, pharm.READ_CV)
            out[key] = {"620": round(c620, 1), "665": round(c665, 1)}
        return out


def nominal_run(plan: dict, infinite: bool = False) -> Sim:
    return Sim(plan, seed=0, nominal=True, infinite=infinite).run()


def eligible_fault_sites(plan: dict, steps=("compound_prep", "serial_dilution", "compound", "stamp",
                                              "detection", "cells")) -> list[dict]:
    sites = []
    for g in plan["ops"]:
        if g["op"] != "group" or g["step"] not in steps:
            continue
        for ti, tr in enumerate(g["transfers"]):
            for ch in range(8):
                sites.append({"group": g["id"], "transfer": ti, "channel": ch, "step": g["step"],
                              "src": tr["src"], "dst": tr["dst"], "vol": tr["vol"]})
    return sites


def affected_wells(plan: dict, faulty: Sim, clean: Sim, tol: float = 0.15) -> list[str]:
    """Assay-plate wells whose compound or reagent content differs from the
    fault-free twin by more than `tol` (relative)."""
    out = []
    for key in plan["assay_map"]:
        lw, w = (("plate96s", key.split(":", 1)[1]) if key.startswith("standards:")
                 else (plan["plate_lw"], key))
        a, b = faulty.W.get((lw, w)), clean.W.get((lw, w))
        if a is None or b is None:
            continue
        for k in set(a.s) | set(b.s):
            ref = b.s.get(k, 0.0)
            if ref <= 1e-9:
                continue
            if abs(a.s.get(k, 0.0) - ref) / ref > tol:
                out.append(key)
                break
    return sorted(out, key=L.well_key)
