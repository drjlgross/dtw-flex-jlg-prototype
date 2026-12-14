"""Dye run: inject a fault, then find it from the plate image alone.

All 8 rows carry the same 2-fold series, so each well is compared with the
median of its column. A missed serial-dilution stroke leaves one row pale from
the miss downward; a missed stamp leaves one well empty.
"""
from __future__ import annotations

import random
import statistics

from . import labware as L
from .sim import Sim, affected_wells, eligible_fault_sites

PALE_FLOOR = 0.015   # 5 x the simulated reader's absolute noise (0.003)


PLACE = {"deep96": "dilution-plate", "plate96": "plate", "res12": "reservoir"}


def describe(site: dict) -> str:
    """A fault site in plain words."""
    ch, src, dst = site["channel"], site["src"], site["dst"]
    nozzle = f"nozzle {ch + 1} (row {L.ROWS[ch]})"
    if src["lw"] == "res12":
        frm = {1: "the water trough", 3: "the dye trough"}.get(src["col"], f"trough {src['col']}")
    else:
        frm = f"{PLACE[src['lw']]} column {src['col']}"
    what = {"serial_dilution": "the carry", "stamp": "the transfer", "compound_prep": "the dye stroke",
            "diluent": "the water stroke"}.get(site["step"], "the stroke")
    if dst["lw"] == "res12":
        what = "the waste stroke"
    to = "the waste trough" if dst["lw"] == "res12" else f"{PLACE[dst['lw']]} column {dst['col']}"
    return f"{site['step'].replace('_', ' ')}: {nozzle} missed {what} from {frm} to {to}"


def make_dye_case(plan: dict, seed: int, step: str | None = None) -> dict:
    rng = random.Random(seed)
    steps = (step,) if step else tuple(dict.fromkeys(op["step"] for op in plan["ops"] if op["op"] == "group"))
    sites = eligible_fault_sites(plan, steps=steps)
    if not sites:   # e.g. --step stamp on the in-plate layout, which has no stamp
        have = sorted({op["step"] for op in plan["ops"] if op["op"] == "group"})
        raise ValueError(f"this plan has no {step!r} strokes to miss; its steps are {', '.join(have)}")
    site = rng.choice(sites)
    fault = {"type": "missed_transfer", "group": site["group"], "transfer": site["transfer"],
             "channel": site["channel"], "step": site["step"], "where": describe(site)}
    faulty = Sim(plan, seed=seed, faults=[fault]).run()
    clean = Sim(plan, seed=seed).run()
    reads = faulty.reader({})
    clean_reads = clean.reader({})
    cam = faulty.camera(lws=("plate96", "deep96"))

    def visible(w):
        """A changed well counts only if the change shows: volume off by 15 percent,
        or absorbance off by 15 percent and by more than PALE_FLOOR (the pale end is noise)."""
        vf, vc = faulty.W[("plate96", w)].vol, clean.W[("plate96", w)].vol
        af, ac = reads[w]["abs"], clean_reads[w]["abs"]
        return abs(vf - vc) > 0.15 * max(vc, 1e-9) or abs(af - ac) > max(0.15 * ac, PALE_FLOOR)

    aff = [w for w in affected_wells(plan, faulty, clean) if visible(w)]
    return {"fault": fault, "reads": reads, "clean_reads": clean_reads, "camera": cam,
            "affected": sorted(aff, key=L.well_key), "events": faulty.events, "robot_seconds": faulty.robot_seconds(),
            "seed": seed}


def find_fault(plan: dict, reads: dict, camera: dict) -> dict:
    """Deterministic check: pale wells against the column median, empty wells by camera."""
    exp = plan["expected_volume_uL"]
    cam = camera.get("plate96", {})
    suspects, why = set(), []
    for w, e in exp.items():
        o = cam.get(w)
        if o is not None and e > 0 and abs(e - o) > max(0.3 * e, 4.0):   # 30%: about 4.5 camera SDs
            suspects.add(w)
            why.append(f"{w} camera {o:.0f} uL, plan {e:.0f} uL")
    for c in range(1, 12):
        col = {f"{L.ROWS[r]}{c}": reads[f"{L.ROWS[r]}{c}"]["abs"] for r in range(8)}
        med = statistics.median(col.values())
        for w, a in col.items():
            # off by 40 percent AND by 5 noise SDs, paler or darker: the pale end of the series is noise
            if abs(a - med) > max(0.4 * med, PALE_FLOOR):
                suspects.add(w)
                why.append(f"{w} absorbance {a:.3f} vs column median {med:.3f}")
    return {"suspect_wells": sorted(suspects, key=L.well_key), "rationale": "; ".join(why[:6]) or "nothing stands out"}


def score_dye(case: dict, found: dict) -> dict:
    aff, sus = set(case["affected"]), set(found["suspect_wells"])
    tp = len(aff & sus)
    prec = tp / len(sus) if sus else (1.0 if not aff else 0.0)
    rec = tp / len(aff) if aff else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"detected": bool(sus) == bool(aff), "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(f1, 3), "n_affected": len(aff), "n_flagged": len(sus)}


def sweep(plan: dict, n: int = 200, clean_n: int = 200, first_seed: int = 1) -> dict:
    """Many seeded runs, one random miss each, plus clean runs for false alarms."""
    by: dict[str, dict] = {}
    for seed in range(first_seed, first_seed + n):
        c = make_dye_case(plan, seed)
        s = score_dye(c, find_fault(plan, c["reads"], c["camera"]))
        b = by.setdefault(c["fault"]["step"], {"n": 0, "perfect": 0, "f1": [], "invisible": 0})
        b["n"] += 1
        b["perfect"] += s["f1"] == 1.0
        b["f1"].append(s["f1"])
        b["invisible"] += s["n_affected"] == 0
    fp = 0
    for seed in range(first_seed + 10_000, first_seed + 10_000 + clean_n):
        sim = Sim(plan, seed=seed).run()
        fp += bool(find_fault(plan, sim.reader({}), sim.camera(lws=("plate96", "deep96")))["suspect_wells"])
    return {"n": n, "clean_n": clean_n, "clean_fp": fp,
            "by_step": {k: {"n": v["n"], "perfect": v["perfect"], "invisible": v["invisible"],
                            "mean_f1": round(statistics.mean(v["f1"]), 3)} for k, v in sorted(by.items())}}
