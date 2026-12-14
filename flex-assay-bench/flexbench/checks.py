"""Fill in load volumes, tip racks and deck, then check the plan.

Checks run on a noise-free simulation of the plan itself, so the dilution math
is checked by what actually lands in each well, not by a second formula. Assay
plans (plan["ready"]) also get their reagent labels and recipes here, and three
height checks on the maker's well shape: every draw keeps liquid over the tip at
the largest Raise heights, shared tips stay above the liquid, push-out only above
the liquid.
"""
from __future__ import annotations

import math
from collections import Counter

from . import labware as L
from .design import ABOVE_LIQUID_MM, DEAD_DEEP_UL, DEAD_PCR_UL, DEAD_RES_UL, OVER_TIP_MM, ceil50
from .sim import GEOM, Sim, nominal_run
from .vendor import kit

# the conjugate in each HTRF detection trough (A4 acceptor, A5 donor), by kit
DETECTION = {"ip1": ("IP1 d2 reagent working solution (acceptor)",
                     "IP1 Tb cryptate antibody working solution (donor)"),
             "camp_gs": ("cAMP-d2 working solution (acceptor)", "anti-cAMP Eu cryptate working solution (donor)"),
             "camp_gi": ("anti-cAMP d2 working solution (acceptor)", "cAMP Eu cryptate working solution (donor)")}


def _ok(checks, name, ok, detail, level="fail"):
    """level 'fail' blocks a real run; 'warn' is shown but does not block."""
    checks.append({"name": name, "ok": bool(ok), "detail": detail, "level": level})


def strokes(plan: dict):
    """Every mix, draw and dispense in plan order with what it leaves (uL): per trough for the 12-well reservoir (the 8
    channels draw on one trough at once), per well for plates (the A-row well stands for its column). Yields
    ("mix" | "draw", op, transfer, (lw, well), left) and ("dispense", op, transfer, (lw, well), (before, after,
    the tip goes back to a source after it))."""
    vol: dict = {("res12", w): r["load_uL"] for w, r in plan["reservoir"].items()}
    if plan["source_load_uL"]:
        vol[("pcr96", "A1")] = min(plan["source_load_uL"].values())
    if plan.get("standards_load_uL"):
        vol[("deep96", "A12")] = plan["standards_load_uL"]
    for op in plan["ops"]:
        if op["op"] != "group":
            continue
        for i, tr in enumerate(op["transfers"]):
            s = (tr["src"]["lw"], L.target_well(tr["src"]["lw"], tr["src"]["col"], tr["src"]["off"]))
            d = (tr["dst"]["lw"], L.target_well(tr["dst"]["lw"], tr["dst"]["col"], tr["dst"]["off"]))
            ns, nd = (8 if s[0] == "res12" else 1), (8 if d[0] == "res12" else 1)
            if tr.get("mix_before"):
                yield "mix", op, tr, s, vol.get(s, 0.0) - tr["mix_before"][1] * ns
            vol[s] = vol.get(s, 0.0) - tr["vol"] * ns
            yield "draw", op, tr, s, vol[s]
            before = vol.get(d, 0.0)
            vol[d] = before + tr["vol"] * nd
            yield "dispense", op, tr, d, (before / nd, vol[d] / nd, i < len(op["transfers"]) - 1)
            if tr.get("mix_after"):
                yield "mix", op, tr, d, vol[d] - tr["mix_after"][1] * nd


def standards_recipe(k: dict, need_uL: float, buffer: str) -> dict:
    """The manual's standard dilution, scaled so every standard makes need_uL (what the plan loads per well)."""
    r = k["standards_recipe"]
    take, buf, std0 = r["take_uL"], r["buffer_uL"], r["std0_uL"]
    s = max(1, math.ceil(need_uL / min(buf, std0) - 1e-9))
    yields = {"Std0": std0 * s, "Std1": (take + buf) * s, **{f"Std{i}": buf * s for i in range(2, 7)}}
    if r["top_uL"]:
        yields["Std7"] = r["top_uL"] - take * s
        top = f"Std7: {r['top']} {buffer} ({r['page']}); then mix"
    else:
        top = f"Std7: {r['top']}; it must give {need_uL + take * s:g} uL ({r['page']}); then mix"
    lines = [top,
             f"Std6 down to Std1, each from the one before: {take * s:g} uL + {buf * s:g} uL {buffer} (the manual's "
             f"{take:g} + {buf:g}" + (f", times {s}" if s > 1 else "") + "); mix each one (pipette up and down 5 "
             "times) before taking from it",
             f"Std0: {std0 * s:g} uL {buffer}",
             f"Load {need_uL:g} uL of each into the dilution plate's column 12: Std0 in A12 down to Std7 in H12"]
    return {"scale": s, "need_uL": need_uL, "yield_uL": yields, "lines": lines}


def _dmso_recipe(load: float, pct: float, buffer: str) -> str:
    dmso = round(load * pct / 100.0, 1)
    return (f"{dmso:g} uL DMSO + {round(load - dmso, 1):g} uL {buffer} for {load:g} uL: the same DMSO as the "
            "compound working solutions; then mix (invert 10 times)")


def _labels(plan: dict) -> dict:
    """Assay plans: what each trough holds and how to make it, {well: (contents, recipe)}."""
    k, cfg, a = kit(plan["assay"]), plan["config"], plan["assay"]
    pct = plan["dilution"]["dmso_working_pct"]
    load = plan["reservoir_load_uL"]
    if a == "barr":
        parts = k["detection_parts"]
        det = load.get("A4", 0.0)
        mix = " + ".join(f"{det * p / sum(parts):.0f} uL {n}" for p, n in
                         zip(parts, ("Cell Assay Buffer", "Substrate Reagent 1", "Substrate Reagent 2")))
        return {"A1": ("CP reagent (Cell Plating Reagent), pre-warmed", "from the kit (contents, p7)"),
                "A2": (f"CP reagent + {pct:g}% DMSO (diluent)", _dmso_recipe(load.get("A2", 0.0), pct, "CP reagent")),
                "A3": ("eXpress cells: the whole thawed vial in CP reagent (day 1)",
                       f"{k['cell_thaw']}; then mix gently by inverting"),
                "A4": ("detection working solution 19:5:1 (day 2)",
                       f"{mix} ({k['detection_recipe']}); then mix (invert 10 times); {k['detection_stability']}")}
    buf = k["buffer_label"]
    v = plan["volumes_uL"]
    acc, don = DETECTION[a]
    filt = f"; {k['cryptate_filter']}" if k.get("cryptate_filter") else ""
    out = {"A1": (buf, f"{k['buffer_recipe']}; then mix (invert 10 times)"),
           "A2": (f"{buf} + {pct:g}% DMSO (diluent)", _dmso_recipe(load.get("A2", 0.0), pct, buf)),
           "A3": (f"cells in {buf}; " + _density_label(cfg.get("cells_per_well"), v["cells"]),
                  f"{plan['target'].get('cells', 'cells')}, resuspended in {buf}"),
           "A4": (acc, f"{k['detection_recipe']}; mix gently by inversion; {k['detection_stability']}"),
           "A5": (don, f"{k['detection_recipe']}; mix gently by inversion; {k['detection_stability']}" + filt),
           "A6": ("Lysis & Detection Buffer (negative controls, instead of the acceptor)", "from the kit")}
    if a == "camp_gi":
        fsk, f = k["forskolin"], cfg.get("fsk_final_uM")
        x = (v["cells"] + v["compound"] + v["forskolin"]) / v["forskolin"]       # 1 uL in 10 uL: 10X
        if f is None:
            out["A7"] = (f"forskolin {x:g}X (final: operator input) in {buf}",
                         f"{fsk['recipe']}; make it {x:g}X the final concentration you choose; then mix (invert 10 "
                         "times)")
        else:
            per_ml = x * f / (fsk["predilution_mM"] * 1000.0) * 1000.0
            out["A7"] = (f"forskolin {x:g}X = {x * f:g} uM ({f:g} uM final) in {buf}",
                         f"{fsk['recipe']}: {per_ml:g} uL of the 2 mM predilution per mL, then mix (invert 10 "
                         "times). The negative-control wells get buffer instead, without its DMSO")
    return out


def _density_label(n, cells_uL: float) -> str:
    if n is None:
        return "cells per well: operator input"
    return f"{n:g} cells per well ({round(n / cells_uL * 1000)} cells per mL)"


def _tip_racks(plan: dict) -> list[dict]:
    """Assay plans: racks per day, each with a spare column (a failed pick-up has somewhere to go); a two-day plan
    loads on each day only the racks it uses, and each day starts every rack at column 1."""
    days = sorted({op.get("day", 1) for op in plan["ops"] if op["op"] == "group"})
    need = {}
    for d in days:
        for t, n in Counter(op["tips"] for op in plan["ops"] if op["op"] == "group" and op.get("day", 1) == d).items():
            need[(t, d)] = math.ceil((n + 1) / 12)
    slots, out = list(L.TIP_SLOTS), []
    for t in ("t50", "t200", "t1000"):
        for i in range(max((n for (tt, _), n in need.items() if tt == t), default=0)):
            out.append({"tips": t, "load_name": L.TIPS[t]["load_name"], "slot": slots.pop(0) if slots else None,
                        "days": [d for d in days if i < need.get((t, d), 0)]})
    return out


def finalize(plan: dict) -> dict:
    checks: list[dict] = []
    ready = plan.get("ready")
    # 1. how much each source well must hold
    inf = nominal_run(plan, infinite=True)
    res_load, src_load, std_load = {}, {}, 0.0
    for (lw, w), v in inf.drawn.items():
        if lw == "res12":
            res_load[w] = res_load.get(w, 0.0) + v
        elif lw == "pcr96":
            src_load[w] = src_load.get(w, 0.0) + v
        elif lw == "deep96" and w.endswith("12") and plan["assay"] in ("ip1", "camp_gs", "camp_gi"):
            std_load = max(std_load, v)
    if ready:
        dead = ready["dead_uL"]
        plan["reservoir_load_uL"] = {w: max(ceil50(v + dead["res12"]), ready["min_load_uL"].get(w, 0.0))
                                     for w, v in res_load.items()}
        plan["source_load_uL"] = {w: round(v + dead["pcr96"], 1) for w, v in src_load.items()}
        plan["standards_load_uL"] = round(std_load + dead["deep96"], 1) if std_load else 0.0
    else:
        # 8 channels draw from one trough at once: a trough's draw is the sum over channels
        plan["reservoir_load_uL"] = {w: round(math.ceil((v + DEAD_RES_UL) / 50.0) * 50.0, 0)
                                     for w, v in res_load.items()}
        plan["source_load_uL"] = {w: round(v + DEAD_PCR_UL, 1) for w, v in src_load.items()}
        plan["standards_load_uL"] = round(std_load + DEAD_DEEP_UL, 1) if std_load else 0.0
    names = {
        "dye": {"A1": "water", "A3": "dye stock (food dye diluted in water)"},
        "barr": {"A1": "CP reagent", "A2": "CP reagent + matched DMSO (diluent)",
                 "A3": "eXpress cells in CP reagent (day 1)",
                 "A4": "detection working solution 19:5:1 (day 2, make within 8 h... use fresh)"},
    }.get(plan["assay"], {
        "A1": "stimulation buffer (1X)" + (" + IBMX 0.5 mM" if plan["assay"].startswith("camp") else ""),
        "A2": "stimulation buffer + matched DMSO (diluent)",
        "A3": "cells in stimulation buffer",
        "A4": "acceptor working solution (d2)",
        "A5": "donor working solution (cryptate)",
        "A6": "Lysis & Detection Buffer (negative controls)",
        "A7": "forskolin working solution",
    })
    order = sorted(plan["reservoir_load_uL"], key=lambda s: int(s[1:]))
    if ready:
        labels = _labels(plan)
        filled = {w: op["step"] for op in plan["ops"] if op["op"] == "pause" for w in op.get("fill", [])}
        first_day = {}
        for op in plan["ops"]:
            for tr in op.get("transfers", []):
                if tr["src"]["lw"] == "res12":
                    first_day.setdefault(L.target_well("res12", tr["src"]["col"], 0), op.get("day", 1))
        plan["reservoir"] = {w: {"contents": labels[w][0], "load_uL": plan["reservoir_load_uL"][w],
                                 "recipe": labels[w][1],
                                 "when": (f"at the {filled[w].replace('_', '-')} pause" if w in filled
                                          else "before Start") + (f" of day {first_day.get(w, 1)}"
                                                                  if plan["assay"] == "barr" else "")}
                             for w in order}
        for op in plan["ops"]:
            if op["op"] == "pause" and "{loads}" in op["text"]:
                op["text"] = op["text"].replace("{loads}", "; ".join(
                    f"{w}: {plan['reservoir'][w]['load_uL']:g} uL {plan['reservoir'][w]['contents']}"
                    for w in op["fill"] if w in plan["reservoir"]))
            if op["op"] == "pause" and "{standards}" in op["text"]:
                op["text"] = op["text"].replace("{standards}", f"{plan['standards_load_uL']:g}")
    else:
        plan["reservoir"] = {w: {"contents": names.get(w, "?"), "load_uL": plan["reservoir_load_uL"][w]}
                             for w in order}
    # troughs the robot only dispenses into (waste): they start empty
    plan["reservoir_empty"] = sorted({L.target_well("res12", tr["dst"]["col"], 0) for op in plan["ops"]
                                      if op["op"] == "group" for tr in op["transfers"]
                                      if tr["dst"]["lw"] == "res12"} - set(plan["reservoir"]),
                                     key=lambda s: int(s[1:]))

    # 2. tips and deck
    tip_cols = Counter(op["tips"] for op in plan["ops"] if op["op"] == "group")
    if ready:
        tip_racks = _tip_racks(plan)
        racks = dict(Counter(r["tips"] for r in tip_racks))
    else:
        racks = {t: math.ceil(n / 12) for t, n in tip_cols.items()}
        slots = list(L.TIP_SLOTS)
        tip_racks = []
        for t in ("t50", "t200", "t1000"):
            for i in range(racks.get(t, 0)):
                tip_racks.append({"tips": t, "load_name": L.TIPS[t]["load_name"],
                                  "slot": slots.pop(0) if slots else None})
    plan["tip_racks"] = tip_racks
    plan["tip_columns"] = dict(tip_cols)
    _ok(checks, "tip racks fit the deck", all(r["slot"] for r in tip_racks),
        f"{sum(racks.values())} racks ({dict(racks)}) in {len(L.TIP_SLOTS)} free slots; "
        f"tip columns used {dict(tip_cols)}")
    used_lw = {tr[s]["lw"] for op in plan["ops"] if op["op"] == "group" for tr in op["transfers"]
               for s in ("src", "dst")}
    deck = {"trash": L.TRASH_SLOT, "reservoir": L.DECK["reservoir"]}
    if "deep96" in used_lw:
        deck["dilution"] = L.DECK["dilution"]
    if "pcr96" in used_lw:
        deck["source"] = L.DECK["source"]
    deck["read" if plan["assay"] == "dye" else "assay"] = L.DECK["assay"]
    if "plate96s" in used_lw:
        deck["standards"] = L.DECK["standards"]
    plan["deck"] = deck

    # 3. pipette range per stroke
    pip = L.PIPETTES[plan["pipette"]]
    bad = []
    for op in plan["ops"]:
        if op["op"] != "group":
            continue
        for tr in op["transfers"]:
            vol = tr["vol"]
            lo = pip.get("low_volume_min_ul", pip["min_ul"]) if plan["pipette"] == "p50" else pip["min_ul"]
            hi = L.TIPS[op["tips"]]["max_ul"]
            if plan["pipette"] == "p50" and vol < 5.0:
                hi = pip["low_volume_max_ul"]
            if not (lo <= vol <= hi):
                bad.append(f"{op['id']} {op['step']} {vol} uL (range {lo}-{hi})")
            for m in ("mix_before", "mix_after"):
                if tr.get(m) and tr[m][1] > hi:
                    bad.append(f"{op['id']} {m} {tr[m][1]} uL > tip {hi}")
    _ok(checks, "every stroke inside the pipette and tip range", not bad,
        "; ".join(bad[:6]) or f"{pip['load_name']}: all strokes in range")
    vols = {tr["vol"] for op in plan["ops"] if op["op"] == "group" for tr in op["transfers"]}
    if ready and plan["pipette"] == "p50":
        small = sorted(x for x in vols if x < 5.0)
        _ok(checks, "no stroke near the pipette minimum", not small,
            f"strokes under 5 uL run in the 50 uL pipette's low-volume mode, with a wider accuracy spec (Flex "
            f"8-channel 50 uL at 1 uL: 8% CV): {small}" if small else "none", level="warn")
    else:
        small = sorted(x for x in vols
                       if x < 2 * (pip.get("low_volume_min_ul", pip["min_ul"]) if plan["pipette"] == "p50" else pip["min_ul"]))
        _ok(checks, "no stroke near the pipette minimum", not small,
            f"strokes within 2x of the minimum (wider accuracy spec): {small}" if small else "none",
            level="warn")

    # 4. noise-free run with the real loads: dead volume, overflow, concentrations
    sim = Sim(plan, seed=0, nominal=True)
    sim.trace = []      # every touched well after every stroke: a well can overfill mid-run and end fine
    sim.run()
    dead = ready["dead_uL"] if ready else {"res12": DEAD_RES_UL, "deep96": DEAD_DEEP_UL, "pcr96": DEAD_PCR_UL}
    _ok(checks, "dead volume respected (no source runs dry)", not sim.underflows,
        "; ".join(f"{u['lw']} {u['well']} wanted {u['wanted']} had {u['had']}" for u in sim.underflows[:5])
        or f"reservoir dead {dead['res12']:g} uL, deep well {dead['deep96']:g} uL, source {dead['pcr96']:g} uL kept")
    peak = {key: x.vol for key, x in sim.W.items()}
    for snap in sim.trace:
        for lw, w, v, _ in snap["wells"]:
            peak[(lw, w)] = max(peak.get((lw, w), 0.0), v)
    over = [f"{lw} {w} {v:.0f}>{GEOM[lw]['max_ul']:.0f}" for (lw, w), v in peak.items()
            if lw in GEOM and v > GEOM[lw]["max_ul"] + 1e-6]
    _ok(checks, "no well overfills", not over, "; ".join(over[:5]) or "all wells under capacity")

    exp_vol, conc_err, dmso = {}, [], []
    stim = sim.snapshots.get(plan.get("conc_snapshot", "stimulate"), {})
    for key, meta in plan["assay_map"].items():
        lw, w = (("plate96s", key.split(":", 1)[1]) if key.startswith("standards:")
                 else (plan["plate_lw"], key))
        x = sim.W.get((lw, w))
        if x is None:
            continue
        exp_vol[key] = round(x.vol, 2)
        if meta.get("kind") in ("dose",) and plan["assay"] != "dye":
            svol, sspec = stim.get(f"{lw}:{w}", (x.vol, dict(x.s)))
            got = sum(a for k_, a in sspec.items() if k_.startswith("cmp:")) / svol
            want = meta["final_uM"]
            if want > 0 and abs(got - want) / want > 0.01:
                conc_err.append(f"{key} {got:.4g} vs {want:.4g} uM")
            dmso.append(sspec.get("dmso", 0.0) / svol * 100.0)
        if meta.get("kind") in ("vehicle", "neg_control") and plan["assay"] != "dye":
            svol, sspec = stim.get(f"{lw}:{w}", (x.vol, dict(x.s)))
            dmso.append(sspec.get("dmso", 0.0) / svol * 100.0)
        if plan["assay"] == "dye" and meta.get("kind") in ("dose", "vehicle"):
            got = x.s.get("dye", 0.0) / x.vol
            want = meta["final_uM"]
            if want > 0 and abs(got - want) / want > 0.01:
                conc_err.append(f"{key} {got:.4g} vs {want:.4g}")
    plan["expected_volume_uL"] = exp_vol
    _ok(checks, "final concentrations match the plate map (within 1 percent)", not conc_err,
        "; ".join(conc_err[:5]) or "every dose well lands on its planned concentration")
    if dmso:
        lo, hi = min(dmso), max(dmso)
        limit = 1.0
        _ok(checks, "matched vehicle: same DMSO in every compound and vehicle well",
            hi - lo < 0.01, f"DMSO during stimulation {lo:.3f} to {hi:.3f} percent")
        if ready and plan["assay"].startswith("camp"):
            k = kit(plan["assay"])
            f = plan["config"].get("fsk_final_uM")
            fsk = (f or 0.0) / (k["forskolin"]["predilution_mM"] * 1000.0) * 100.0 if "forskolin" in k else 0.0
            total = hi + k["ibmx_dmso_pct"] + fsk
            extra = (f"; forskolin {fsk:.3g}% (A7 made from the 2 mM predilution in DMSO)" if f is not None
                     else "; forskolin: set its final concentration to count its DMSO" if "forskolin" in k else "")
            _ok(checks, "DMSO at or under 1 percent", total <= limit + 1e-9,
                f"total {total:.3f} percent: compound {hi:.3f}% + IBMX {k['ibmx_dmso_pct']:g}% (its 500 mM stock "
                f"is in DMSO){extra} (HTRF kits give no limit; we use 1 percent)")
        else:
            _ok(checks, "DMSO at or under 1 percent", hi <= limit + 1e-9,
                f"max {hi:.3f} percent (PathHunter manual: solvent <= 1 percent; HTRF kits give no limit, "
                "we use the same)")
    big = {w: r["load_uL"] for w, r in plan["reservoir"].items() if r["load_uL"] > 15000}
    _ok(checks, "reservoir troughs under 15 mL", not big, str(big) if big else "all troughs fit")
    small_src = {w: v for w, v in plan["source_load_uL"].items() if v > 100}
    _ok(checks, "source plate wells under 100 uL", not small_src, str(small_src) if small_src else "fits")
    if plan["assay"] == "camp_gi":
        if ready:
            _ok(checks, "forskolin final concentration set", plan["config"].get("fsk_final_uM") is not None,
                "operator input: the Gi manual leaves it open (optimize). Set Config.fsk_final_uM and re-render, "
                "or make A7 at 10X the final concentration you choose", level="warn")
        else:
            _ok(checks, "forskolin final concentration set", plan["config"].get("fsk_final_uM") is not None,
                "the Gi manual says to optimize it; set --fsk-final-uM before a real run", level="warn")
    if ready:
        _ready_checks(plan, checks)
    plan["robot_seconds_nominal"] = round(sim.robot_seconds(), 1)
    plan["checks"] = checks
    return plan


def _ready_checks(plan: dict, checks: list) -> None:
    """Assay plans: heights on the maker's well shape, standards, open inputs, stand-ins, the kit's CP reagent."""
    ready, k = plan["ready"], kit(plan["assay"])
    lift = ready["lift_max_mm"]
    short, low, under = [], [], []
    for kind, op, tr, (lw, w), x in strokes(plan):
        if kind in ("mix", "draw"):
            over = L.inner_height_mm(lw, x) - (tr["asp_z"] + lift)
            if over < OVER_TIP_MM - 1e-6:
                short.append(f"{op['id']} {op['step']} {kind} {lw} {w}: {x:.1f} uL left, {over:+.2f} mm")
            continue
        before, after, returns = x
        if lw == "res12":
            continue
        h = L.inner_height_mm(lw, after)
        if returns and before > 0 and tr["disp_z"] < h + ABOVE_LIQUID_MM - 1e-6:
            low.append(f"{op['id']} {op['step']} {lw} {w}: tip {tr['disp_z']} mm, liquid {h:.2f} mm")
        if tr["push_out"] and tr["disp_z"] <= h:
            under.append(f"{op['id']} {op['step']} {lw} {w}: push-out {tr['push_out']} uL, tip under the liquid")
    _ok(checks, f"every draw keeps {OVER_TIP_MM:g} mm of liquid over the tip at Raise heights up to {lift:g} mm",
        not short, "; ".join(short[:5]) or f"last draws and the bottom of every mix, on the maker's well shape; dead "
                                            f"volumes {ready['dead_uL']}")
    _ok(checks, "shared tips end 0.8 mm above the liquid they leave", not low,
        "; ".join(low[:5]) or "every dispense into a filled well before the tip goes back to a source")
    _ok(checks, "push-out only where the tip ends above the liquid", not under,
        "; ".join(under[:5]) or "dispenses that end in the liquid have push-out 0")
    if ready["standards_need_uL"]:
        rec = standards_recipe(k, plan["standards_load_uL"], k["buffer_label"])
        plan["standards_recipe"] = rec
        _ok(checks, "standard dilution makes the standards load", min(rec["yield_uL"].values()) >= rec["need_uL"],
            f"the manual's recipe x{rec['scale']} gives {min(rec['yield_uL'].values()):g} uL or more of each, for "
            f"{rec['need_uL']:g} uL loaded")
    for x in ready["operator_inputs"]:
        if x["name"] == "cells per well":
            _ok(checks, "cells per well set", x["value"] is not None,
                f"operator input: {x['note']}. Set Config.cells_per_well to record it in the plan and on the A3 "
                "label", level="warn")
    if plan["fmt"] == "384":
        _ok(checks, "384 low-volume plate: measured definition for cells", False,
            f"{L.LABWARE['plate384']['load_name']} is a standard-volume plate; the kits' low-volume plate needs a "
            "measured definition before any run, water or cells. Water runs only on a standard-depth Corning 384 "
            "flat plate that matches the definition", level="warn")
    if plan["assay"] == "barr":
        load, pct = plan["reservoir_load_uL"], plan["dilution"]["dmso_working_pct"]
        thaw = k["cell_suspension_uL"] - 100.0                  # the vial's 0.1 mL is freezing medium
        cp = thaw + load.get("A1", 0.0) + load.get("A2", 0.0) * (1 - pct / 100.0)
        _ok(checks, "CP reagent fits the kit", cp <= k["cp_reagent_uL"] + 1e-6,
            f"{cp / 1000:.2f} mL of the 100-datapoint kit's {k['cp_reagent_uL'] / 1000:g} mL (cells "
            f"{thaw / 1000:g} mL, A1 {load.get('A1', 0.0):g} uL, A2 {load.get('A2', 0.0):g} uL)", level="warn")
