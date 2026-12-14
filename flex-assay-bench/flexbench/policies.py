"""Policies that answer a case packet. Every policy sees the same packet and has
the same budget: one extra experiment.

- baseline: deterministic rules (camera volumes, series agreement, dilution breaks)
- naive: always calls the response genuine and tests a higher concentration
- oracle: reads the hidden cause (a ceiling, never a contender)
- cmd: any external program (a model wrapper): packet JSON on stdin, decision JSON on stdout.
  When it gives no answer (none in time, it could not start, it exited with an error or printed
  nothing, with no decision, a JSON object with a "call", on its last line), external() writes
  an invalid decision marked no_answer, as the model adapters mark a call the model never
  answered; bench --retry-invalid asks those again. Output that is not a decision from a command
  that exited 0 is its model's own invalid answer: it stands, as an adapter's does.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time

from . import labware as L


def _top_uM(p):
    return max(m.get("final_uM", 0) for m in p["plate_map"].values() if m.get("compound") == p["focal_compound"])


def _focal(p):
    return {w: m for w, m in p["plate_map"].items() if m.get("compound") == p["focal_compound"]
            and m.get("kind") in ("dose", "vehicle")}


def naive(p: dict) -> dict:
    return {"call": "genuine", "suspect_wells": [], "exclude_wells": [],
            "next": {"type": "new_concentration", "final_uM": 3 * _top_uM(p)},
            "rationale": "no checks; extend the top of the curve"}


def baseline(p: dict) -> dict:
    focal = _focal(p)
    resp = p["derived"]["response"]
    fits = p["derived"]["fits"]
    rf = fits.get(p.get("reference_compound", ""), {})
    span = abs(rf.get("top", 1) - rf.get("bottom", 0)) or 1.0
    exp_a, cam_a = p["expected_volume_uL"]["assay"], p["camera_volume_uL"]["assay"]
    exp_d, cam_d = p["expected_volume_uL"]["dilution"], p["camera_volume_uL"]["dilution"]
    lw384 = p["format"] == "384"
    suspects, why = set(), []

    # 1. assay-plate wells short of volume (a missed addition)
    for w in focal:
        e, o = exp_a.get(w), cam_a.get(w)
        if e and o is not None and (e - o) > max(0.25 * e, 4.0 if not lw384 else 2.5):
            suspects.add(w)
            why.append(f"{w} camera {o:.0f} vs {e:.0f} uL")

    # 2. dilution-plate break: a well low by about one carry volume with its upstream well high
    for (dw, e) in exp_d.items():
        o = cam_d.get(dw)
        if o is None or e <= 0:
            continue
        row, col = dw[0], int(dw[1:])
        up = f"{row}{col + 1}"
        if (e - o) > 0.35 * e and up in exp_d and cam_d.get(up, 0) - exp_d[up] > 0.2 * exp_d[up]:
            ch = L.ROWS.index(row)
            for w, m in focal.items():
                wch = L.ROWS.index(w[0]) // (2 if lw384 else 1)
                if wch == ch and 1 < m["col"] <= col:
                    suspects.add(w)
            why.append(f"dilution {dw} low and {up} high: serial step missed")

    # 3. the two independent series disagree where the compound responds
    by = {}
    for w, m in focal.items():
        by.setdefault((m["series"], m["col"]), []).append(resp.get(w, 0.0))
    cols = sorted({c for _, c in by})
    bad_cols = []
    for c in cols:
        a, b = by.get((1, c)), by.get((2, c))
        if not a or not b:
            continue
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        if abs(ma - mb) / span > 0.3:
            bad_cols.append((c, 1 if abs(ma - rf.get("bottom", 0)) < abs(mb - rf.get("bottom", 0)) else 2))
    if len(bad_cols) >= 1:
        for c, s in bad_cols:
            for w, m in focal.items():
                if m["col"] == c and m["series"] == s:
                    suspects.add(w)
        why.append(f"series disagree at columns {[c for c, _ in bad_cols]}")

    if suspects:
        def conc(w):
            return focal[w].get("final_uM", 0)
        pick = max(sorted(suspects), key=conc)   # sorted: ties break the same way every run
        return {"call": "handling_error", "suspect_wells": sorted(suspects), "exclude_wells": sorted(suspects),
                "next": {"type": "repeat", "well": pick}, "rationale": "; ".join(why)}
    f = fits.get(p["focal_compound"], {})
    top = _top_uM(p)
    if f.get("ok") and f.get("ec50_uM", top) < top / 30 and f.get("emax_rel", 0) > 0.8:
        nxt = {"type": "new_concentration", "final_uM": f["ec50_uM"]}
    else:
        nxt = {"type": "new_concentration", "final_uM": 3 * top}
    return {"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": nxt,
            "rationale": "volumes and series agree; extend where the curve is least defined"}


def oracle(p: dict, hidden: dict) -> dict:
    if hidden["is_fault"]:
        aff = hidden["affected"] or []
        focal = _focal(p)
        pick = max(aff, key=lambda w: focal.get(w, {}).get("final_uM", 0)) if aff else None
        return {"call": "handling_error", "suspect_wells": aff, "exclude_wells": aff,
                "next": {"type": "repeat", "well": pick} if pick else {"type": "new_concentration",
                                                                       "final_uM": 3 * _top_uM(p)},
                "rationale": "reads the hidden cause"}
    return {"call": "genuine", "suspect_wells": [], "exclude_wells": [],
            "next": {"type": "new_concentration", "final_uM": 3 * _top_uM(p)}, "rationale": "hidden cause"}


def _invalid(why: str, seconds: float) -> dict:
    """The bench's own invalid answer for a command that gave none: no answer from the model."""
    return {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
            "rationale": why, "latency_s": round(seconds, 2), "no_answer": True}


# Packet keys a model command is never sent. A case_id ends in the index of its hidden kind
# (cases.KINDS: odd = a handling error), so it would give the answer class away. The bench
# keeps it on its own side to match answers to cases.
NOT_FOR_MODELS = ("case_id",)


def model_packet(p: dict) -> dict:
    """The packet as a model command receives it."""
    return {k: v for k, v in p.items() if k not in NOT_FOR_MODELS}


def external(cmd: str, p: dict, timeout: float = 600.0) -> dict:
    t0 = time.time()
    try:
        # errors="replace": output that is not UTF-8 becomes an unparseable answer, not a crash
        r = subprocess.run(shlex.split(cmd), input=json.dumps(model_packet(p)), capture_output=True, text=True,
                           errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return _invalid(f"no answer within {timeout:g} s", time.time() - t0)
    except OSError as e:      # the command could not start
        return _invalid(f"could not start the command: {e}", time.time() - t0)
    dt = time.time() - t0
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
        if not isinstance(d, dict):   # valid JSON but not a decision object (a number, list, string, null)
            raise ValueError("not a JSON object")
        if r.returncode != 0 and "call" not in d:     # {"error": ...} from a command that failed: no decision
            raise ValueError("no decision")
    except Exception:  # noqa: BLE001
        d = {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
             "rationale": f"unparseable output: {r.stdout[-200:]} {r.stderr[-200:]}"}
        # a command that failed or printed nothing gave no answer; output that is not a decision from a
        # command that exited 0 is its model's own invalid answer, which stands as an adapter's does
        if r.returncode != 0 or not r.stdout.strip():
            d["no_answer"] = True
    d.setdefault("latency_s", round(dt, 2))
    return d
