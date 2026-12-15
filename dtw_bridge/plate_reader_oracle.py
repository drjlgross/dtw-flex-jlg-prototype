#!/usr/bin/env python3
"""Hidden-truth plate-reader simulator: turns a compiled manifest into an anonymized readout report.

    python dtw_bridge/plate_reader_oracle.py --manifest dtw_bridge/protocols/run_001.manifest.json

This is the ONLY module that may read the private ground-truth file. dtw_to_flex.py, the priors YAML, generated
protocols, manifests and every report this module writes stay blind to it. Before writing, the report is scanned
and the run aborts if any real gene symbol or role label slipped in.

Model (v0, all parameters come from the priors YAML except the private per-candidate truth):
  * Each well's delivered concentration is drawn around the manifest's simulated mean with its simulated CV, and
    its volume error scales the signal.
  * Cell wells (candidates, vehicle, isotype): index = (1 + effect + bleed) x cell noise x reader noise x volume
    error + additive floor, so vehicle sits at 1.0.
      - effect: Hill response with Emax = emax_gain * |w| * proxy_fidelity(module) when the run's direction matches
        the candidate's therapeutic direction, wrong_direction_fraction of that against it, exactly 0 when w == 0.
      - bleed: off_target_bleed fraction of the other candidates' effect at the same dilution point, larger for
        same-module neighbours.
  * Spike wells are an analyte readout: signal = 1 + plate_gain * a * conc^b with reader and volume noise only.
    The oracle inverts the nominal curve to report measured concentration and % recovery.
  * LoD = mean(vehicle and isotype) + k_sd * sd(vehicle and isotype), on every plate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import statistics
import sys

import numpy as np
import yaml
from scipy.optimize import curve_fit

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PRIORS = HERE / "priors" / "macrophage_ihd_v0.yaml"
DEFAULT_TRUTH = HERE / "oracle" / "private_ground_truth.json"     # the only reader of this file
OUT_DIR = HERE / "outputs"
SCHEMA_VERSION = "0.1"
CELL_KINDS = ("candidate", "vehicle", "isotype", "unused_buffer")
ROLE_WORDS = ("causal_driver", "reverse_causality", "bystander", "trap_mechanism")


class OracleError(SystemExit):
    def __init__(self, msg: str, code: int = 2):
        print(f"plate_reader_oracle: error: {msg}", file=sys.stderr)
        super().__init__(code)


# ---------------------------------------------------------------------------------------------- inputs
def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_truth(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def candidate_truth(truth: dict, priors: dict, proteins: list[str]) -> dict:
    """Per candidate: signed behaviour needed by the simulator. Never leaves this module."""
    fid = priors["proxy_fidelity"]
    lo, hi = fid["bounds"]
    gain = priors["response_model"]["emax_gain"]
    out = {}
    for pid in proteins:
        t = truth["panel"].get(pid)
        if t is None:
            raise OracleError(f"{pid} is not in the ground truth")
        f = min(max(fid["by_module"].get(t["module"], fid["default"]), lo), hi)
        out[pid] = {"w": t["w"], "module": t["module"], "direction": t["direction"],
                    "emax": gain * abs(t["w"]) * f}
    return out


# ---------------------------------------------------------------------------------------------- model
def hill(c: float, n: float, ec50: float) -> float:
    c = max(c, 0.0)
    return c ** n / (ec50 ** n + c ** n)


def shift(ct: dict, run_direction: str, conc: float, rm: dict) -> float:
    """Signed index shift of one candidate at a concentration (0 when it has no true effect)."""
    if ct["w"] == 0:
        return 0.0
    sign = 1.0 if ct["direction"] == run_direction else rm["wrong_direction_fraction"]
    return sign * ct["emax"] * hill(conc, rm["hill_n"], rm["ec50_nM"])


def bleed_for(pid: str, point: int, cts: dict, run_direction: str, nominal: dict, priors: dict) -> float:
    """Off-target bleed into candidate pid from the other candidates, at the same dilution point."""
    ob, rm = priors["off_target_bleed"], priors["response_model"]
    total = 0.0
    for other, ct in cts.items():
        if other == pid:
            continue
        frac = ob["within_module_fraction"] if ct["module"] == cts[pid]["module"] else ob["cross_module_fraction"]
        total += frac * shift(ct, run_direction, nominal[(other, point)], rm)
    return total


def well_order(w: str) -> tuple:
    return int(w[1:]), w[0]


def simulate_plate(manifest: dict, priors: dict, cts: dict, seed: int, plate_key: str) -> dict:
    # seed mixed with a hash of the manifest: the same plate is reproducible, different plates get independent noise
    rng = np.random.default_rng([seed, int(plate_key[:16], 16)])
    wm = manifest["plate"]["well_map"]
    sim = manifest["simulation"]["cv"]["per_well"]
    run_direction = manifest["direction"]
    rm, bn = priors["response_model"], priors["biological_noise"]
    sc, floor_sd = priors["spike_calibration"], priors["off_target_bleed"]["nonspecific_floor_sd"]
    nominal = {(m["id"], m["point"]): m["nominal_conc"] for m in wm.values() if m["kind"] == "candidate"}
    plate_gain = rng.normal(1.0, sc["plate_gain_cv"])
    wells = {}
    for w in sorted(wm, key=well_order):
        m, s = wm[w], sim[w]
        conc = max(0.0, s.get("conc_mean", 0.0) * (1 + rng.normal(0, s.get("conc_cv_pct", 0.0) / 100)))
        reader = 1 + rng.normal(0, bn["reader_cv"])
        vol = 1 + rng.normal(0, s["vol_cv_pct"] / 100)
        entry = {"kind": m["kind"], "id": m["id"], "replicate": m["replicate"], "point": m["point"],
                 "nominal_conc": m["nominal_conc"], "unit": m["unit"]}
        if m["kind"] in CELL_KINDS:
            effect = bleed = 0.0
            if m["kind"] == "candidate":
                effect = shift(cts[m["id"]], run_direction, conc, rm)
                bleed = bleed_for(m["id"], m["point"], cts, run_direction, nominal, priors)
            cell = 1 + rng.normal(0, bn["well_to_well_cv"])
            idx = (1 + effect + bleed) * cell * reader * vol + rng.normal(0, floor_sd)
            entry["index"] = round(max(idx, rm["index_floor"]), 5)
        elif m["kind"] == "spike":
            sig = (1 + plate_gain * sc["a"] * conc ** sc["b"]) * reader * vol
            measured = (max(sig - 1.0, 0.0) / sc["a"]) ** (1 / sc["b"])
            entry["index"] = round(sig, 5)
            entry["measured_conc"] = round(measured, 5)
            entry["recovery_pct"] = round(100 * measured / m["nominal_conc"], 3)
        else:  # matrix_blank: analyte-based readout of buffer alone
            entry["index"] = round(max(1.0 * reader * vol, rm["index_floor"]), 5)
        wells[w] = entry
    return wells


# ---------------------------------------------------------------------------------------------- analysis
def compute_lod(wells: dict, priors: dict) -> dict:
    k = priors["assay"]["limit_of_detection"]["k_sd"]
    veh = [w["index"] for w in wells.values() if w["kind"] == "vehicle"]
    iso = [w["index"] for w in wells.values() if w["kind"] == "isotype"]
    pool = veh + iso
    mean, sd = statistics.fmean(pool), statistics.stdev(pool)
    return {"rule": priors["assay"]["limit_of_detection"]["rule"], "k_sd": k, "n": len(pool),
            "vehicle_isotype_mean": round(mean, 5), "vehicle_isotype_sd": round(sd, 5),
            "lod": round(mean + k * sd, 5),
            "vehicle_mean": round(statistics.fmean(veh), 5), "isotype_mean": round(statistics.fmean(iso), 5)}


def spike_metrics(wells: dict, priors: dict) -> dict:
    lo, hi = priors["assay"]["recovery_acceptance_pct"]
    levels = {}
    for name in priors["assay"]["spike_controls"]:
        if not name.startswith("SPIKE_"):
            continue
        ws = [w for w in wells.values() if w["id"] == name]
        rec = [w["recovery_pct"] for w in ws]
        mean_rec = statistics.fmean(rec)
        levels[name] = {"nominal": ws[0]["nominal_conc"], "unit": ws[0]["unit"], "n": len(ws),
                        "mean_index": round(statistics.fmean(w["index"] for w in ws), 5),
                        "mean_measured_conc": round(statistics.fmean(w["measured_conc"] for w in ws), 5),
                        "recovery_pct": round(mean_rec, 2),
                        "recovery_cv_pct": round(100 * statistics.stdev(rec) / mean_rec, 2) if mean_rec else None,
                        "in_window": lo <= mean_rec <= hi}
    return {"window_pct": [lo, hi], "levels": levels}


def plate_qc(spikes: dict, lod: dict) -> dict:
    lv = spikes["levels"]
    order = [lv["SPIKE_LOW"]["mean_index"], lv["SPIKE_MED"]["mean_index"], lv["SPIKE_HIGH"]["mean_index"]]
    checks = {"spike_recovery_in_window": all(v["in_window"] for v in lv.values()),
              "spike_monotonic_above_vehicle": lod["vehicle_isotype_mean"] < order[0] < order[1] < order[2],
              "lod_defined": lod["lod"] > lod["vehicle_isotype_mean"],
              "isotype_matches_vehicle": abs(lod["isotype_mean"] - lod["vehicle_mean"]) <= 3.0 * lod["vehicle_isotype_sd"] * (2 / 8) ** 0.5}
    reasons = [k for k, ok in checks.items() if not ok]
    return {"status": "pass" if not reasons else "fail", "checks": checks, "failed_checks": reasons}


def fit_response(conc: np.ndarray, idx: np.ndarray, base: float, n: float) -> dict | None:
    f = lambda c, emax, ec50: base + emax * c ** n / (ec50 ** n + c ** n)     # noqa: E731
    top = float(idx[np.argmax(np.abs(idx - base))] - base)
    try:
        p, _ = curve_fit(f, conc, idx, p0=[top, 300.0], bounds=([-10, 0.01], [10, 1e6]), maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    return {"emax_fit": round(float(p[0]), 4), "ec50_nM_fit": round(float(p[1]), 3), "hill_n_fixed": n}


def candidate_summary(wells: dict, lod: dict, priors: dict, proteins: list[str]) -> dict:
    n, min_pts = priors["response_model"]["hill_n"], priors["response_model"]["min_points_above_lod"]
    base = lod["vehicle_isotype_mean"]
    out = {}
    for pid in proteins:
        ws = [w for w in wells.values() if w["kind"] == "candidate" and w["id"] == pid]
        pts = sorted({w["point"] for w in ws})
        means, cvs, concs = [], [], []
        for p in pts:
            pair = [w["index"] for w in ws if w["point"] == p]
            mu = statistics.fmean(pair)
            means.append(mu)
            concs.append(next(w["nominal_conc"] for w in ws if w["point"] == p))
            cvs.append(100 * (statistics.stdev(pair) / mu) if mu else 0.0)
        above = [p for p, mu in zip(pts, means) if mu > lod["lod"]]
        cleared = len(above) >= min_pts
        extreme = max(means, key=lambda x: abs(x - base))
        fit = fit_response(np.array([w["nominal_conc"] for w in ws]), np.array([w["index"] for w in ws]),
                           base, n) if cleared else None
        out[pid] = {"cleared_lod": cleared, "n_points_above_lod": len(above), "points_above_lod": above,
                    "top_dose_mean_index": round(means[pts.index(min(pts))], 4),
                    "max_shift_vs_vehicle": round(extreme - base, 4),
                    "max_shift_over_lod": round(max(means) - lod["lod"], 4),
                    "observed_response": ("increase" if cleared else "none_detected"),
                    "fit": fit, "replicate_cv_pct": round(statistics.median(cvs), 2),
                    "dose_means": {f"{c:g}": round(m, 4) for c, m in zip(concs, means)}}
    return out


# ---------------------------------------------------------------------------------------------- guard
def assert_anonymous(report: dict, truth: dict) -> None:
    """Abort if the report carries a real gene symbol, a role label, or a truth-only field."""
    text = json.dumps(report)
    genes = {v["gene"] for v in truth["panel"].values()}
    bad = [g for g in genes if re.search(r"\b" + re.escape(g) + r"\b", text, re.I)]
    bad += [r for r in ROLE_WORDS if r in text]
    bad += [f'"{k}"' for k in ('"w"', '"module"', '"gene"', '"role"') if k in text]
    if bad:
        raise OracleError(f"report would leak ground truth: {bad}", code=4)


# ---------------------------------------------------------------------------------------------- main
def run_oracle(manifest_path: pathlib.Path, priors_path: pathlib.Path, truth_path: pathlib.Path,
               output: pathlib.Path | None, seed: int) -> dict:
    manifest = json.loads(manifest_path.read_text())
    priors = yaml.safe_load(priors_path.read_text())
    truth = load_truth(truth_path)
    proteins = manifest["proteins"]
    cts = candidate_truth(truth, priors, proteins)
    wells = simulate_plate(manifest, priors, cts, seed, sha256(manifest_path))
    lod = compute_lod(wells, priors)
    spikes = spike_metrics(wells, priors)
    report = {
        "schema_version": SCHEMA_VERSION,
        "run": {"manifest": manifest_path.name, "manifest_sha256": sha256(manifest_path),
                "protocol": manifest["protocol"]["file"], "protocol_sha256": manifest["protocol"]["sha256"],
                "kind": manifest["kind"], "direction": manifest["direction"], "proteins": proteins,
                "priors": priors_path.name, "priors_sha256": sha256(priors_path), "seed": seed},
        "plate_qc": plate_qc(spikes, lod),
        "spike_calibration": spikes,
        "lod": lod,
        "candidates": candidate_summary(wells, lod, priors, proteins),
        "wells": wells,
    }
    assert_anonymous(report, truth)
    output = output or OUT_DIR / (manifest_path.name.replace(".manifest.json", "") + ".readout.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1) + "\n")
    return {"report": report, "path": output}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--priors", type=pathlib.Path, default=DEFAULT_PRIORS)
    ap.add_argument("--truth", type=pathlib.Path, default=DEFAULT_TRUTH)
    ap.add_argument("--output", type=pathlib.Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    res = run_oracle(a.manifest, a.priors, a.truth, a.output, a.seed)
    r = res["report"]
    print(f"wrote {res['path']}")
    print(f"plate QC: {r['plate_qc']['status']}   LoD {r['lod']['lod']:.3f}")
    for pid, c in r["candidates"].items():
        print(f"  {pid}: cleared_lod={c['cleared_lod']} points_above={c['n_points_above_lod']} "
              f"max_shift={c['max_shift_vs_vehicle']:+.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
