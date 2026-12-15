#!/usr/bin/env python3
"""End-to-end smoke test: compile two plates, read them with the oracle, check leakage, calibration and biology.

    .venv/bin/python dtw_bridge/test_smoke.py          # prints a summary table, exit code 0 on success
    .venv/bin/python -m pytest dtw_bridge/test_smoke.py -v

This test reads the private truth file for exactly two reasons: to get the real gene symbols it must prove are
absent from every artifact, and to cross-check the expected roles it hard-codes below. Nothing else outside
plate_reader_oracle.py does.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys

import pytest
import yaml

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PROTO_DIR, OUT_DIR = HERE / "protocols", HERE / "outputs"
YAML_PATH = HERE / "priors" / "macrophage_ihd_v0.yaml"
TRUTH_PATH = HERE / "oracle" / "private_ground_truth.json"

RUNS = {
    "run_001": {"proteins": ["IMM_PROT_01", "IMM_PROT_02", "IMM_PROT_03", "IMM_PROT_04"], "direction": "inhibit"},
    "run_002": {"proteins": ["IMM_PROT_05", "IMM_PROT_06", "IMM_PROT_07", "IMM_PROT_08"], "direction": "activate"},
    # run_002 has no activate-direction driver other than 06, so this plate puts 02 under activate as well
    "run_003": {"proteins": ["IMM_PROT_01", "IMM_PROT_02", "IMM_PROT_04", "IMM_PROT_06"], "direction": "activate"},
}
# What the assay must show. Drivers perturbed in their therapeutic direction clear LoD; traps and bystanders do not.
# Drivers perturbed against their direction are modelled as weak or opposite, so they must not clear either.
MUST_CLEAR = {"run_001": ["IMM_PROT_04"], "run_002": ["IMM_PROT_06"], "run_003": ["IMM_PROT_02", "IMM_PROT_06"]}
MUST_NOT_CLEAR = {"run_001": ["IMM_PROT_01", "IMM_PROT_03", "IMM_PROT_02"],
                  "run_002": ["IMM_PROT_05", "IMM_PROT_07", "IMM_PROT_08"],
                  "run_003": ["IMM_PROT_01", "IMM_PROT_04"]}
EXPECTED_ROLE = {"IMM_PROT_01": "reverse_causality_trap", "IMM_PROT_05": "reverse_causality_trap",
                 "IMM_PROT_03": "bystander", "IMM_PROT_07": "bystander",
                 "IMM_PROT_02": "causal_driver", "IMM_PROT_04": "causal_driver",
                 "IMM_PROT_06": "causal_driver", "IMM_PROT_08": "causal_driver"}
ROLE_WORDS = ("causal_driver", "reverse_causality", "bystander")


def sh(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=ROOT)


@pytest.fixture(scope="module")
def pipeline() -> dict:
    """Compile both plates, run the oracle on both, return every artifact path and parsed readout."""
    res = {}
    for name, cfg in RUNS.items():
        proto, manifest = PROTO_DIR / f"{name}.py", PROTO_DIR / f"{name}.manifest.json"
        readout = OUT_DIR / f"{name}.readout.json"
        c = sh(HERE / "dtw_to_flex.py", "--proteins", *cfg["proteins"], "--direction", cfg["direction"],
               "--output", proto)
        assert c.returncode == 0, f"compile {name} failed:\n{c.stdout}\n{c.stderr}"
        o = sh(HERE / "plate_reader_oracle.py", "--manifest", manifest, "--output", readout)
        assert o.returncode == 0, f"oracle {name} failed:\n{o.stdout}\n{o.stderr}"
        res[name] = {"protocol": proto, "manifest": manifest, "readout": readout,
                     "report": json.loads(readout.read_text()), "man": json.loads(manifest.read_text())}
    return res


def gene_symbols() -> set[str]:
    return {v["gene"] for v in json.loads(TRUTH_PATH.read_text())["panel"].values()}


# ------------------------------------------------------------------------------------------ anti-leakage
def test_no_gene_symbols_anywhere(pipeline):
    genes = gene_symbols()
    assert len(genes) == 8
    targets = [YAML_PATH, HERE / "dtw_to_flex.py", HERE / "plate_reader_oracle.py"]
    for r in pipeline.values():
        targets += [r["protocol"], r["manifest"], r["readout"]]
    for path in targets:
        text = path.read_text()
        hits = [g for g in genes if re.search(r"\b" + re.escape(g) + r"\b", text, re.I)]
        assert not hits, f"gene symbol(s) {hits} found in {path.relative_to(ROOT)}"


def test_no_roles_or_raw_effect_sizes_in_outputs(pipeline):
    for r in pipeline.values():
        for path in (r["manifest"], r["readout"], r["protocol"]):
            text = path.read_text()
            assert not [w for w in ROLE_WORDS if w in text], f"role label in {path.name}"
        rep = r["report"]
        flat = json.dumps(rep)
        assert '"w"' not in flat and '"module"' not in flat and '"gene"' not in flat
        # nothing in a candidate summary may point at the truth: only measured quantities
        for c in rep["candidates"].values():
            assert set(c) == {"cleared_lod", "n_points_above_lod", "points_above_lod", "top_dose_mean_index",
                              "max_shift_vs_vehicle", "max_shift_over_lod", "observed_response", "fit",
                              "replicate_cv_pct", "dose_means"}


def test_only_the_oracle_reads_the_truth_file():
    readers = [p.name for p in HERE.glob("*.py") if "private_ground_truth" in p.read_text()]
    assert sorted(readers) == ["plate_reader_oracle.py", "test_smoke.py"], readers
    assert "private_ground_truth" not in YAML_PATH.read_text()
    for p in PROTO_DIR.glob("*.py"):
        assert "private_ground_truth" not in p.read_text()


def test_expected_roles_match_truth():
    """The hard-coded expectations in this file must agree with the truth file, or the checks below mean nothing."""
    panel = json.loads(TRUTH_PATH.read_text())["panel"]
    assert {k: v["role"] for k, v in panel.items()} == EXPECTED_ROLE


# ------------------------------------------------------------------------------------------ geometry
def test_plate_geometry_and_cap(pipeline):
    cap = yaml.safe_load(YAML_PATH.read_text())["panel"]["max_candidates_per_plate"]
    for name, r in pipeline.items():
        assert len(r["man"]["proteins"]) <= cap
        wm = r["man"]["plate"]["well_map"]
        assert len(wm) == 96
        kinds = {c: {m["kind"] for w, m in wm.items() if int(w[1:]) == c} for c in range(1, 13)}
        assert all(kinds[c] == {"candidate"} for c in range(1, 9))
        assert all(kinds[c] == {"spike", "matrix_blank"} for c in (9, 10))
        assert kinds[11] == {"vehicle"} and kinds[12] == {"isotype"}
        assert r["man"]["simulation"]["opentrons_simulate"]["ok"] is True
        assert r["man"]["simulation"]["opentrons_simulate"]["matches_bench_simulator"] is True


# ------------------------------------------------------------------------------------------ calibration and QC
def test_spike_calibration_and_qc(pipeline):
    for name, r in pipeline.items():
        rep = r["report"]
        lv = rep["spike_calibration"]["levels"]
        veh = rep["lod"]["vehicle_isotype_mean"]
        low, med, high = (lv[k]["mean_index"] for k in ("SPIKE_LOW", "SPIKE_MED", "SPIKE_HIGH"))
        assert high > med > low > veh, f"{name}: {high} {med} {low} {veh}"
        lo, hi = rep["spike_calibration"]["window_pct"]
        for k, v in lv.items():
            assert lo <= v["recovery_pct"] <= hi, f"{name} {k} recovery {v['recovery_pct']}"
        assert rep["plate_qc"]["status"] == "pass", rep["plate_qc"]
        lod = rep["lod"]
        assert abs(lod["lod"] - (lod["vehicle_isotype_mean"] + 3.0 * lod["vehicle_isotype_sd"])) < 1e-4


# ------------------------------------------------------------------------------------------ biology
@pytest.mark.parametrize("run", list(RUNS))
def test_biological_separation(pipeline, run):
    cands = pipeline[run]["report"]["candidates"]
    for pid in MUST_CLEAR[run]:
        assert cands[pid]["cleared_lod"], f"{run} {pid} should clear LoD: {cands[pid]}"
        assert cands[pid]["fit"] is not None
    for pid in MUST_NOT_CLEAR[run]:
        assert not cands[pid]["cleared_lod"], f"{run} {pid} should stay below LoD: {cands[pid]}"


def test_oracle_is_deterministic(pipeline):
    r = pipeline["run_001"]
    again = OUT_DIR / "run_001.determinism_check.json"
    try:
        o = sh(HERE / "plate_reader_oracle.py", "--manifest", r["manifest"], "--output", again)
        assert o.returncode == 0, o.stderr
        assert json.loads(again.read_text()) == r["report"]
    finally:
        again.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------ summary table
def summary_rows(pipeline) -> list[list[str]]:
    rows = []
    for name, r in pipeline.items():
        rep = r["report"]
        for pid, c in rep["candidates"].items():
            expected = (pid in MUST_CLEAR[name]) if (pid in MUST_CLEAR[name] or pid in MUST_NOT_CLEAR[name]) else None
            ok = "ok" if expected is None or expected == c["cleared_lod"] else "MISMATCH"
            fit = f"{c['fit']['ec50_nM_fit']:.0f}" if c["fit"] else "-"
            rows.append([name, rep["run"]["direction"], pid, "yes" if c["cleared_lod"] else "no",
                         f"{c['max_shift_vs_vehicle']:+.2f}", fit, f"{c['replicate_cv_pct']:.1f}",
                         "clear" if expected else "stay below", ok])
    return rows


def print_summary(pipeline) -> None:
    print("\nPlate QC and spike-in calibration")
    print(f"{'run':8} {'QC':5} {'LoD':>6} {'veh':>6} | " + " | ".join(f"{k:^22}" for k in ("SPIKE_LOW", "SPIKE_MED", "SPIKE_HIGH")))
    for name, r in pipeline.items():
        rep = r["report"]
        lv = rep["spike_calibration"]["levels"]
        cells = " | ".join(f"idx {lv[k]['mean_index']:5.2f} rec {lv[k]['recovery_pct']:6.1f}%"
                           for k in ("SPIKE_LOW", "SPIKE_MED", "SPIKE_HIGH"))
        print(f"{name:8} {rep['plate_qc']['status']:5} {rep['lod']['lod']:6.3f} {rep['lod']['vehicle_isotype_mean']:6.3f} | {cells}")
    print("\nCandidates")
    head = ["run", "dir", "candidate", "cleared", "max shift", "EC50 nM", "rep CV%", "expected", "check"]
    rows = summary_rows(pipeline)
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*head))
    print(fmt.format(*["-" * w for w in widths]))
    for row in rows:
        print(fmt.format(*row))
    print("\nLeakage scan: " + ("0 gene symbols in YAML, compiler, oracle, protocols, manifests, readouts"
                                 if not any(
                                     re.search(r"\b" + re.escape(g) + r"\b", p.read_text(), re.I)
                                     for g in gene_symbols()
                                     for p in [YAML_PATH, HERE / "dtw_to_flex.py", HERE / "plate_reader_oracle.py"]
                                     + [x for r in pipeline.values() for x in (r["protocol"], r["manifest"], r["readout"])])
                                 else "LEAK FOUND"))


def main() -> int:
    code = pytest.main([str(pathlib.Path(__file__)), "-q", "-p", "no:cacheprovider", "--no-header", "-rA",
                        "--tb=short"])
    if code == 0:
        res = {}
        for name in RUNS:
            res[name] = {"report": json.loads((OUT_DIR / f"{name}.readout.json").read_text()),
                         "protocol": PROTO_DIR / f"{name}.py", "manifest": PROTO_DIR / f"{name}.manifest.json",
                         "readout": OUT_DIR / f"{name}.readout.json"}
        print_summary(res)
    return int(code)


if __name__ == "__main__":
    sys.exit(main())
