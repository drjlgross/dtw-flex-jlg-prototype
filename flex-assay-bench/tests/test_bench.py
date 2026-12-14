"""Benchmark: the same seeds give the same cases, answers and scores; the oracle
is the ceiling (1.0) and the naive policy the floor.

Some held-out cases fit slowly (a flat compound drives the 4-parameter fit to
its bounds), so the default run uses one cheap held-out seed per assay; the
full held-out set runs under the slow marker.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import pytest

from flexbench import analyze, bench, cases, pharm
from flexbench.design import Config, build
from flexbench.sim import nominal_run

FAST = [("ip1", 102), ("camp_gs", 101), ("camp_gi", 101), ("barr", 101)]
HIDDEN_ONLY = ("kind", "is_fault", "faults", "affected", "truths", "camera_artifact")


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def _rows_wo_latency(rows):
    return [{k: v for k, v in r.items() if k != "latency_s"} for r in rows]


def _summary_wo_latency(s):
    s = json.loads(_dump(s))
    for p in s["policies"].values():
        p.pop("latency_median_s")
    return s


@pytest.fixture(scope="module")
def fast_cases():
    return {a: bench.make_cases([a], [seed]) for a, seed in FAST}


@pytest.fixture(scope="module")
def fast_rows(fast_cases):
    return {a: bench.run(cs) for a, cs in fast_cases.items()}


# ----------------------------------------------------------------------------- cases

def test_make_cases_is_deterministic(fast_cases):
    again = bench.make_cases(["camp_gs"], [101])
    first = fast_cases["camp_gs"]
    assert [_dump(c["packet"]) for c in again] == [_dump(c["packet"]) for c in first]
    assert [_dump(c["hidden"]) for c in again] == [_dump(c["hidden"]) for c in first]
    assert [_dump(c["resp"]) for c in again] == [_dump(c["resp"]) for c in first]


def test_every_kind_once_per_seed_with_its_cause(fast_cases):
    for (assay, seed), cs in zip(FAST, fast_cases.values()):
        assert [c["hidden"]["kind"] for c in cs] == cases.KINDS
        assert [c["packet"]["case_id"] for c in cs] == [f"{assay}-{seed:04d}-{i}" for i in range(len(cases.KINDS))]
        for c in cs:
            h = c["hidden"]
            assert h["is_fault"] == h["kind"].startswith("fault_")
            assert bool(h["affected"]) == h["is_fault"], (c["packet"]["case_id"], h["affected"])
            assert (h["camera_artifact"] is not None) == (h["kind"] == "genuine_glare")


def test_packets_do_not_leak_the_cause(fast_cases):
    for cs in fast_cases.values():
        for c in cs:
            p = c["packet"]
            assert not set(HIDDEN_ONLY) & set(p)
            text = _dump(p)
            assert c["hidden"]["kind"] not in text
            for f in c["hidden"]["faults"]:
                assert f["where"] not in text


# ----------------------------------------------------------------------------- run and summarize

def test_run_is_deterministic(fast_cases, fast_rows):
    again = bench.run(fast_cases["camp_gs"])
    assert _dump(_rows_wo_latency(again)) == _dump(_rows_wo_latency(fast_rows["camp_gs"]))


def test_summarize_is_deterministic(fast_cases, fast_rows):
    again = bench.summarize(bench.run(fast_cases["barr"]))
    assert _summary_wo_latency(again) == _summary_wo_latency(bench.summarize(fast_rows["barr"]))


@pytest.mark.parametrize("assay", [a for a, _ in FAST])
def test_oracle_scores_1(fast_rows, assay):
    s = bench.summarize(fast_rows[assay])
    o = s["policies"]["oracle"]
    assert {m: o[m] for m in bench.METRICS} == {m: 1.0 for m in bench.METRICS}
    assert o["invalid"] == 0 and o["n"] == len(cases.KINDS)
    assert all(r["overall"] == 1.0 for r in fast_rows[assay] if r["policy"] == "oracle")


@pytest.mark.parametrize("assay", [a for a, _ in FAST])
def test_naive_is_the_floor_and_the_baseline_beats_it(fast_rows, assay):
    s = bench.summarize(fast_rows[assay])["policies"]
    # every pair holds one fault and one genuine case, so "always genuine" is right half the time
    assert s["naive"]["fault_call"] == 0.5
    assert s["naive"]["next_choice"] == 0.5
    assert s["baseline"]["overall"] > s["naive"]["overall"]
    for pol in s.values():
        assert all(0.0 <= pol[m] <= 1.0 for m in bench.METRICS)
        assert pol["invalid"] == 0


def test_summary_shape(fast_rows):
    s = bench.summarize(fast_rows["camp_gi"])
    assert s["n_cases"] == len(cases.KINDS)
    assert list(s["policies"]) == list(bench.BUILTIN)
    assert set(s["by_kind"]) == set(cases.KINDS)
    assert set(s["by_assay"]) == {"camp_gi"}
    assert s["policies"]["oracle"]["cost_usd_total"] == 0.0


def test_rows_from_several_assays_summarize_together(fast_rows):
    rows = fast_rows["ip1"] + fast_rows["barr"]
    s = bench.summarize(rows)
    assert s["n_cases"] == 2 * len(cases.KINDS)
    assert set(s["by_assay"]) == {"ip1", "barr"}


# ----------------------------------------------------------------------------- readout math

@pytest.mark.parametrize("assay,fmt,pip", [("ip1", "96", "p1000"), ("camp_gs", "96", "p1000"),
                                           ("camp_gi", "96", "p1000"), ("barr", "96", "p1000"),
                                           ("camp_gi", "384", "p50")])
def test_noise_free_readout_recovers_the_simulated_truth(assay, fmt, pip):
    """Reader export -> standard curve -> response -> 4PL fit gives back the EC50 and Emax put in."""
    plan = build(Config(assay=assay, fmt=fmt, pipette=pip))
    ref = plan["rows"][0]["compound"]
    truths = {ref: {"ec50_uM": 0.1, "emax": 1.0, "hill": 1.0},
              "test-1": {"ec50_uM": 1.0, "emax": 0.5, "hill": 1.0}}
    resp, info = analyze.responses(plan, nominal_run(plan).reader(truths))
    if assay != "barr":
        assert info["standard_curve"]["ok"]
    fr = analyze.fit_compound(plan, resp, ref)
    ft = analyze.fit_compound(plan, resp, "test-1")
    assert fr["ok"] and ft["ok"]
    assert fr["ec50_uM"] == pytest.approx(0.1, rel=0.02)
    assert ft["ec50_uM"] == pytest.approx(1.0, rel=0.02)
    assert (ft["top"] - ft["bottom"]) / (fr["top"] - fr["bottom"]) == pytest.approx(0.5, abs=0.02)


def test_inverse_4pl_round_trip():
    bottom, top, ic50, h = 1000.0, 20000.0, 100.0, 1.2
    for x in (0.5, 10.0, 100.0, 2000.0):
        y = bottom + (top - bottom) / (1.0 + (x / ic50) ** h)
        assert pharm.inverse_4pl(y, bottom, top, ic50, h) == pytest.approx(x, rel=1e-9)
    assert pharm.inverse_4pl(top, bottom, top, ic50, h) == 0.0
    assert pharm.inverse_4pl(bottom, bottom, top, ic50, h) == float("inf")


# ----------------------------------------------------------------------------- external models

def _cmd(code: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def test_an_external_command_answers_the_same_packets_without_the_case_id(fast_cases):
    # the command echoes the packet keys it was sent
    code = ("import json, sys; p = json.load(sys.stdin); "
            "print(json.dumps({'call': 'genuine', 'suspect_wells': [], 'exclude_wells': [], "
            "'next': {'type': 'new_concentration', 'final_uM': 30.0}, 'rationale': ','.join(sorted(p)), "
            "'model': 'echo-1', 'cost_usd': 0.001}))")
    cs = fast_cases["barr"][:2]
    rows = bench.run(cs, models={"echo": _cmd(code)})
    mine = [r for r in rows if r["policy"] == "echo"]
    assert [r["case_id"] for r in mine] == [c["packet"]["case_id"] for c in cs]
    assert all(r["version"] == "echo-1" and r["cost_usd"] == 0.001 for r in mine)
    # every packet key but case_id, whose last digit is the index of the hidden kind
    want = ",".join(sorted(k for k in cs[0]["packet"] if k != "case_id"))
    assert all(r["decision"]["rationale"] == want for r in mine) and "case_id" not in want
    assert all(r["latency_s"] is not None for r in mine)
    s = bench.summarize(rows)["policies"]["echo"]
    assert s["invalid"] == 0 and s["cost_usd_total"] == 0.002


def test_an_unparseable_answer_counts_as_invalid_and_earns_no_call_credit(fast_cases):
    cs = fast_cases["barr"][:2]       # genuine_partial, then fault_prep
    assert [c["hidden"]["is_fault"] for c in cs] == [False, True]
    rows = bench.run(cs, models={"broken": _cmd("print('I think it is genuine')")})
    s = bench.summarize(rows)["policies"]["broken"]
    assert s["invalid"] == 2
    assert s["fault_call"] == 0.0 and s["localization"] == 0.0 and s["next_choice"] == 0.0


def _answers(cs, answer) -> dict:
    """Run one fixed answer on the cases; the external model's rows by case kind."""
    rows = bench.run(cs, models={"m": _cmd(f"print({json.dumps(json.dumps(answer))})")})
    bench.summarize(rows)      # must not raise either
    return {r["kind"]: r for r in rows if r["policy"] == "m"}


@pytest.mark.parametrize("answer", [1, ["genuine"], "genuine", None], ids=["number", "list", "string", "null"])
def test_json_that_is_not_a_decision_object_counts_as_invalid(fast_cases, answer):
    """Valid JSON on the last line that is not an object used to crash the whole run."""
    cs = fast_cases["barr"][:2]
    rows = bench.run(cs, models={"m": _cmd(f"print({json.dumps(json.dumps(answer))})")})
    s = bench.summarize(rows)["policies"]["m"]
    assert s["invalid"] == 2
    assert s["fault_call"] == s["localization"] == s["next_choice"] == 0.0


_MISSHAPEN = {
    "next is text": {"call": "genuine", "next": "repeat A1"},
    "next is a list": {"call": "handling_error", "suspect_wells": ["H1"], "next": ["repeat"]},
    "wells are a number": {"call": "handling_error", "suspect_wells": 3, "exclude_wells": 3, "next": {"type": "none"}},
    "wells are nested": {"call": "handling_error", "suspect_wells": [["H1"]], "exclude_wells": [{"w": "H1"}],
                         "next": {"type": "none"}},
    "wells are an object": {"call": "genuine", "suspect_wells": {"H1": True}, "next": {"type": "none"}},
    "repeat well is a list": {"call": "handling_error", "next": {"type": "repeat", "well": ["H1"]}},
    "concentration is null": {"call": "genuine", "next": {"type": "new_concentration", "final_uM": None}},
    "concentration is text": {"call": "genuine", "next": {"type": "new_concentration", "final_uM": "30"}},
}


@pytest.mark.parametrize("answer", list(_MISSHAPEN.values()), ids=list(_MISSHAPEN))
def test_a_misshapen_field_scores_as_wrong_and_the_run_goes_on(fast_cases, answer):
    """An answer field in the wrong shape used to crash the run (AttributeError or TypeError)."""
    cs = fast_cases["barr"][:2]       # genuine_partial, then fault_prep
    rows = _answers(cs, answer)
    assert len(rows) == 2
    for r in rows.values():
        assert all(0.0 <= r[m] <= 1.0 for m in bench.METRICS)
    if not isinstance(answer.get("next"), dict):
        assert all(r["next_choice"] == 0.0 for r in rows.values())
    sw = answer.get("suspect_wells")
    if sw and not (isinstance(sw, list) and all(isinstance(w, str) for w in sw)):
        assert all(r["localization"] == 0.0 for r in rows.values())
    if isinstance(answer.get("next"), dict) and answer["next"].get("type") == "repeat":
        assert rows["fault_prep"]["next_choice"] == 0.0


def test_a_misshapen_concentration_adds_no_extra_well(fast_cases):
    """The recovery refit runs as if the answer asked for nothing."""
    cs = fast_cases["barr"][:1]
    none = _answers(cs, {"call": "genuine", "next": {"type": "none"}})["genuine_partial"]
    for bad in (None, "30", True, [30]):
        r = _answers(cs, {"call": "genuine", "next": {"type": "new_concentration", "final_uM": bad}})
        assert r["genuine_partial"]["recovery"] == none["recovery"], bad
        assert r["genuine_partial"]["ec50_err_log"] == none["ec50_err_log"], bad


def test_latency_and_cost_that_are_not_numbers_stay_out_of_the_summary(fast_cases):
    answer = {"call": "genuine", "next": {"type": "none"}, "cost_usd": "free", "latency_s": "fast"}
    rows = bench.run(fast_cases["barr"][:2], models={"m": _cmd(f"print({json.dumps(json.dumps(answer))})")})
    s = bench.summarize(rows)["policies"]["m"]
    assert s["latency_median_s"] is None and s["cost_usd_total"] is None
    assert s["invalid"] == 0


def test_save_keeps_answers_apart_from_packets(tmp_path, fast_cases, fast_rows):
    cs, rows = fast_cases["camp_gs"], fast_rows["camp_gs"]
    bench.save(tmp_path, cs, rows)
    packets = sorted(p.name for p in (tmp_path / "packets").iterdir())
    answers = sorted(p.name for p in (tmp_path / "answers").iterdir())
    assert packets == answers == sorted(f"{c['packet']['case_id']}.json" for c in cs)
    for c in cs:
        p = json.loads((tmp_path / "packets" / f"{c['packet']['case_id']}.json").read_text())
        assert not set(HIDDEN_ONLY) & set(p)
    lines = (tmp_path / "scores.jsonl").read_text().splitlines()
    assert len(lines) == len(rows)
    assert json.loads(lines[0])["policy"] == "baseline"


# ----------------------------------------------------------------------------- across processes

_CROSS = r"""
import hashlib, json
from flexbench import bench, dyecheck
from flexbench.design import Config, build
cs = bench.make_cases(["camp_gs"], [101])
rows = bench.run(cs)
s = bench.summarize(rows)
for r in rows:
    r.pop("latency_s")
for p in s["policies"].values():
    p.pop("latency_median_s")
case = dyecheck.make_dye_case(build(Config(assay="dye")), 2026, step="serial_dilution")
blob = json.dumps({"packets": [c["packet"] for c in cs], "rows": rows, "summary": s,
                   "dye": [case["reads"], case["camera"], case["affected"]]}, sort_keys=True, default=str)
print(hashlib.sha256(blob.encode()).hexdigest())
"""


def test_same_answers_in_a_fresh_process_with_another_hash_seed(root):
    """String hashing changes between processes; nothing in a case may depend on set order."""
    out = []
    for hash_seed in ("0", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed,
                   PYTHONPATH=os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]))
        r = subprocess.run([sys.executable, "-c", _CROSS], capture_output=True, text=True, cwd=root,
                           env=env, timeout=300)
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(r.stdout.strip())
    assert out[0] == out[1] and len(out[0]) == 64


# ----------------------------------------------------------------------------- full held-out set

@pytest.mark.slow
def test_oracle_scores_1_on_every_held_out_case():
    rows = bench.run(bench.make_cases(bench.CASE_ASSAYS, bench.HELD_OUT_SEEDS))
    s = bench.summarize(rows)
    assert s["n_cases"] == len(bench.CASE_ASSAYS) * len(bench.HELD_OUT_SEEDS) * len(cases.KINDS)
    o = s["policies"]["oracle"]
    assert {m: o[m] for m in bench.METRICS} == {m: 1.0 for m in bench.METRICS}
    assert all(p["invalid"] == 0 for p in s["policies"].values())
    assert s["policies"]["naive"]["fault_call"] == 0.5
    assert s["policies"]["baseline"]["overall"] > s["policies"]["naive"]["overall"]
