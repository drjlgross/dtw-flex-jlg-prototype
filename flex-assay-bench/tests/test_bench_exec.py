"""Running the benchmark against paid models: parallel calls, repeats, a rows file that
survives an interrupted run, a cost cap, the new summary fields and the cost estimate;
one run per folder (run.lock), asking again the calls that got no answer (and the answers
to an older packet) without letting the cost cap change a score, the API key check before
a run, numbers a float cannot hold, and the milestone's own folder.

Every model here is a fake command (a small script in a temporary folder) that prints a
decision with a made-up latency, cost, token counts and model name. Nothing reaches the
network; tests that start the real adapters set or remove the key variables themselves."""
from __future__ import annotations

import collections
import contextlib
import errno
import hashlib
import importlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
import uuid

import pytest

from flexbench import bench, bench_report, pharm, policies
from flexbench import report as milestone_report
from flexbench import cases as cases_mod
from flexbench import score as score_mod
from flexbench.__main__ import main

FAKE_MODEL = r'''
"""Fake model command for the bench tests: one packet in, one decision out."""
import hashlib, json, os, sys, time
cfg = json.loads(sys.argv[1])
p = json.load(sys.stdin)
if "case_id" in p:   # models are never sent it: its last digit is the index of the hidden kind
    sys.exit("the packet carries case_id")
# from the packet itself; fake_hash() and fake_idx() in the tests compute the same
h = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
idx = int(h, 16) % 8
# sleep_desc: different cases take different times, so parallel calls finish out of order
time.sleep(cfg.get("sleep", 0.0) + cfg.get("sleep_desc", 0.0) * (4 - idx % 4))
if cfg.get("calls"):
    # one new file per call, so concurrent calls never write the same file
    name = "%d-%d-%d" % (idx, os.getpid(), time.time_ns())
    open(os.path.join(cfg["calls"], name), "w").close()
if cfg.get("wait_for"):   # the call goes on once the test makes this file
    end = time.time() + 60
    while not os.path.exists(cfg["wait_for"]) and time.time() < end:
        time.sleep(0.02)
if h in cfg.get("garbage", []):   # a wrapper that crashed: no decision on its last line
    print("Traceback (most recent call last): the wrapper crashed")
    sys.exit(1)
if "say" in cfg:   # a wrapper that prints this text as is (its model's reply, say), then exits with cfg["exit"]
    print(cfg["say"])
    sys.exit(cfg.get("exit", 0))
d = {"call": "handling_error" if idx % 2 else "genuine", "suspect_wells": [], "exclude_wells": [],
     "next": {"type": "new_concentration", "final_uM": 30.0}, "rationale": "fake %d" % idx,
     "model": cfg.get("model", "fake-1"), "latency_s": 1.0 + idx, "cost_usd": cfg.get("cost", 0.01),
     "input_tokens": 1000 + idx, "output_tokens": 200 + idx}
none = {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}}
if h in cfg.get("no_answer", []):   # as an adapter prints a call the model never answered
    d = dict(none, rationale="HTTP 529 overloaded_error: Overloaded (after 3 attempts)", no_answer=True,
             model=d["model"], latency_s=2.0, cost_usd=0.0, input_tokens=0, output_tokens=0)
elif h in cfg.get("own_invalid", []):   # the model answered, but not in the schema: it stands
    d = dict(none, rationale="the reply is not JSON: 'I think it is genuine'", model=d["model"],
             latency_s=3.0, cost_usd=d["cost_usd"], input_tokens=d["input_tokens"], output_tokens=d["output_tokens"])
print("thinking out loud first")
print(json.dumps(d))
'''

FAKE_ADAPTER = '''
"""Fake adapter module for estimate(): the names bench.estimate reads, and a record of sends."""
DEFAULT_MODEL = "fake-model-1"
PRICES_PER_MTOK = {"fake-model-1": {"input": 3.0, "output": 15.0, "cached_input": 0.3},
                   "fake-model-2": {"input": 1.0, "output": 2.0}}
SENT = []


def build_request(packet, model=DEFAULT_MODEL):
    assert "case_id" not in packet, "estimate must size what a model is sent"
    return {"model": model, "max_output_tokens": 8000, "input": "case " + packet["assay"] + " " + "x" * 3000}


def send(body):
    SENT.append(body)
'''

BUILTIN_KEYS = [(name, 0) for name in bench.BUILTIN]


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def _key(r) -> tuple:
    return (r["case_id"], r["policy"], r["repeat"])


def fake_hash(packet) -> str:
    """The hash the fake model computes from the packet it is sent (its no_answer, own_invalid and
    garbage settings list these)."""
    sent = json.loads(json.dumps(policies.model_packet(packet)))
    return hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()


def fake_idx(packet) -> int:
    """The number the fake model computes from the packet it is sent."""
    return int(fake_hash(packet), 16) % 8


def _no_builtin_latency(rows) -> list[dict]:
    """Built-in latencies are measured, so they change run to run; a model's comes from the fake."""
    return [{k: v for k, v in r.items() if not (k == "latency_s" and r["policy"] in bench.BUILTIN)}
            for r in rows]


def _files(folder) -> int:
    return len(list(folder.iterdir()))


@pytest.fixture(scope="module")
def cases8():
    return bench.make_cases(["barr"], [101])


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    """fake(**cfg) -> a model command running the fake script with that config."""
    script = tmp_path_factory.mktemp("fake_model") / "fake_model.py"
    script.write_text(FAKE_MODEL)

    def cmd(**cfg) -> str:
        return f"{shlex.quote(sys.executable)} -S {shlex.quote(str(script))} {shlex.quote(json.dumps(cfg))}"
    return cmd


@pytest.fixture
def calls(tmp_path):
    """A folder where the fake model drops one file per call."""
    d = tmp_path / "calls"
    d.mkdir()
    return d


# ----------------------------------------------------------------------------- parallel calls and repeats

def test_rows_are_the_same_and_in_order_for_jobs_1_and_4(cases8, fake):
    cs = cases8[:4]
    models = {"fake": fake(sleep_desc=0.02), "fake2": fake(model="fake-2")}
    one = bench.run(cs, models=models, jobs=1, repeats=2)
    four = bench.run(cs, models=models, jobs=4, repeats=2)
    assert _dump(_no_builtin_latency(one)) == _dump(_no_builtin_latency(four))
    # case order, then policy (built-ins first, then the models in the order given), then repeat
    want = [(c["packet"]["case_id"], pol, r) for c in cs
            for pol, r in BUILTIN_KEYS + [("fake", 0), ("fake", 1), ("fake2", 0), ("fake2", 1)]]
    assert [_key(r) for r in one] == [_key(r) for r in four] == want
    packets = {c["packet"]["case_id"]: c["packet"] for c in cs}
    for r in four:
        if r["policy"] in bench.BUILTIN:
            assert r["repeat"] == 0 and "model_served" not in r and "input_tokens" not in r
        else:
            idx = fake_idx(packets[r["case_id"]])
            served = "fake-1" if r["policy"] == "fake" else "fake-2"
            assert r["model_served"] == r["version"] == served
            assert (r["input_tokens"], r["output_tokens"]) == (1000 + idx, 200 + idx)
            assert r["latency_s"] == 1.0 + idx and r["cost_usd"] == 0.01
    assert four.skipped == [] and four.resumed == 0 and isinstance(four, list)


def test_jobs_4_is_faster_than_jobs_1(cases8, fake):
    cs, cmd = cases8[:2], fake(sleep=0.6)
    t = time.perf_counter()
    bench.run(cs, models={"slow": cmd}, jobs=1, repeats=2)
    t1 = time.perf_counter() - t
    t = time.perf_counter()
    rows = bench.run(cs, models={"slow": cmd}, jobs=4, repeats=2)
    t4 = time.perf_counter() - t
    assert t1 > 4 * 0.6                     # one call at a time: four waits
    assert t4 < t1 - 1.0, (t1, t4)          # four at once: about one wait
    assert sum(r["policy"] == "slow" for r in rows) == 4


def test_repeats_multiply_model_rows_only(cases8, fake):
    rows = bench.run(cases8[:2], models={"m": fake()}, repeats=3, jobs=3)
    assert collections.Counter(r["policy"] for r in rows) == {"baseline": 2, "naive": 2, "oracle": 2, "m": 6}
    assert sorted(r["repeat"] for r in rows if r["policy"] == "m") == [0, 0, 1, 1, 2, 2]
    s = bench.summarize(rows)["policies"]
    assert s["m"]["n"] == 6 and s["m"]["repeats"] == 3
    assert s["baseline"]["n"] == 2 and s["baseline"]["repeats"] == 1
    assert s["m"]["overall_sd_across_repeats"] == 0.0     # the fake answers the same each time
    assert "overall_sd_across_repeats" not in s["baseline"]


# ----------------------------------------------------------------------------- rows file and resume

def test_every_finished_row_is_in_the_rows_file(tmp_path, cases8, fake):
    path = tmp_path / "bench" / "rows.jsonl"
    rows = bench.run(cases8[:2], models={"m": fake()}, repeats=2, jobs=2, rows_path=path)
    lines = path.read_text().splitlines()
    assert len(lines) == len(rows) == 2 * 3 + 2 * 2
    in_file = {_key(json.loads(line)): json.loads(line) for line in lines}
    assert in_file == {_key(r): json.loads(json.dumps(r, default=str)) for r in rows}


def test_resume_finishes_a_partial_run_with_no_duplicates(tmp_path, cases8, fake, calls):
    cs = cases8[:3]
    full_path = tmp_path / "full.jsonl"
    full = bench.run(cs, models={"m": fake()}, repeats=2, rows_path=full_path)
    lines = full_path.read_text().splitlines()
    assert len(lines) == 3 * 3 + 3 * 2
    builtin = [x for x in lines if json.loads(x)["policy"] in bench.BUILTIN]
    model = [x for x in lines if json.loads(x)["policy"] == "m"]
    # a run killed part way: 4 built-in rows and 3 model rows whole, then half of a 4th model row
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(builtin[:4] + model[:3]) + "\n" + model[3][: len(model[3]) // 2])
    notes = []
    again = bench.run(cs, models={"m": fake(calls=str(calls))}, repeats=2, rows_path=path, resume=True,
                      log=notes.append)
    assert _files(calls) == 6 - 3                          # only the missing calls were made
    assert again.resumed == 3 and again.skipped == []
    assert _dump(_no_builtin_latency(again)) == _dump(_no_builtin_latency(full))
    good, bad = bench.load_rows(path)
    assert bad == 1                                        # the half line stays apart, unread
    assert sorted(_key(r) for r in good) == sorted(_key(r) for r in full)    # each row once
    assert len(path.read_text().splitlines()) == 7 + 1 + (9 - 4) + 3
    assert any(n.startswith("resume: read back 7 rows from rows.jsonl (3 model rows)") for n in notes)


def test_an_interrupted_run_loses_no_finished_row(tmp_path, cases8, fake, calls):
    class Stop(Exception):
        """Stands in for Ctrl-C right after the second answer is written."""

    def log(line):
        if line.startswith("  [2/"):
            raise Stop

    cs, path = cases8[:3], tmp_path / "rows.jsonl"
    with pytest.raises(Stop):
        bench.run(cs, models={"m": fake()}, repeats=2, jobs=2, rows_path=path, log=log)
    good, bad = bench.load_rows(path)
    assert bad == 0 and sum(r["policy"] == "m" for r in good) == 2
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, repeats=2, jobs=2, rows_path=path,
                     resume=True, log=[].append)
    assert _files(calls) == 6 - 2 and rows.resumed == 2
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 3 * 3 + 6
    assert [_key(r) for r in rows] == [(c["packet"]["case_id"], pol, r) for c in cs
                                       for pol, r in BUILTIN_KEYS + [("m", 0), ("m", 1)]]


def test_a_new_run_keeps_an_older_rows_file_that_holds_model_rows(tmp_path, cases8, fake):
    path, notes = tmp_path / "rows.jsonl", []
    bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    first = path.read_text()
    bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    kept = [p for p in tmp_path.iterdir() if p.name != "rows.jsonl"]
    assert len(kept) == 1 and kept[0].name.startswith("rows.") and kept[0].read_text() == first
    assert len(path.read_text().splitlines()) == 3 + 1
    assert any("kept it as " + kept[0].name in n for n in notes)
    # built-in rows only: cheap to make again, so the file just starts over
    only = tmp_path / "builtin" / "rows.jsonl"
    bench.run(cases8[:1], rows_path=only)
    bench.run(cases8[:1], rows_path=only)
    assert [p.name for p in only.parent.iterdir()] == ["rows.jsonl"]
    assert len(only.read_text().splitlines()) == 3


def test_load_rows_reads_old_rows_and_counts_broken_lines(tmp_path, cases8):
    path = tmp_path / "rows.jsonl"
    old = {k: v for k, v in bench.run(cases8[:1])[0].items() if k != "repeat"}   # written before repeats
    path.write_text("\n".join([json.dumps(old), "[1, 2]", "{\"case_id\": \"x\"}", "{not json", ""]) + "\n")
    good, bad = bench.load_rows(path)
    assert bad == 3 and len(good) == 1 and good[0]["repeat"] == 0


def test_a_lone_cr_ends_no_row_for_any_reader(tmp_path, cases8, fake):
    """load_rows also split lines at a lone CR, while the move aside splits at LF only: the readers and
    the move saw different lines. CRLF line ends still read."""
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake()}, rows_path=path, log=[].append)
    lines = path.read_text().splitlines()
    path.write_bytes((lines[0] + "\r" + lines[1] + "\n" + "".join(x + "\r\n" for x in lines[2:])).encode())
    good, bad = bench.load_rows(path)
    assert bad == 1 and len(good) == len(lines) - 2
    shown, bad_lines = bench_report.load_rows(path)
    assert bad_lines == [1] and len(shown) == len(lines) - 2


# ----------------------------------------------------------------------------- cost cap

def test_the_cost_cap_stops_new_calls_and_lists_the_skipped_ones(cases8, fake, calls):
    cs, notes = cases8[:3], []
    rows = bench.run(cs, models={"m": fake(cost=0.01, calls=str(calls))}, repeats=2, max_cost_usd=0.025,
                     log=notes.append)
    # spent before each start: 0.00, 0.01, 0.02 (under 0.025), then 0.03: three calls start
    assert _files(calls) == 3 and sum(r["policy"] == "m" for r in rows) == 3
    ids = [c["packet"]["case_id"] for c in cs]
    assert rows.skipped == [{"case_id": ids[1], "policy": "m", "repeat": 1},
                            {"case_id": ids[2], "policy": "m", "repeat": 0},
                            {"case_id": ids[2], "policy": "m", "repeat": 1}]
    assert any(n.startswith("skipped 3 model calls: cost cap $0.025 reached") for n in notes)
    assert sum(r["policy"] in bench.BUILTIN for r in rows) == 3 * 3      # built-in policies cost nothing


def test_the_cap_is_never_silent(cases8, fake, capsys):
    rows = bench.run(cases8[:1], models={"m": fake()}, repeats=2, max_cost_usd=0)
    assert len(rows.skipped) == 2 and not any(r["policy"] == "m" for r in rows)
    assert "skipped 2 model calls: cost cap $0 reached" in capsys.readouterr().err


def test_a_model_without_costs_is_named_when_a_cap_is_set(cases8, fake):
    notes = []
    rows = bench.run(cases8[:2], models={"m": fake(cost=None)}, max_cost_usd=1.0, log=notes.append)
    assert sum(r["policy"] == "m" for r in rows) == 2        # nothing to count, so nothing stops
    assert any("m reported no cost_usd" in n for n in notes)


def test_resumed_rows_count_toward_the_cap(tmp_path, cases8, fake, calls):
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    cmd = fake(cost=0.01, calls=str(calls))
    first = bench.run(cs, models={"m": cmd}, repeats=2, rows_path=path, max_cost_usd=0.015, log=[].append)
    assert _files(calls) == 2 and len(first.skipped) == 2
    again = bench.run(cs, models={"m": cmd}, repeats=2, rows_path=path, resume=True, max_cost_usd=0.02,
                      log=[].append)
    assert _files(calls) == 2 and again.resumed == 2 and len(again.skipped) == 2
    last = bench.run(cs, models={"m": cmd}, repeats=2, rows_path=path, resume=True, log=[].append)
    assert _files(calls) == 4 and last.skipped == [] and sum(r["policy"] == "m" for r in last) == 4
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 2 * 3 + 4


def test_bad_settings_fail_before_any_call(tmp_path, cases8, fake):
    cs, path = cases8[:1], tmp_path / "rows.jsonl"
    for kw in ({"jobs": 0}, {"repeats": 0}, {"max_cost_usd": -1}, {"max_cost_usd": float("nan")},
               {"resume": True}):
        with pytest.raises(ValueError):
            bench.run(cs, models={"m": fake()}, **kw)
    with pytest.raises(ValueError, match="built-in"):
        bench.run(cs, models={"baseline": fake()}, rows_path=path)
    with pytest.raises(ValueError, match="no program"):
        bench.run(cs, models={"m": "/nonexistent/flexbench-model --x"}, rows_path=path)
    with pytest.raises(ValueError, match="split"):
        bench.run(cs, models={"m": "python -c 'unclosed"}, rows_path=path)
    with pytest.raises(ValueError) as e:     # with or without a rows file: the value never shows
        bench.run(cs, models={"m": "ANTHROPIC_API_KEY=sk-ant-test-0000 python -m flexbench.claude_policy"})
    assert "sk-ant" not in str(e.value)
    assert not path.exists()


def test_without_a_rows_file_a_missing_program_scores_invalid_as_before(cases8):
    rows = bench.run(cases8[:1], models={"m": "/nonexistent/flexbench-model"})
    m = [r for r in rows if r["policy"] == "m"]
    assert len(m) == 1 and m[0]["decision"]["call"] == "invalid"
    assert "could not start" in m[0]["decision"]["rationale"]


# ----------------------------------------------------------------------------- summary fields

def _srow(pol, case, rep, overall, latency, cost=None, tin=None, tout=None, served=None, version="v1"):
    r = {"case_id": f"ip1-0101-{case}", "assay": "ip1", "kind": "clean", "is_fault": False, "policy": pol,
         "repeat": rep, "version": version, "latency_s": latency, "cost_usd": cost,
         "decision": {"call": "genuine"}, **{m: overall for m in bench.METRICS}}
    for k, v in (("model_served", served), ("input_tokens", tin), ("output_tokens", tout)):
        if v is not None:
            r[k] = v
    return r


def test_summarize_adds_repeats_p90_cost_tokens_versions_and_sd():
    rows = [_srow("m", i, rep, 0.5 if rep == 0 else 0.7, latency=1.0 + i + 10 * rep, cost=0.01, tin=100,
                  tout=50, served=f"m-2026-0{rep + 1}") for rep in (0, 1) for i in range(10)]
    rows[3]["cost_usd"] = "free"                       # not a number: left out of the cost fields
    rows += [_srow("b", i, 0, 1.0, latency=0.001, cost=0.0) for i in range(8)]
    s = bench.summarize(rows)["policies"]
    m, b = s["m"], s["b"]
    # the existing fields keep their meaning
    assert m["n"] == 20 and m["overall"] == 0.6 and m["latency_median_s"] == 10.5
    assert m["cost_usd_total"] == 0.19 and m["invalid"] == 0
    assert m["repeats"] == 2
    assert m["latency_p90_s"] == 18.0                  # nearest rank: the 18th of 20 latencies, 1 to 20
    assert m["cost_usd_per_case"] == 0.01
    assert m["input_tokens_total"] == 2000 and m["output_tokens_total"] == 1000
    assert m["versions_served"] == ["m-2026-01", "m-2026-02"]
    assert m["overall_sd_across_repeats"] == pytest.approx(0.1414, abs=1e-4)   # sd of 0.5 and 0.7
    assert b["repeats"] == 1 and "overall_sd_across_repeats" not in b
    assert b["latency_p90_s"] is None                  # 8 latencies: too few for a 90th percentile
    assert b["input_tokens_total"] is None and b["output_tokens_total"] is None
    assert b["versions_served"] == ["v1"] and b["cost_usd_per_case"] == 0.0


def test_sd_across_repeats_compares_the_same_cases():
    """A repeat cut short (cost cap) is compared on the cases both repeats answered."""
    rows = [_srow("k", i, 0, 1.0 if i < 5 else 0.0, latency=1.0) for i in range(10)]
    rows += [_srow("k", i, 1, 1.0, latency=1.0) for i in range(5)]
    assert bench.summarize(rows)["policies"]["k"]["overall_sd_across_repeats"] == 0.0


# ----------------------------------------------------------------------------- estimate

def test_estimate_math_on_a_fake_adapter(tmp_path, monkeypatch, request, cases8):
    name = "fake_adapter_" + uuid.uuid4().hex[:8]
    (tmp_path / f"{name}.py").write_text(FAKE_ADAPTER)
    monkeypatch.syspath_prepend(str(tmp_path))
    request.addfinalizer(lambda: sys.modules.pop(name, None))
    cs, py = cases8[:2], shlex.quote(sys.executable)
    est = bench.estimate(cs, {"a": f"{py} -m {name}",
                              "b": f"{py} -m {name} --model fake-model-2",
                              "c": f"{py} -m{name} --model=nope-9",
                              "d": f"{py} -c 'print(1)'",
                              "e": f"{py} -m no_such_module_{uuid.uuid4().hex[:8]}"}, repeats=3)
    mod = importlib.import_module(name)
    tok = 3 * sum(len(json.dumps(mod.build_request(policies.model_packet(c["packet"])))) / 3.0 for c in cs)
    a = est["a"]
    assert (a["module"], a["model"], a["requests"]) == (name, "fake-model-1", 6)
    assert a["input_tokens"] == round(tok)
    assert a["price_per_mtok"] == {"input": 3.0, "output": 15.0, "cached_input": 0.3}
    assert a["usd_input"] == pytest.approx(tok * 3.0 / 1e6, abs=1e-4)
    for k in bench.OUTPUT_TOKEN_SCENARIOS:
        assert a["usd"][k] == pytest.approx((tok * 3.0 + 6 * k * 15.0) / 1e6, abs=1e-4)
    assert sorted(a["usd"]) == [2000, 5000, 10000]
    assert a["max_output_tokens"] == 8000
    assert a["usd_at_max_output"] == pytest.approx((tok * 3.0 + 6 * 8000 * 15.0) / 1e6, abs=1e-4)
    assert "/ 3.0" in a["assumption"]
    b = est["b"]                                   # the command's --model picks the price
    assert b["model"] == "fake-model-2"
    assert b["usd"][2000] == pytest.approx((tok * 1.0 + 6 * 2000 * 2.0) / 1e6, abs=1e-4)
    for k in "cde":
        assert est[k]["usd"] == bench.NO_PRICE and est[k]["why"], k
    assert est["c"]["model"] == "nope-9" and est["c"]["input_tokens"] == round(tok)
    assert est["d"]["module"] is None and est["e"]["input_tokens"] is None
    assert mod.SENT == []
    table = bench.format_estimate(est)
    assert "/ 3.0" in table and "no price" in table and "fake-model-2" in table and table.isascii()


def test_estimate_with_the_claude_adapter_sends_nothing(cases8, monkeypatch):
    from flexbench import claude_policy as cp
    sent = []

    def no_network(*args, **kwargs):
        sent.append(args)
        raise AssertionError("estimate opened a connection")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    cs = cases8[:2]
    e = bench.estimate(cs, {"opus": f"{shlex.quote(sys.executable)} -m flexbench.claude_policy"})["opus"]
    tok = sum(len(json.dumps(cp.build_request(policies.model_packet(c["packet"])))) / 3.0 for c in cs)
    price = cp.PRICES_PER_MTOK[cp.DEFAULT_MODEL]
    assert e["model"] == cp.DEFAULT_MODEL and e["requests"] == 2 and e["input_tokens"] == round(tok)
    assert e["usd"][5000] == pytest.approx((tok * price["input"] + 2 * 5000 * price["output"]) / 1e6, abs=1e-4)
    assert e["max_output_tokens"] == cp.build_request(cs[0]["packet"])["max_tokens"]
    assert sent == []


def test_the_estimate_ceiling_uses_the_output_cap_the_command_sets(cases8):
    """estimate() builds each request with the adapter's defaults; a cap set on the command itself
    (claude_policy --max-tokens, openai_policy --max-output-tokens) must still set the ceiling."""
    from flexbench import claude_policy as cp
    py, cs = shlex.quote(sys.executable), cases8[:2]
    est = bench.estimate(cs, {"default": f"{py} -m flexbench.claude_policy",
                              "big": f"{py} -m flexbench.claude_policy --max-tokens 32000",
                              "small": f"{py} -m flexbench.claude_policy --effort low --max-tokens=4000",
                              "out": f"{py} -m flexbench.claude_policy --max-output-tokens 20000",
                              "junk": f"{py} -m flexbench.claude_policy --max-tokens lots"})
    out_price = cp.PRICES_PER_MTOK[cp.DEFAULT_MODEL]["output"]
    assert est["default"]["max_output_tokens"] == est["junk"]["max_output_tokens"] == cp.DEFAULT_MAX_TOKENS
    for name, cap in (("big", 32000), ("small", 4000), ("out", 20000)):
        e = est[name]
        assert e["max_output_tokens"] == cap, name
        assert e["usd_at_max_output"] == pytest.approx(e["usd_input"] + 2 * cap * out_price / 1e6, abs=1e-4)
        assert e["usd"] == est["default"]["usd"]          # the output scenarios do not depend on the cap


# ----------------------------------------------------------------------------- command line

def test_cli_estimate_sends_nothing_and_starts_nothing(tmp_path, monkeypatch, capsys, fake, calls):
    started, sent = [], []

    def no_process(*args, **kwargs):
        started.append(args)
        raise AssertionError("--estimate started a process")

    def no_network(*args, **kwargs):
        sent.append(args)
        raise AssertionError("--estimate opened a connection")

    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    out = tmp_path / "out"
    rc = main(["bench", "--assays", "barr", "--seeds", "101", "--estimate", "--repeats", "2",
               "--model", f"opus={shlex.quote(sys.executable)} -m flexbench.claude_policy",
               "--model", f"fake={fake(calls=str(calls))}", "--out", str(out)])
    text = capsys.readouterr().out
    assert rc == 0
    assert "claude-opus-5-5" in text and "no price" in text and "/ 3.0" in text and " 16 " in text
    assert started == [] and sent == [] and _files(calls) == 0 and not out.exists()


def test_cli_run_with_a_cost_cap_then_resume(tmp_path, capsys, fake, calls):
    out = tmp_path / "out"
    base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out),
            "--model", f"fake={fake(cost=0.01, calls=str(calls))}"]
    assert main(base + ["--max-cost", "0.025"]) == 0
    text = capsys.readouterr().out
    assert "skipped 5 model calls: cost cap $0.025 reached" in text
    assert '"fake"' in text and '"overall"' in text            # the per-policy summary, as before
    summary = json.loads((out / "bench" / "summary.json").read_text())
    assert len(summary["run"]["skipped"]) == 5 and summary["policies"]["fake"]["n"] == 3
    assert _files(calls) == 3
    assert main(base + ["--resume", "--jobs", "4"]) == 0
    assert _files(calls) == 8                                   # only the 5 skipped calls were made
    good, bad = bench.load_rows(out / "bench" / "rows.jsonl")
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 8 * 3 + 8
    scores = [json.loads(line) for line in (out / "bench" / "scores.jsonl").read_text().splitlines()]
    assert [_key(r) for r in scores] == [(f"barr-0101-{i}", pol, r) for i in range(8)
                                         for pol, r in BUILTIN_KEYS + [("fake", 0)]]
    summary = json.loads((out / "bench" / "summary.json").read_text())
    assert summary["run"]["skipped"] == [] and summary["run"]["resumed_model_rows"] == 3
    assert summary["policies"]["fake"]["n"] == 8 and summary["policies"]["fake"]["cost_usd_total"] == 0.08
    assert summary["policies"]["baseline"]["n"] == 8
    assert _files(out / "bench" / "packets") == _files(out / "bench" / "answers") == 8


# ----------------------------------------------------------------------------- what a model is sent

def test_no_model_packet_names_its_hidden_kind():
    # case_id ends in the index of the hidden kind, so models are never sent it; no other
    # value may carry a kind's name either (all 128 held-out cases)
    cs = bench.make_cases(bench.CASE_ASSAYS, bench.HELD_OUT_SEEDS)
    for c in cs:
        sent = policies.model_packet(c["packet"])
        assert "case_id" not in sent and set(sent) == set(c["packet"]) - {"case_id"}
        text = json.dumps(sent)
        assert not [k for k in cases_mod.KINDS if k in text], c["packet"]["case_id"]


def test_output_that_is_not_utf8_is_an_unparseable_answer_not_a_crash(cases8):
    code = ("import sys; sys.stdout.buffer.write(b'\\xff\\xfe not utf-8\\n'); "
            "sys.stderr.buffer.write(b'\\xc3\\x28\\n')")
    d = policies.external(f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}", cases8[0]["packet"], timeout=30)
    assert d["call"] == "invalid" and "unparseable output" in d["rationale"]
    ok = ("import sys; sys.stdout.buffer.write(b'\\xff\\n'); "
          "print('{\"call\": \"genuine\", \"suspect_wells\": [], \"exclude_wells\": [], \"next\": {\"type\": \"none\"}}')")
    d = policies.external(f"{shlex.quote(sys.executable)} -c {shlex.quote(ok)}", cases8[0]["packet"], timeout=30)
    assert d["call"] == "genuine"      # the last line still decides


# ----------------------------------------------------------------------------- one run per folder

def _wait_for_lock(lock, seconds: float = 60.0) -> None:
    end = time.time() + seconds
    while time.time() < end:
        if lock.exists() and lock.read_text().strip():
            return
        time.sleep(0.01)
    raise AssertionError(f"{lock} never appeared")


def _dead_pid() -> int:
    """The pid of a process that has ended (as a killed run's has)."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


LOCK_HOLDER = r'''
"""Another bench run, as far as the lock goes: it holds an flock on run.lock until a file appears."""
import fcntl, os, sys, time
path, text, go = sys.argv[1], sys.argv[2], sys.argv[3]
fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.write(fd, text.replace("PID", str(os.getpid())).encode())
print("ready", flush=True)
end = time.time() + 60
while not os.path.exists(go) and time.time() < end:
    time.sleep(0.02)
'''
needs_flock = pytest.mark.skipif(os.name == "nt", reason="flock: without fcntl the pid in run.lock decides")


@pytest.fixture(params=["flock", "pid file"])
def lock_kind(request, monkeypatch):
    """Both ways a run holds run.lock: an flock, and (as on Windows, without fcntl) the pid in the file."""
    if os.name == "nt":
        pytest.skip("on Windows a killed run's run.lock is deleted by hand")
    if request.param == "pid file":
        monkeypatch.setattr(bench, "fcntl", None, raising=False)
    return request.param


@contextlib.contextmanager
def _lock_held(lock, go, text: str = "PID\n"):
    """Another process holds an flock on lock, having written text into it (PID: its own pid), until
    the block ends (it makes the file go)."""
    p = subprocess.Popen([sys.executable, "-c", LOCK_HOLDER, str(lock), text, str(go)], stdout=subprocess.PIPE,
                         text=True)
    try:
        assert p.stdout.readline() == "ready\n"
        yield p
    finally:
        go.touch()
        p.wait(60)
        p.stdout.close()


def test_a_second_run_on_the_same_folder_stops_before_any_call(tmp_path, cases8, fake, calls, lock_kind):
    """Before the lock, a second run renamed the first run's live rows.jsonl and wrote over its scores."""
    path, go = tmp_path / "bench" / "rows.jsonl", tmp_path / "go"
    lock = path.with_name(bench.LOCK_NAME)
    first: dict = {}

    def run_first():
        try:
            first["rows"] = bench.run(cases8[:1], models={"m": fake(wait_for=str(go))}, rows_path=path,
                                      log=[].append)
        except BaseException as e:  # noqa: BLE001  shown by the asserts below
            first["error"] = e

    t = threading.Thread(target=run_first)
    t.start()
    try:
        _wait_for_lock(lock)            # the first run holds the lock while its model call waits
        assert lock.read_text().split() == [str(os.getpid())]
        for resume in (False, True):
            with pytest.raises(bench.RunLocked, match="own --out"):
                bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path, resume=resume,
                          log=[].append)
        assert _files(calls) == 0
        assert [p.name for p in path.parent.iterdir() if p.name not in ("rows.jsonl", bench.LOCK_NAME)] == []
    finally:
        go.touch()
        t.join(120)
    assert not t.is_alive() and "error" not in first and len(first["rows"]) == 3 + 1
    assert [p.name for p in path.parent.iterdir()] == ["rows.jsonl"]     # released when the run ended
    assert len(path.read_text().splitlines()) == 3 + 1
    rows = bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=[].append)
    assert rows.resumed == 1 and _files(calls) == 0


def test_a_lock_left_by_a_killed_run_is_taken_over_in_one_line(tmp_path, cases8, fake, lock_kind):
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    pid = _dead_pid()
    for left, said in ((f"{pid}\n", f"pid {pid}"), ("", "no pid"), ("not a pid\n", "no pid")):
        lock.write_text(left)
        notes = []
        rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
        assert len(rows) == 3 + 1 and not lock.exists()
        over = [n for n in notes if bench.LOCK_NAME in n]
        assert len(over) == 1 and "took over" in over[0] and said in over[0] and "\n" not in over[0], over


def test_ctrl_c_releases_the_lock(tmp_path, cases8, fake):
    path = tmp_path / "rows.jsonl"

    def log(line):
        if line.startswith("  [1/"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        bench.run(cases8[:2], models={"m": fake()}, rows_path=path, log=log)
    assert not path.with_name(bench.LOCK_NAME).exists() and not bench._held()
    rows = bench.run(cases8[:2], models={"m": fake()}, rows_path=path, resume=True, log=[].append)
    assert rows.resumed == 1 and sum(r["policy"] == "m" for r in rows) == 2


@needs_flock
def test_cli_stops_on_a_folder_with_a_run_going_and_estimate_ignores_the_lock(tmp_path, cases8, fake, calls):
    out = tmp_path / "out"
    folder = out / "bench"
    folder.mkdir(parents=True)
    live = bench.run(cases8[:1], models={"fake": fake()})
    (folder / "rows.jsonl").write_text("".join(json.dumps(r, default=str) + "\n" for r in live))   # its rows
    with _lock_held(folder / bench.LOCK_NAME, tmp_path / "go") as other:     # a run that is going
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out),
                "--model", f"fake={fake(calls=str(calls))}"]
        for extra in ([], ["--resume"], ["--resume", "--retry-invalid"]):
            with pytest.raises(SystemExit) as e:
                main(base + extra)
            assert "own --out" in str(e.value) and f"pid {other.pid}" in str(e.value)
            assert _files(calls) == 0 and {p.name: p.read_bytes() for p in folder.iterdir()} == before
        assert main(base + ["--estimate"]) == 0          # sends nothing, so it never takes the lock
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_cli_holds_the_lock_through_save_and_releases_it(tmp_path, monkeypatch, fake):
    out = tmp_path / "out"
    lock = out / "bench" / bench.LOCK_NAME
    real_save, seen = bench.save, []

    def save(*args, **kwargs):
        seen.append(lock.read_text().split())
        return real_save(*args, **kwargs)

    monkeypatch.setattr(bench, "save", save)
    base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out), "--model", f"fake={fake()}"]
    assert main(base) == 0
    assert seen == [[str(os.getpid())]] and not lock.exists()

    def stopped(*args, **kwargs):
        assert lock.read_text().split() == [str(os.getpid())]
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "run", stopped)
    assert main(base + ["--resume"]) == 130          # Ctrl-C: the rows so far stay, the lock goes
    assert not lock.exists() and not bench._held()


@needs_flock
@pytest.mark.parametrize("left", ["", "DEAD\n"], ids=["its pid not written yet", "a pid that has ended"])
def test_a_lock_another_process_holds_stops_the_run_whatever_the_file_says(tmp_path, cases8, fake, calls, left):
    """The lock itself decides, not the text in the file. Before, a run that had not written its pid within
    1 s, or a file naming an ended pid, was taken over while its run went on: 2 runs in one folder."""
    path = tmp_path / "bench" / "rows.jsonl"
    path.parent.mkdir()
    lock = path.with_name(bench.LOCK_NAME)
    with _lock_held(lock, tmp_path / "go", left.replace("DEAD", str(_dead_pid()))):
        inode = os.stat(lock).st_ino
        with pytest.raises(bench.RunLocked, match="own --out"):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path, log=[].append)
        assert _files(calls) == 0 and not path.exists() and os.stat(lock).st_ino == inode


@needs_flock
def test_a_lock_file_no_process_holds_is_taken_over_whatever_pid_it_names(tmp_path, cases8, fake):
    """A pid left in run.lock can belong to another process by now (pids are reused, as after a reboot);
    before, that stopped every run until the file was deleted by hand."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    lock.write_text(f"{os.getppid()}\n")         # a process that is running, but holds no lock
    notes = []
    rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    assert len(rows) == 3 + 1 and not lock.exists()
    assert [n for n in notes if bench.LOCK_NAME in n] == [
        f"{bench.LOCK_NAME}: took over the lock of a run that is not running (pid {os.getppid()}; killed?)"]


@pytest.mark.skipif(os.name == "nt", reason="kill -9")
def test_kill_9_lets_go_of_the_lock(tmp_path, cases8, fake, root):
    path = tmp_path / "rows.jsonl"
    code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from flexbench import bench; "
            "bench.RunLock(sys.argv[2]).acquire(); print('ready', flush=True); time.sleep(60)")
    p = subprocess.Popen([sys.executable, "-c", code, str(root), str(path)], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "ready\n"
    p.kill()                                     # SIGKILL: no finally, no release
    p.wait(30)
    p.stdout.close()
    notes = []
    rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    assert len(rows) == 3 + 1 and not path.with_name(bench.LOCK_NAME).exists()
    assert [n for n in notes if "took over" in n] == [
        f"{bench.LOCK_NAME}: took over the lock of a run that is not running (pid {p.pid}; killed?)"]


@pytest.mark.skipif(os.name == "nt", reason="os.kill stops a process there")
def test_pid_alive_is_false_for_a_pid_no_process_can_have():
    assert bench._pid_alive(2 ** 31) is False and bench._pid_alive(10 ** 30) is False


def test_a_lock_naming_a_pid_too_big_for_the_system_is_taken_over(tmp_path, cases8, fake, lock_kind):
    """os.kill raised OverflowError on such a pid, and the run stopped with a traceback."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    lock.write_text("99999999999\n")
    notes = []
    rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    assert len(rows) == 3 + 1 and not lock.exists()
    assert [n for n in notes if "took over" in n] == [
        f"{bench.LOCK_NAME}: took over the lock of a run that is not running (pid 99999999999; killed?)"]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="root writes a 0444 file; Windows: no 0444 lock")
def test_a_lock_file_this_user_may_not_write_is_taken_over(tmp_path, cases8, fake, lock_kind):
    """cp -p or an archive can leave a killed run's run.lock read-only (0444): the run stopped with a
    PermissionError before any call."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    pid = _dead_pid()
    lock.write_text(f"{pid}\n")
    lock.chmod(0o444)
    notes = []
    rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    assert len(rows) == 3 + 1 and not lock.exists()
    assert [n for n in notes if "took over" in n] == [
        f"{bench.LOCK_NAME}: took over the lock of a run that is not running (pid {pid}; killed?)"]


@needs_flock
@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="root writes a 0444 file")
def test_a_read_only_lock_a_run_still_holds_stops_the_run(tmp_path, cases8, fake, calls):
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    with _lock_held(lock, tmp_path / "go"):
        lock.chmod(0o444)
        with pytest.raises(bench.RunLocked, match="own --out"):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path, log=[].append)
        assert _files(calls) == 0 and not path.exists() and lock.exists()


def test_a_lock_naming_a_pid_of_thousands_of_digits_is_taken_over(tmp_path, cases8, fake, lock_kind):
    """int() refuses a string of over 4300 digits: without fcntl the run stopped with ValueError."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    lock.write_text("1" * 4400 + "\n")
    notes = []
    rows = bench.run(cases8[:1], models={"m": fake()}, rows_path=path, log=notes.append)
    assert len(rows) == 3 + 1 and not lock.exists()
    assert [n for n in notes if "took over" in n] == [
        f"{bench.LOCK_NAME}: took over the lock of a run that is not running (no pid; killed?)"]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="root writes anywhere; Windows: no 0555 folder")
def test_a_folder_this_user_may_not_write_stops_the_run_in_one_line(tmp_path, cases8, fake, calls):
    """A folder this user may not write ended the run with a PermissionError traceback."""
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o555)
    try:
        for path in (ro / "rows.jsonl", ro / "bench" / "rows.jsonl"):
            with pytest.raises(bench.RunLocked, match="this user may not write"):
                bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path)
        with pytest.raises(SystemExit, match="bench: cannot take .* is a folder this user may not write"):
            main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(ro / "out"), "--model", f"m={fake()}"])
    finally:
        ro.chmod(0o755)
    assert _files(calls) == 0 and _files(ro) == 0


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root writes anywhere")
def test_a_read_only_folder_with_a_killed_runs_lock_stops_in_one_line(tmp_path, cases8, fake, calls, lock_kind):
    """A run.lock a killed run left in a folder this user may not write was taken over, and the run then
    stopped with a traceback as it made rows.jsonl; without fcntl the empty folder gave one too."""
    ro = tmp_path / "ro"
    ro.mkdir()
    (ro / "run.lock").write_text(f"{_dead_pid()}\n")
    ro.chmod(0o555)
    try:
        for path in (ro / "rows.jsonl", ro / "bench" / "rows.jsonl"):
            with pytest.raises(bench.RunLocked, match=f"{ro.name} is a folder this user may not write"):
                bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path)
    finally:
        ro.chmod(0o755)
    assert _files(calls) == 0 and sorted(x.name for x in ro.iterdir()) == ["run.lock"]


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root reads a 000 file")
def test_a_run_lock_this_user_may_not_open_is_named_as_such(tmp_path, cases8, fake, calls, lock_kind):
    """A run.lock this user may not open, in a folder it can write, was said to be a folder it may not write."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    lock.write_text(f"{_dead_pid()}\n")
    lock.chmod(0)
    try:
        with pytest.raises(bench.RunLocked, match="cannot open .*run.lock .*another user's run may hold it"):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path)
    finally:
        lock.chmod(0o644)
    assert _files(calls) == 0


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root opens any folder")
def test_an_out_inside_a_folder_this_user_may_not_open_stops_in_one_line(tmp_path, cases8, fake, calls, lock_kind):
    """An --out inside a folder this user may not open (another user's private folder) ended the run
    with a PermissionError traceback as the lock looked for the nearest folder."""
    shut = tmp_path / "shut"
    shut.mkdir()
    shut.chmod(0)
    try:
        with pytest.raises(bench.RunLocked, match=f"{shut.name} is a folder this user may not write"):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))},
                      rows_path=shut / "out" / "bench" / "rows.jsonl")
        with pytest.raises(SystemExit, match="bench: cannot take .* is a folder this user may not write"):
            main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(shut / "out"), "--model", f"m={fake()}"])
    finally:
        shut.chmod(0o755)
    assert _files(calls) == 0 and list(shut.iterdir()) == []


@pytest.mark.parametrize("what", ["out is a file", "out/bench is a file", "out is a link to nowhere",
                                  "out/bench is a link loop", "out is a file in a folder this user may not write"])
def test_an_out_that_is_not_a_folder_is_named_in_one_line(tmp_path, cases8, fake, calls, lock_kind, what):
    """An --out that names a file ended the run with a NotADirectoryError traceback. Then OUT/bench as a
    file or --out as a link to nowhere gave 'run.lock (File exists)', a link loop a traceback, and a file
    in a folder this user may not write blamed the folder."""
    out = tmp_path / "out"
    if what == "out/bench is a file":
        out.mkdir()
        (out / "bench").write_text("not a folder\n")
        bad = out / "bench"
    elif what == "out is a link to nowhere":
        out.symlink_to(tmp_path / "nowhere")
        bad = out
    elif what == "out/bench is a link loop":
        out.mkdir()
        (out / "bench").symlink_to("bench")
        bad = out / "bench"
    elif what == "out is a file in a folder this user may not write":
        if os.geteuid() == 0:
            pytest.skip("root writes anywhere")
        ro = tmp_path / "ro"
        ro.mkdir()
        out = bad = ro / "out"
        out.write_text("not a folder\n")
        ro.chmod(0o555)
    else:
        out.write_text("not a folder\n")
        bad = out
    want = rf"cannot take .*run\.lock: {re.escape(str(bad))} is not a folder; give this run another --out"
    try:
        with pytest.raises(bench.RunLocked, match=want):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=out / "bench" / "rows.jsonl")
        with pytest.raises(SystemExit, match="bench: " + want):
            main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(out), "--model", f"m={fake()}"])
    finally:
        if bad.parent.name == "ro":
            bad.parent.chmod(0o755)
    assert _files(calls) == 0 and not (tmp_path / "nowhere").exists()


def test_no_folder_on_the_way_to_the_lock_is_said_in_one_line(tmp_path, cases8, fake, calls, lock_kind, monkeypatch):
    """With no folder on the way to run.lock that can be reached (a Windows drive or share that is not
    there; on Linux, a working folder this user may no longer open) the run ended with StopIteration."""
    monkeypatch.setattr(bench, "_is_dir", lambda p: False)
    with pytest.raises(bench.RunLocked, match="no folder on the way to it can be reached"):
        bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=tmp_path / "out" / "bench" / "rows.jsonl")
    assert _files(calls) == 0 and not (tmp_path / "out").exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps a working folder from being removed")
def test_a_relative_out_from_a_deleted_working_folder_stops_in_one_line(tmp_path, fake, monkeypatch):
    """RunLock() resolved the path before cmd_bench could catch anything: from a working folder since
    deleted, a relative --out ended with a FileNotFoundError traceback (a link loop: RuntimeError)."""
    cmd = fake()
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    with pytest.raises(SystemExit, match="bench: cannot take rel/bench/run.lock"):
        main(["bench", "--assays", "barr", "--seeds", "101", "--out", "rel", "--model", f"m={cmd}"])


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root writes a 0444 file")
def test_a_killed_runs_lock_this_user_cannot_remove_is_named_as_such(tmp_path, cases8, fake, calls, lock_kind,
                                                                      monkeypatch):
    """A killed run's run.lock this user could open but not remove (a locked file; another user's, in a
    sticky folder) was said to be one it cannot open, that another user's run may hold."""
    path = tmp_path / "rows.jsonl"
    lock = path.with_name(bench.LOCK_NAME)
    text = f"{_dead_pid()}\n"
    lock.write_text(text)
    lock.chmod(0o444)       # with flock a read-only lock no run holds is removed and made again
    real = pathlib.Path.unlink

    def unlink(self, *a, **k):
        if self.name == bench.LOCK_NAME:
            raise PermissionError(errno.EPERM, "Operation not permitted", str(self))
        return real(self, *a, **k)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(pathlib.Path, "unlink", unlink)
            with pytest.raises(bench.RunLocked, match=r"cannot remove .*run\.lock, which a run that is not "
                                                      r"running left \(Operation not permitted\): remove it by hand"):
                bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=path)
    finally:
        lock.chmod(0o644)
    assert _files(calls) == 0 and lock.read_text() == text

def test_a_folder_another_run_makes_meanwhile_is_not_called_not_a_folder(tmp_path, cases8, fake, calls, lock_kind,
                                                                           monkeypatch):
    """2 runs starting at once under a new folder: the folder the other run made between this run's 2 looks
    was called 'not a folder', and the run stopped."""
    results, real = tmp_path / "results", bench._is_dir

    def is_dir(p):
        seen = real(p)
        if p == results and not seen:
            (results / "run2" / "bench").mkdir(parents=True, exist_ok=True)     # the other run, just now
        return seen

    monkeypatch.setattr(bench, "_is_dir", is_dir)
    bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=results / "run1" / "bench" / "rows.jsonl",
              log=[].append)
    assert _files(calls) == 1


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root opens any folder")
def test_an_out_linked_to_a_folder_this_user_may_not_open_says_so(tmp_path, cases8, fake, calls, lock_kind):
    """A --out that is a link to a folder this user may not open was called 'not a folder'."""
    shut = tmp_path / "shut"
    (shut / "out").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(shut / "out")
    shut.chmod(0)
    try:
        with pytest.raises(bench.RunLocked, match=r"cannot take .*link/bench/run\.lock \(Permission denied\); "
                                                  r"give this run another --out"):
            bench.run(cases8[:1], models={"m": fake(calls=str(calls))}, rows_path=link / "bench" / "rows.jsonl")
    finally:
        shut.chmod(0o755)
    assert _files(calls) == 0


def test_a_folder_on_a_read_only_file_system_is_named_as_such(tmp_path, cases8, fake, monkeypatch):
    """A read-only mount (EROFS) ended the run with an OSError traceback."""
    monkeypatch.setattr(bench, "_writable", lambda folder: False)
    monkeypatch.setattr(bench, "_read_only_fs", lambda folder: True)
    with pytest.raises(bench.RunLocked, match="is on a read-only file system; give this run an --out it can write"):
        bench.run(cases8[:1], models={"m": fake()}, rows_path=tmp_path / "bench" / "rows.jsonl")
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- asking again calls that got no answer

def test_external_marks_only_its_own_failures_no_answer(cases8):
    p, py = cases8[0]["packet"], shlex.quote(sys.executable)
    hung = policies.external(f"{py} -c 'import time; time.sleep(30)'", p, timeout=0.5)
    gone = policies.external("/nonexistent/flexbench-model", p, timeout=5)
    crash = policies.external(f"{py} -c 'import sys; print(\"Traceback\"); sys.exit(1)'", p, timeout=30)
    empty = policies.external(f"{py} -c 'pass'", p, timeout=30)
    blank = policies.external(f"{py} -c 'print(\"   \")'", p, timeout=30)
    for d, why in ((hung, "no answer within"), (gone, "could not start"), (crash, "unparseable output"),
                   (empty, "unparseable output"), (blank, "unparseable output")):
        assert d["call"] == "invalid" and why in d["rationale"] and d["no_answer"] is True
    # output that is not a decision, from a command that exited 0: its model's own answer, which stands
    junk = policies.external(f"{py} -c 'print(\"I think it is genuine\")'", p, timeout=30)
    assert junk["call"] == "invalid" and "unparseable output" in junk["rationale"] and "no_answer" not in junk
    # a model's own invalid answer, as an adapter prints it: no mark, so it stands
    own = {"call": "invalid", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"},
           "rationale": "the reply is not JSON"}
    d = policies.external(f"{py} -c {shlex.quote('print(' + repr(json.dumps(own)) + ')')}", p, timeout=30)
    assert d["rationale"] == "the reply is not JSON" and "no_answer" not in d


def test_a_failed_command_that_prints_json_without_a_call_got_no_answer(cases8, fake):
    """A wrapper that failed and printed {"error": ...} got a row without the no_answer mark, so
    --retry-invalid never asked it again, unlike the same failure with nothing printed."""
    p = cases8[0]["packet"]
    failed = policies.external(fake(say='{"error": "overloaded"}', exit=1), p, timeout=60)
    assert failed["call"] == "invalid" and failed["no_answer"] is True
    own = policies.external(fake(say='{"error": "overloaded"}'), p, timeout=60)     # exited 0: its model's answer
    assert "call" not in own and "no_answer" not in own
    said = {"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}, "rationale": "x"}
    late = policies.external(fake(say=json.dumps(said), exit=1), p, timeout=60)    # a decision stands, exit or not
    assert late["call"] == "genuine" and "no_answer" not in late


def test_retry_invalid_asks_again_only_the_calls_that_got_no_answer(tmp_path, cases8, fake, calls):
    cs, path = cases8[:4], tmp_path / "rows.jsonl"
    ids, h = [c["packet"]["case_id"] for c in cs], [fake_hash(c["packet"]) for c in cs]
    # 0: the adapter got no reply; 1: the command printed no decision; 2: the model's own invalid
    # answer; 3: a good answer
    first = bench.run(cs, models={"m": fake(no_answer=[h[0]], garbage=[h[1]], own_invalid=[h[2]])},
                      rows_path=path, jobs=4, log=[].append)
    by = {r["case_id"]: r for r in first if r["policy"] == "m"}
    assert [by[i]["decision"]["call"] for i in ids[:3]] == ["invalid"] * 3
    assert [by[i]["decision"].get("no_answer") for i in ids] == [True, True, None, None]
    # resume alone keeps every row, as before
    again = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=[].append)
    assert _files(calls) == 0 and again.retried == 0 and again.replaced_file is None
    notes = []
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     jobs=2, log=notes.append)
    assert _files(calls) == 2 and rows.retried == 2 and rows.resumed == 2
    assert any(n.startswith("retry-invalid: asking 2 model calls again") for n in notes), notes
    new = {r["case_id"]: r for r in rows if r["policy"] == "m"}
    for i, c in zip(ids[:2], cs):
        assert new[i]["decision"]["rationale"] == f"fake {fake_idx(c['packet'])}" and new[i]["overall"] >= 0
        assert "no_answer" not in new[i]["decision"]
    for i in ids[2:]:                   # the model's own answers stand, as read back from the file
        assert new[i] == json.loads(json.dumps(by[i], default=str))
    # the old rows are kept aside; the rows file holds one row per task, and every reader counts the same one
    moved = [json.loads(x) for x in (tmp_path / rows.replaced_file).read_text().splitlines()]
    assert rows.replaced_file.startswith("rows.replaced-") and rows.replaced_cost_usd == 0.0
    assert sorted(_key(r) for r in moved) == [(i, "m", 0) for i in sorted(ids[:2])]
    assert all(r["decision"]["no_answer"] is True for r in moved)
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 4 * 3 + 4
    shown, left_out, repeated, bad_repeat = bench_report.usable(bench_report.load_rows(path)[0])
    assert (left_out, repeated, bad_repeat) == (0, 0, 0)
    assert {_key(r): r["decision"] for r in shown} == {_key(r): json.loads(json.dumps(r["decision"])) for r in rows}
    # nothing is left to ask
    notes = []
    last = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     log=notes.append)
    assert _files(calls) == 2 and last.retried == 0 and any("nothing to ask again" in n for n in notes)


def test_an_interrupted_retry_loses_no_row(tmp_path, cases8, fake, calls):
    """A retry stopped after it moved rows aside: the next run puts back the rows that got no new
    answer, as if they had never moved. A plain resume then asks nothing, as before the stopped run,
    and --retry-invalid asks them again."""
    cs, path = cases8[:3], tmp_path / "rows.jsonl"
    ids = [c["packet"]["case_id"] for c in cs]
    first = bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path,
                      log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                  log=_stop_after_one_answer)
    good, bad = bench.load_rows(path)
    m = [r for r in good if r["policy"] == "m"]
    assert bad == 0 and len(m) == 1 and "no_answer" not in m[0]["decision"]     # the 1 answer that came back
    (side,) = tmp_path.glob("rows.replaced-*.jsonl")
    assert len(side.read_text().splitlines()) == 3
    assert (tmp_path / "rows.pending").read_text() == side.name + "\n"
    notes = []
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=notes.append)
    assert _files(calls) == 1 and rows.resumed == 3 and rows.retried == 0 and rows.replaced_file is None
    assert any(n.startswith(f"put back the old rows of 2 model calls that a stopped run had moved aside to ask "
                            f"again and not replaced ({side.name}): rows.jsonl holds them") for n in notes), notes
    assert not (tmp_path / "rows.pending").exists()
    new = {r["case_id"]: r for r in rows if r["policy"] == "m"}
    old = {r["case_id"]: json.loads(json.dumps(r, default=str)) for r in first if r["policy"] == "m"}
    assert new[ids[0]]["decision"]["rationale"] == f"fake {fake_idx(cs[0]['packet'])}"
    assert [new[i] for i in ids[1:]] == [old[i] for i in ids[1:]]
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 3 * 3 + 3
    # done twice, nothing comes back twice
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=[].append)
    assert _files(calls) == 1 and rows.resumed == 3 and len(bench.load_rows(path)[0]) == 3 * 3 + 3
    # --retry-invalid asks the 2 again
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     log=[].append)
    assert _files(calls) == 3 and rows.retried == 2
    assert [r["decision"]["rationale"] for r in rows if r["policy"] == "m"] == [
        f"fake {fake_idx(c['packet'])}" for c in cs]
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 3 * 3 + 3 and not (tmp_path / "rows.pending").exists()


def test_retry_invalid_never_asks_again_a_wrapper_that_relayed_prose(tmp_path, cases8, fake, calls):
    """A wrapper that prints its model's prose as is and exits 0 got free tries until a reply parsed,
    while the same reply through a repo adapter stood as 0."""
    cs, path = cases8[:3], tmp_path / "rows.jsonl"
    bench.run(cs, models={"relay": fake(say="I think this response is genuine.")}, rows_path=path, log=[].append)
    notes = []
    rows = bench.run(cs, models={"relay": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     log=notes.append)
    assert _files(calls) == 0 and rows.retried == 0 and rows.replaced_file is None
    assert any("nothing to ask again" in n for n in notes), notes
    assert bench.summarize(rows)["policies"]["relay"]["invalid"] == 3


def test_a_plain_resume_names_the_rows_that_got_no_answer(tmp_path, cases8, fake, calls):
    cs, path = cases8[:3], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs[:2]])}, rows_path=path,
              log=[].append)
    notes = []
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=notes.append)
    assert _files(calls) == 0 and rows.resumed == 3 and rows.retried == 0
    said = [n for n in notes if "--retry-invalid" in n]
    assert len(said) == 1 and said[0].startswith("resume: 2 model rows in rows.jsonl got no answer"), notes


# ----------------------------------------------------------------------------- a cost cap changes no score

def test_a_retry_the_cost_cap_stops_changes_no_score(tmp_path, cases8, fake, calls):
    """The rows to ask again left the rows file at the start and never came back when the cap kept their
    calls from starting: that model's zeros vanished from its score with no call made."""
    cs, path = cases8[:4], tmp_path / "rows.jsonl"
    first = bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs[:2]], cost=0.01)},
                      rows_path=path, log=[].append)
    before = bench.summarize(first)["policies"]["m"]
    assert (before["n"], before["invalid"]) == (4, 2)
    notes = []           # $0.02 spent already, and a cap of $0.02: no call can start
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     max_cost_usd=0.02, log=notes.append)
    after = bench.summarize(rows)["policies"]["m"]
    assert _files(calls) == 0
    assert (after["n"], after["invalid"], after["overall"]) == (before["n"], before["invalid"], before["overall"])
    assert rows.retried == 0 and rows.skipped == [] and rows.replaced_cost_usd == 0.0
    assert rows.kept == [{"case_id": c["packet"]["case_id"], "policy": "m", "repeat": 0, "why": "no answer"}
                         for c in cs[:2]]
    assert any(n.startswith("cost cap $0.02 reached: 2 of the 2 model calls to ask again were not asked")
               for n in notes), notes
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 4 * 3 + 4
    assert ({_key(r): r["decision"] for r in good if r["policy"] == "m"}
            == {_key(r): json.loads(json.dumps(r["decision"])) for r in first if r["policy"] == "m"})
    # the same command without the cap asks them
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     log=[].append)
    assert _files(calls) == 2 and rows.retried == 2 and rows.kept == []
    assert bench.summarize(rows)["policies"]["m"]["invalid"] == 0


def test_a_cap_reached_during_a_retry_puts_back_only_the_calls_not_started(tmp_path, cases8, fake, calls):
    cs, path = cases8[:4], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs[:2]], cost=0.01)}, rows_path=path,
              log=[].append)
    notes = []           # $0.02 spent; the first call asked again brings it to $0.03, past the cap
    rows = bench.run(cs, models={"m": fake(calls=str(calls), cost=0.01)}, rows_path=path, resume=True,
                     retry_invalid=True, max_cost_usd=0.025, jobs=1, log=notes.append)
    assert _files(calls) == 1 and rows.retried == 1 and rows.skipped == [] and rows.replaced_cost_usd == 0.0
    assert rows.kept == [{"case_id": cs[1]["packet"]["case_id"], "policy": "m", "repeat": 0, "why": "no answer"}]
    s = bench.summarize(rows)["policies"]["m"]
    assert (s["n"], s["invalid"]) == (4, 1)
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 4 * 3 + 4
    assert len((tmp_path / rows.replaced_file).read_text().splitlines()) == 2     # both moved first, as a record
    assert any("1 of the 2 model calls to ask again were not asked" in n for n in notes), notes


def test_cli_a_retry_the_cost_cap_stops_keeps_the_summary(tmp_path, capsys, cases8, fake, calls):
    """The README's own command form (--resume --retry-invalid with --max-cost) at a cap already reached."""
    out = tmp_path / "out"
    base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out)]
    h = [fake_hash(c["packet"]) for c in cases8[:2]]
    assert main(base + ["--model", f"fake={fake(no_answer=h, cost=0.01)}"]) == 0
    first = json.loads((out / "bench" / "summary.json").read_text())["policies"]["fake"]
    capsys.readouterr()
    assert main(base + ["--model", f"fake={fake(calls=str(calls))}", "--resume", "--retry-invalid",
                        "--max-cost", "0.01"]) == 0
    text = capsys.readouterr().out
    summary = json.loads((out / "bench" / "summary.json").read_text())
    assert _files(calls) == 0 and summary["policies"]["fake"] == first and first["invalid"] == 2
    run = summary["run"]
    assert run["retried_model_rows"] == 0 and run["skipped"] == [] and len(run["kept_by_cost_cap"]) == 2
    assert "the cost cap kept 2 model calls from being asked again" in text


class _Stop(Exception):
    """Stands in for Ctrl-C (or kill -9) right after the first new answer is written."""


def _stop_after_one_answer(line: str) -> None:
    if line.startswith("  [1/"):
        raise _Stop


def test_a_cap_after_a_stopped_retry_changes_no_score(tmp_path, cases8, fake, calls):
    """A retry stopped after it moved rows aside left them only in the side file: a resume the cost
    cap then stopped dropped those zeros, and the model's mean went up without a call."""
    cs, path = cases8[:4], tmp_path / "rows.jsonl"
    na = [fake_hash(c["packet"]) for c in cs[:3]]
    bench.run(cs, models={"m": fake(no_answer=na, cost=0.01)}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake(cost=0.01)}, rows_path=path, resume=True, retry_invalid=True,
                  log=_stop_after_one_answer)
    notes = []
    # a plain resume with a cap: $0.02 spent already, so no call can start; the 2 rows come back and count
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, max_cost_usd=0.01,
                     log=notes.append)
    assert _files(calls) == 0 and rows.skipped == [] and rows.kept == [] and rows.resumed == 4
    assert any(n.startswith("put back the old rows of 2 model calls that") for n in notes), notes
    s = bench.summarize(rows)["policies"]["m"]
    assert (s["n"], s["invalid"]) == (4, 2)
    # --retry-invalid at the cap: the 2 move aside, are not asked, and their old rows are back
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, retry_invalid=True,
                     max_cost_usd=0.01, log=[].append)
    assert _files(calls) == 0 and rows.skipped == [] and rows.retried == 0
    assert [k["why"] for k in rows.kept] == ["no answer", "no answer"]
    s = bench.summarize(rows)["policies"]["m"]
    assert (s["n"], s["invalid"]) == (4, 2)     # the 2 calls never asked again keep their zeros
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good if r["policy"] == "m"]
    assert bad == 0 and len(keys) == len(set(keys)) == 4 and not (tmp_path / "rows.pending").exists()


def test_a_new_run_after_a_stopped_retry_keeps_the_old_rows_whole(tmp_path, cases8, fake, calls):
    """A new run sets aside the rows file of the run before with the rows a stopped retry had moved
    out of it put back first, and no later run reads that side file again."""
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    ids = [c["packet"]["case_id"] for c in cs]
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    notes = []
    bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, max_cost_usd=0.0, log=notes.append)
    assert any(n.startswith("put back the old rows of 1 model call that") for n in notes), notes
    (kept,) = tmp_path.glob("rows.2*.jsonl")
    good, bad = bench.load_rows(kept)
    m = {r["case_id"]: r for r in good if r["policy"] == "m"}
    assert bad == 0 and len(good) == 2 * 3 + 2
    assert "no_answer" not in m[ids[0]]["decision"] and m[ids[1]]["decision"]["no_answer"] is True
    assert not (tmp_path / "rows.pending").exists() and len(list(tmp_path.glob("rows.replaced-*.jsonl"))) == 1
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, max_cost_usd=0.0,
                     log=[].append)
    assert _files(calls) == 0 and rows.kept == [] and len(rows.skipped) == 2


@pytest.mark.parametrize("how", ["deleted", "emptied", "a lone newline", "blank lines", "a byte-order mark",
                                 "a UTF-16 mark"])
def test_a_rows_file_deleted_or_emptied_by_hand_gets_nothing_back(tmp_path, cases8, fake, calls, how):
    """A rows file emptied by hand got a stopped retry's old rows back, unlike a deleted one: a plain
    resume then kept old invalid rows that the stopped run had already replaced."""
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    if how == "deleted":
        path.unlink()
    else:       # echo > rows.jsonl, or an editor's save, leaves a newline
        path.write_bytes({"emptied": b"", "a lone newline": b"\n", "blank lines": b"\r\n  \n\n",
                          "a byte-order mark": b"\xef\xbb\xbf\r\n", "a UTF-16 mark": b"\xff\xfe\r\x00\n\x00"}[how])
    assert bench.pending_rows(path) == ([], [])
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, max_cost_usd=0.0,
                     log=[].append)
    assert _files(calls) == 0 and rows.resumed == 0 and rows.kept == [] and len(rows.skipped) == 2
    assert not (tmp_path / "rows.pending").exists() and len(list(tmp_path.glob("rows.replaced-*.jsonl"))) == 1


def test_a_finished_retry_leaves_its_side_file_alone(tmp_path, cases8, fake, calls):
    """Rows of a side file whose run had ended came back into the rows file after a line was deleted there."""
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    rows = bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=[].append)
    assert rows.retried == 2 and not (tmp_path / "rows.pending").exists()
    lines = path.read_text().splitlines(keepends=True)
    drop = next(i for i, x in enumerate(lines) if json.loads(x)["policy"] == "m")
    path.write_text("".join(lines[:drop] + lines[drop + 1:]))      # a model row deleted by hand
    notes = []
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, max_cost_usd=0.0,
                     log=notes.append)
    assert _files(calls) == 0 and rows.kept == [] and len(rows.skipped) == 1
    assert not any("put back" in n for n in notes), notes


def test_a_stopped_retry_puts_back_every_copy_in_its_order(tmp_path, cases8, fake):
    """A rows file can hold 2 rows for one call (the first counts): both move aside, and both come back
    in their order, so every reader counts the same row as before."""
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    second = cs[1]["packet"]["case_id"]
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    (row,) = [r for r in bench.load_rows(path)[0] if r["policy"] == "m" and r["case_id"] == second]
    with open(path, "a") as f:
        f.write(json.dumps({**row, "decision": {**row["decision"], "rationale": "a second copy"}}) + "\n")
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    notes = []
    rows = bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, log=notes.append)
    assert any(n.startswith("put back the old rows of 1 model call that") for n in notes), notes
    assert any("1 repeated rows ignored" in n for n in notes), notes
    copies = [r["decision"]["rationale"] for r in bench.load_rows(path)[0]
              if r["policy"] == "m" and r["case_id"] == second]
    assert copies == [row["decision"]["rationale"], "a second copy"]
    (m,) = [r for r in rows if r["policy"] == "m" and r["case_id"] == second]
    shown = bench_report.usable(bench_report.load_rows(path)[0])[0]
    (r,) = [r for r in shown if r["policy"] == "m" and r["case_id"] == second]
    assert m["decision"] == r["decision"] == row["decision"]


def test_a_put_back_after_a_kill_mid_line_keeps_every_row_readable(tmp_path, cases8, fake):
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    with open(path, "a") as f:
        f.write('{"case_id": "cut off by a kill')
    notes = []
    rows = bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, log=notes.append)
    assert rows.resumed == 2 and any(n.startswith("put back the old rows of 1 model call that") for n in notes), notes
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 1 and len(keys) == len(set(keys)) == 2 * 3 + 2


def test_bench_report_counts_the_rows_a_stopped_retry_moved_aside(tmp_path, cases8, fake, capsys):
    """The page left out the rows a stopped retry had moved aside: it showed fewer rows than the next
    bench run counts."""
    out = tmp_path / "out"
    cs, path = cases8[:3], out / "bench" / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    waiting, sides = bench.pending_rows(path)
    assert [r["case_id"] for r in waiting] == [c["packet"]["case_id"] for c in cs[1:]]
    assert sides == [p.name for p in path.parent.glob("rows.replaced-*.jsonl")]
    capsys.readouterr()
    page, shown = bench_report.write(out)
    assert shown["policies"]["m"]["n"] == 3 and shown["policies"]["m"]["invalid"] == 2
    assert "Counted with the old rows of 2 model calls that a run moved aside to ask again" in capsys.readouterr().err
    assert f"bench/rows.jsonl + {sides[0]}" in page.read_text()
    assert (path.parent / "rows.pending").exists()          # the report only reads


def test_bench_report_reads_one_moment_of_a_run_that_starts_a_retry(tmp_path, cases8, fake, monkeypatch, capsys):
    """bench_report read rows.jsonl twice: a retry that moved rows aside between the reads (or a new
    answer) dropped calls from the page."""
    out = tmp_path / "out"
    cs, path = cases8[:3], out / "bench" / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    real, seen = bench_report.load_rows, []

    def load_rows(src):     # a retry starts after rows.pending was looked at, before the rows file is read
        if not seen:
            bench._move_aside(path, {(c["packet"]["case_id"], "m", 0) for c in cs})
        seen.append(src)
        return real(src)
    monkeypatch.setattr(bench_report, "load_rows", load_rows)
    capsys.readouterr()
    page, shown = bench_report.write(out)
    assert shown["policies"]["m"]["n"] == 3 and shown["policies"]["m"]["invalid"] == 3 and len(seen) == 2
    assert "Counted with the old rows of 3 model calls" in capsys.readouterr().err
    assert "Counted with the old rows of 3 model calls" in page.read_text()


def test_bench_report_survives_a_run_that_ends_during_its_read(tmp_path, cases8, fake, monkeypatch):
    """A run that ended (and removed rows.pending) during the read made bench_report fail on rows.pending."""
    out = tmp_path / "out"
    cs, path = cases8[:3], out / "bench" / "rows.jsonl"
    bench.run(cs, models={"m": fake(no_answer=[fake_hash(c["packet"]) for c in cs])}, rows_path=path, log=[].append)
    with pytest.raises(_Stop):
        bench.run(cs, models={"m": fake()}, rows_path=path, resume=True, retry_invalid=True, log=_stop_after_one_answer)
    real, seen = bench_report.load_rows, []

    def load_rows(src):     # the run ends right after the rows file is read: its rows are all in, rows.pending gone
        got = real(src)
        if not seen:
            bench._put_back(path, [].append)
        seen.append(src)
        return got
    monkeypatch.setattr(bench_report, "load_rows", load_rows)
    page, shown = bench_report.write(out)
    assert shown["policies"]["m"]["n"] == 3 and len(seen) == 2 and not (path.parent / "rows.pending").exists()


def test_cli_ctrl_c_during_a_retry_says_to_leave_rows_pending(tmp_path, capsys, monkeypatch, fake):
    out = tmp_path / "out"

    def stopped(*args, **kwargs):           # Ctrl-C after a retry moved rows aside
        (out / "bench" / "rows.pending").write_text("rows.replaced-20261207-000000.jsonl\n")
        raise KeyboardInterrupt
    monkeypatch.setattr(bench, "run", stopped)
    assert main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(out), "--model", f"m={fake()}"]) == 130
    assert "(leave rows.pending there: the next run puts back the old rows it points to)" in capsys.readouterr().out


# ----------------------------------------------------------------------------- answers to an older packet

def test_resume_asks_again_the_rows_that_answered_an_older_packet(tmp_path, cases8, fake, calls, monkeypatch):
    """Rows were matched by case, policy and repeat only, so after a packet change a resume kept the
    old answers next to new ones."""
    cs, path = cases8[:3], tmp_path / "rows.jsonl"
    first = bench.run(cs, models={"m": fake()}, rows_path=path, log=[].append)
    assert [r["packet_sha256"] for r in first if r["policy"] == "m"] == [bench.packet_sha(c["packet"]) for c in cs]
    real = policies.model_packet
    monkeypatch.setattr(policies, "model_packet", lambda p: {**real(p), "note": "the packet changed"})
    notes = []
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=notes.append)
    assert _files(calls) == 3 and rows.stale == 3 and rows.retried == 3 and rows.resumed == 0
    assert any(n.startswith("resume: asking 3 model calls again: their rows answered an older packet")
               for n in notes), notes
    m = [r for r in rows if r["policy"] == "m"]
    assert [r["decision"]["rationale"] for r in m] == [f"fake {fake_idx(c['packet'])}" for c in cs]
    assert [r["packet_sha256"] for r in m] == [bench.packet_sha(c["packet"]) for c in cs]
    moved = [json.loads(x) for x in (tmp_path / rows.replaced_file).read_text().splitlines()]
    assert sorted(_key(r) for r in moved) == sorted(_key(r) for r in first if r["policy"] == "m")
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 3 * 3 + 3
    # rows written before packet_sha256 was kept stand, as before
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    path.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "packet_sha256"}) + "\n" for r in lines))
    monkeypatch.setattr(policies, "model_packet", real)
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, log=[].append)
    assert _files(calls) == 3 and rows.stale == 0 and rows.resumed == 3


def test_a_stale_row_the_cost_cap_stops_stands(tmp_path, cases8, fake, calls, monkeypatch):
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    first = bench.run(cs, models={"m": fake(cost=0.01)}, rows_path=path, log=[].append)
    real = policies.model_packet
    monkeypatch.setattr(policies, "model_packet", lambda p: {**real(p), "note": "the packet changed"})
    rows = bench.run(cs, models={"m": fake(calls=str(calls))}, rows_path=path, resume=True, max_cost_usd=0.02,
                     log=[].append)
    assert _files(calls) == 0 and rows.stale == 2 and rows.retried == 0
    assert [k["why"] for k in rows.kept] == ["older packet", "older packet"]
    assert [r for r in rows if r["policy"] == "m"] == json.loads(json.dumps([r for r in first if r["policy"] == "m"]))
    good, bad = bench.load_rows(path)
    keys = [_key(r) for r in good]
    assert bad == 0 and len(keys) == len(set(keys)) == 2 * 3 + 2


def test_retry_invalid_needs_resume(tmp_path, cases8, fake):
    with pytest.raises(ValueError, match="retry_invalid needs resume"):
        bench.run(cases8[:1], models={"m": fake()}, rows_path=tmp_path / "rows.jsonl", retry_invalid=True)
    with pytest.raises(SystemExit) as e:
        main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(tmp_path / "out"), "--retry-invalid",
              "--model", f"fake={fake()}"])
    assert "--resume" in str(e.value) and not (tmp_path / "out").exists() and not (tmp_path / "rows.jsonl").exists()


def test_cli_retry_invalid_and_every_reader_count_the_same_rows(tmp_path, capsys, cases8, fake, calls):
    out = tmp_path / "out"
    h = [fake_hash(c["packet"]) for c in cases8[:2]]
    base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out)]
    assert main(base + ["--model", f"fake={fake(no_answer=h)}"]) == 0
    assert json.loads((out / "bench" / "summary.json").read_text())["policies"]["fake"]["invalid"] == 2
    capsys.readouterr()
    assert main(base + ["--model", f"fake={fake(calls=str(calls))}", "--resume", "--retry-invalid"]) == 0
    assert "retry-invalid: asking 2 model calls again" in capsys.readouterr().out and _files(calls) == 2
    summary = json.loads((out / "bench" / "summary.json").read_text())
    run = summary["run"]
    assert run["retry_invalid"] is True and run["retried_model_rows"] == 2 and run["resumed_model_rows"] == 6
    assert (out / "bench" / run["replaced_rows_file"]).is_file() and run["replaced_cost_usd"] == 0.0
    assert summary["policies"]["fake"]["n"] == 8 and summary["policies"]["fake"]["invalid"] == 0
    scores = [json.loads(x) for x in (out / "bench" / "scores.jsonl").read_text().splitlines()]
    shown, *gaps = bench_report.usable(bench_report.load_rows(out / "bench" / "rows.jsonl")[0])
    assert gaps == [0, 0, 0]
    assert {_key(r): r["decision"] for r in shown} == {_key(r): r["decision"] for r in scores}
    assert bench_report.main([str(out)]) == 0       # the page reads scores.jsonl: the same rows


# ----------------------------------------------------------------------------- API key check before a run

def test_a_repo_adapter_without_its_key_stops_the_run_before_any_call(tmp_path, cases8, monkeypatch):
    py = shlex.quote(sys.executable)
    claude, openai = f"{py} -m flexbench.claude_policy", f"{py} -m flexbench.openai_policy"
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = tmp_path / "bench" / "rows.jsonl"
    with pytest.raises(ValueError, match="'opus': ANTHROPIC_API_KEY is not set"):
        bench.run(cases8[:1], models={"opus": claude}, rows_path=path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "  ")           # empty once trimmed, as the adapter reads it
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is not set"):
        bench.check_commands({"opus": claude})
    stand_in = "sk-ant-test-0000-not-a-real-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", stand_in)
    with pytest.raises(ValueError) as e:
        bench.run(cases8[:1], models={"opus": claude, "astra": f"{openai} --effort low"}, rows_path=path)
    assert "'astra': OPENAI_API_KEY is not set" in str(e.value) and stand_in not in str(e.value)
    assert not path.parent.exists()                          # nothing written, no lock taken
    # a dry run sends nothing, so it needs no key; other commands are not checked; nor is any without a rows file
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    bench.check_commands({"a": f"{openai} --dry-run", "b": f"{py} -mflexbench.claude_policy --effort low --dry",
                          "c": f"{py} -m some_other_adapter", "d": f"{py} -c 'print(1)'"})
    bench.check_commands({"opus": claude}, keys=False)


def test_without_a_rows_file_a_missing_key_scores_invalid_as_before(cases8, monkeypatch, root):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", str(root) + (os.pathsep + old if old else ""))
    rows = bench.run(cases8[:1], models={"opus": f"{shlex.quote(sys.executable)} -m flexbench.claude_policy"},
                     timeout=120)
    (m,) = [r for r in rows if r["policy"] == "opus"]
    assert m["decision"]["call"] == "invalid" and "ANTHROPIC_API_KEY is not set" in m["decision"]["rationale"]
    assert m["decision"]["no_answer"] is True        # nothing was sent: --retry-invalid asks it again


def test_cli_names_a_missing_key_before_any_call(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(out),
              "--model", f"astra={shlex.quote(sys.executable)} -m flexbench.openai_policy"])
    assert "OPENAI_API_KEY is not set" in str(e.value) and not out.exists()


@pytest.mark.parametrize("bad", ["sk-test\n0000-not-a-real-key", "sk-test\r\n0000-not-a-real-key",
                                 "sk-test 0000-not-a-real-key", "sk-test\t0000-not-a-real-key",
                                 "sk-test\u20190000-not-a-real-key", "sk-test\x080000-not-a-real-key",
                                 "sk-test\x1b[D0000-not-a-real-key"],
                         ids=["LF inside", "CRLF inside", "a space inside", "a tab inside", "a curly quote",
                              "a backspace", "an escape sequence"])
def test_a_key_a_header_cannot_carry_stops_the_run_before_any_call(tmp_path, cases8, monkeypatch, bad):
    """Only whether the key was set was checked: a key with a line break inside passed, and every
    answer of the paid run was then invalid at $0."""
    py = shlex.quote(sys.executable)
    path = tmp_path / "bench" / "rows.jsonl"
    for var, cmd in (("ANTHROPIC_API_KEY", f"{py} -m flexbench.claude_policy"),
                     ("OPENAI_API_KEY", f"{py} -m flexbench.openai_policy --effort low")):
        monkeypatch.setenv(var, bad)
        with pytest.raises(ValueError, match=f"'m': {var} holds characters an HTTP header cannot carry") as e:
            bench.check_commands({"m": cmd})
        assert "0000-not-a-real-key" not in str(e.value) and "another control character" in str(e.value)
        with pytest.raises(bench.ApiKeyError):
            bench.run(cases8[:1], models={"m": cmd}, rows_path=path)
        assert not path.parent.exists()                      # nothing written, no lock taken
        # white space around the key is trimmed, as the adapter trims it
        monkeypatch.setenv(var, "  sk-test-0000-not-a-real-key\n")
        bench.check_commands({"m": cmd})


def test_resume_needs_a_key_only_for_a_model_with_calls_left(tmp_path, cases8, fake, monkeypatch):
    """Every model's key was checked before a resume read its rows: finishing one model's calls
    needed the other model's key too, and so did writing the summary of a finished run."""
    py = shlex.quote(sys.executable)
    models = {"opus": f"{py} -m flexbench.claude_policy", "astra": f"{py} -m flexbench.openai_policy"}
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cs, path = cases8[:2], tmp_path / "rows.jsonl"
    # the same names first ran through the fake; astra got no answer on the first case
    bench.run(cs, models={"opus": fake(), "astra": fake(no_answer=[fake_hash(cs[0]["packet"])])}, rows_path=path,
              log=[].append)
    text = path.read_text()
    rows = bench.run(cs, models=models, rows_path=path, resume=True, log=[].append)
    assert rows.resumed == 4 and rows.skipped == [] and path.read_text() == text      # nothing left: no key needed
    # only astra has a call left: only its key is checked, before any row moves
    with pytest.raises(bench.ApiKeyError, match="'astra': OPENAI_API_KEY is not set"):
        bench.run(cs, models=models, rows_path=path, resume=True, retry_invalid=True, log=[].append)
    assert path.read_text() == text and sorted(p.name for p in tmp_path.iterdir()) == ["rows.jsonl"]
    with pytest.raises(bench.ApiKeyError, match="'opus': ANTHROPIC_API_KEY is not set"):
        bench.run(cs, models=models, rows_path=path, resume=True, repeats=2, log=[].append)
    # a second repeat is left for both, but the cost cap is reached already: no call starts, so no key is needed
    rows = bench.run(cs, models=models, rows_path=path, resume=True, repeats=2, max_cost_usd=0.01, log=[].append)
    assert len(rows.skipped) == 4 and path.read_text() == text


def test_cli_resume_needs_a_key_only_for_a_model_with_calls_left(tmp_path, capsys, fake, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    out = tmp_path / "out"
    base = ["bench", "--assays", "barr", "--seeds", "101", "--out", str(out)]
    assert main(base + ["--model", f"opus={fake()}"]) == 0
    text = (out / "bench" / "rows.jsonl").read_text()
    claude = f"opus={shlex.quote(sys.executable)} -m flexbench.claude_policy"
    assert main(base + ["--model", claude, "--resume"]) == 0           # every call done: the summary is written
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:                                 # a second repeat to make: its key is needed
        main(base + ["--model", claude, "--resume", "--repeats", "2"])
    assert "'opus': ANTHROPIC_API_KEY is not set" in str(e.value)
    assert (out / "bench" / "rows.jsonl").read_text() == text


def test_a_command_that_starts_the_adapter_through_a_wrapper_is_not_checked(monkeypatch):
    """env, op run or uv run --env-file can set the key for the adapter, out of the bench's sight:
    such a command was refused although the adapter would find its key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    bench.check_commands({"a": "env ANTHROPIC_API_KEY=sk-test-0000-not-a-real-key python -m flexbench.claude_policy",
                          "b": "op run --env-file=keys.env -- python3 -m flexbench.openai_policy --effort low",
                          "c": "uv run --env-file .env python -m flexbench.claude_policy"}, programs=False)
    py = shlex.quote(sys.executable)
    for cmd in (f"{py} -m flexbench.claude_policy", "python3 -m flexbench.claude_policy",
                "venv/bin/python3.12 -X utf8 -m flexbench.openai_policy"):
        with pytest.raises(bench.ApiKeyError, match="is not set"):
            bench.check_commands({"m": cmd}, programs=False)


def test_python_options_run_together_with_m_are_read(monkeypatch):
    """python -Em mod runs mod as python -E -m mod does: the key check let such a command through,
    and the estimate found no module in it."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for cmd in ("python -Em flexbench.claude_policy", "python3 -sEmflexbench.claude_policy --effort low"):
        assert bench.adapter_of(cmd)[0] == "flexbench.claude_policy"
        with pytest.raises(bench.ApiKeyError, match="is not set"):
            bench.check_commands({"m": cmd}, programs=False)
    assert bench._module_args("python -Em flexbench.claude_policy --effort low") == (
        "flexbench.claude_policy", ["--effort", "low"])
    assert bench._module_args("python -Wm script.py") == (None, [])     # -W takes a value, here "m"
    mod = "flexbench.claude_policy"
    for cmd, args in ((f"python -tm {mod}", []), (f"python -X dev -W ignore -m {mod} --x", ["--x"]),
                      (f"python --check-hash-based-pycs always -m {mod}", []), (f"uv run -m {mod}", []),
                      # a wrapper's own flags are not python's: caffeinate -dims, docker run -im 2g
                      (f"caffeinate -dims python -m {mod}", []), (f"docker run -im 2g img python3 -m {mod}", [])):
        assert bench._module_args(cmd) == (mod, args), cmd
    for cmd in (f"python -c 'import x' -m {mod}", f"python -Ic pass -m {mod}", f"python script.py -m {mod}",
                f"python - -m {mod}", f"caffeinate -dims python script.py -m {mod}"):
        assert bench._module_args(cmd) == (None, []), cmd
    # words that only start with "python" are not the program, and a wrapper's own -m is not python's
    for cmd, args in ((f"env PYTHONPATH=src python -m {mod}", []),
                      (f"env PYTHONUNBUFFERED=1 python3 -m {mod} --effort low", ["--effort", "low"]),
                      (f"uv run --with python-dotenv python -m {mod}", []),
                      (f"uv run --python python3.12 python -m {mod}", []),
                      (f"conda run -n python311 python -m {mod}", []),
                      (f"docker run --rm -i python:3.12 python -m {mod}", []),
                      (f"caffeinate -m python -m {mod}", []), (f"caffeinate -d -i -m -s python -m {mod}", []),
                      (f"docker run -m 2g img python3 -m {mod}", []), (f"/usr/bin/env python3.13t -m {mod}", []),
                      (f"Python.exe -m {mod}", [])):
        assert bench._module_args(cmd) == (mod, args), cmd
    assert bench.adapter_of(f"env PYTHONPATH=src python -m {mod}")[0] == mod


def test_a_python_named_word_that_is_not_the_program_hides_no_module():
    """Since any python-named word counted as the program, uv run -m MOD --model python lost its module,
    and so did a command with a NAME=value or a docker volume naming python. A wrapper's -m right before
    the program is still not python's, and python with a script runs no module."""
    mod = "flexbench.claude_policy"
    for cmd, args in ((f"uv run -m {mod} --model python", ["--model", "python"]),
                      (f"op run -- uv run -m {mod} --model python3", ["--model", "python3"]),
                      (f"uv run -m{mod} --interpreter python3.12", ["--interpreter", "python3.12"]),
                      (f"env PY=/usr/bin/python3 uv run -m {mod}", []),
                      (f"docker run --rm -i -v /opt/python:/opt/python -m 2g img python -m {mod}", []),
                      (f"py -3.12 -m {mod} --effort low", ["--effort", "low"])):
        assert bench._module_args(cmd) == (mod, args), cmd
    for cmd in ("caffeinate -m python script.py", "caffeinate -mi python script.py", f"python python -m {mod}",
                f"uv run python script.py --model python -m {mod}"):
        assert bench._module_args(cmd) == (None, []), cmd


def test_the_windows_launcher_py_is_key_checked(monkeypatch):
    """py -3.12 -m flexbench.claude_policy, the Windows launcher, ran with no key: every answer invalid."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for cmd in ("py -3.12 -m flexbench.claude_policy", "py.exe -V:3.12 -m flexbench.claude_policy --effort low"):
        assert bench.adapter_of(cmd)[0] == "flexbench.claude_policy"
        with pytest.raises(bench.ApiKeyError, match="ANTHROPIC_API_KEY is not set"):
            bench.check_commands({"m": cmd}, programs=False)
    bench.check_commands({"m": "py -3.12 -m flexbench.claude_policy --dry-run"}, programs=False)


def test_a_wrappers_own_m_value_is_not_read_as_a_module():
    """Before a python program word, --estimate named a wrapper's own -m value (2g, 0, -i) as the adapter."""
    for cmd in ("docker run --rm -i -m 2g img python agent.py", "caffeinate -m -i python agent.py",
                "numactl -m 0 python x.py", "docker run -m 2g -w /app/python img python agent.py"):
        assert bench._module_args(cmd) == (None, []) and bench.adapter_of(cmd)[0] is None, cmd
    assert bench._module_args("uv run -m flexbench.claude_policy --model python")[0] == "flexbench.claude_policy"


def test_a_python_in_a_folder_named_with_equals_or_colon_is_key_checked(monkeypatch):
    """A first word such as /opt/a=b/bin/python was taken for a NAME=value setting, so it ran with no key."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    for cmd in ("/opt/a=b/bin/python -m flexbench.claude_policy", "/Volumes/x:y/bin/python -Em flexbench.claude_policy",
                "'/Users/me/A:B tests/.venv/bin/python' -m flexbench.claude_policy"):
        with pytest.raises(bench.ApiKeyError, match="ANTHROPIC_API_KEY is not set"):
            bench.check_commands({"m": cmd}, programs=False)
    assert bench._module_args("/opt/a=b/bin/python agent.py -m flexbench.claude_policy") == (None, [])


# ----------------------------------------------------------------------------- numbers no float can hold

BIG = "1" + "0" * 400          # an int JSON allows; float() of it raises OverflowError


@pytest.mark.parametrize("uM", ["Infinity", "1e400", BIG], ids=["Infinity", "1e400", "an int of 401 digits"])
def test_a_concentration_no_float_can_hold_scores_as_wrong(tmp_path, cases8, fake, uM):
    """next_choice gave Infinity the credit of a new concentration, and an int too big for a float
    stopped the whole run with OverflowError."""
    c = next(c for c in cases8 if not c["hidden"]["is_fault"])
    say = ('{"call": "genuine", "suspect_wells": [], "exclude_wells": [], "rationale": "x", '
           '"next": {"type": "new_concentration", "final_uM": %s}}' % uM)
    rows = bench.run([c], models={"m": fake(say=say)}, rows_path=tmp_path / "rows.jsonl", log=[].append)
    (m,) = [r for r in rows if r["policy"] == "m"]
    assert m["decision"]["call"] == "genuine" and m["next_choice"] == 0.0
    ok = bench.run([c], models={"m": fake(say=say.replace(uM, "30.0"))})
    assert [r["next_choice"] for r in ok if r["policy"] == "m"] == [1.0]


def test_a_cost_or_latency_no_float_can_hold_never_stops_a_run(tmp_path, cases8, fake):
    """An int too big for a float in cost_usd, latency_s or a token count stopped the run (the cost
    cap and the progress line), the summary and the results page with OverflowError."""
    say = ('{"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}, '
           '"rationale": "x", "latency_s": %s, "cost_usd": %s, "input_tokens": %s, "output_tokens": 5}'
           % (BIG, BIG, BIG))
    cs, out = cases8[:2], tmp_path / "out"
    path = out / "bench" / "rows.jsonl"
    notes = []
    rows = bench.run(cs, models={"m": fake(say=say)}, rows_path=path, max_cost_usd=5.0, log=notes.append)
    assert any("m reported no cost_usd" in n for n in notes), notes
    rows = bench.run(cs, models={"m": fake(say=say)}, rows_path=path, resume=True, max_cost_usd=5.0, log=[].append)
    assert rows.resumed == 2
    s = bench.summarize(rows)["policies"]["m"]
    assert s["n"] == 2 and s["latency_median_s"] is None and s["cost_usd_total"] is None
    assert s["cost_usd_per_case"] is None and s["input_tokens_total"] is None and s["output_tokens_total"] == 10
    bench.save(out / "bench", cs, rows, bench.summarize(rows))
    page, shown = bench_report.write(out)
    assert page.is_file() and shown["policies"]["m"]["n"] == 2


def test_a_vanishing_concentration_scores_as_no_response():
    """final_uM 1e-300 passes every check, then (ec50 / c) ** h passed a float: OverflowError stopped
    the whole run, and a resume asked the same paid call again."""
    assert pharm.hill(1e-300, 1.0, 2.0) == 0.0 and pharm.hill(1e300, 1.0, -2.0) == 0.0
    d = {"call": "genuine", "suspect_wells": [], "exclude_wells": [], "rationale": "x",
         "next": {"type": "new_concentration", "final_uM": 1e-300}}
    for c in bench.make_cases(["ip1", "camp_gs"], [101]):
        assert 0.0 <= score_mod.score(c, d)["next_choice"] <= 1.0


def test_totals_past_a_float_keep_summary_json_strict(tmp_path, cases8, fake):
    """2 costs or latencies near the largest float added up to inf, and summary.json held Infinity,
    which JSON.parse and jq refuse."""
    say = ('{"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}, '
           '"rationale": "x", "latency_s": 1e308, "cost_usd": 1e308, "input_tokens": 1e308, "output_tokens": 5}')
    cs, out = cases8[:2], tmp_path / "out"
    rows = bench.run(cs, models={"m": fake(say=say)}, rows_path=out / "bench" / "rows.jsonl", log=[].append)
    s = bench.summarize(rows)
    m = s["policies"]["m"]
    assert m["cost_usd_total"] is None and m["latency_median_s"] is None and m["cost_usd_per_case"] is None
    assert m["input_tokens_total"] is None and m["output_tokens_total"] == 10
    bench.save(out / "bench", cs, rows, s)

    def strict(name):
        raise AssertionError(f"{name} in summary.json")
    json.loads((out / "bench" / "summary.json").read_text(), parse_constant=strict)


def test_a_sum_of_big_ints_and_a_float_never_stops_the_summary():
    """Ints a float can each hold add up exactly past what a float holds, and adding a float to that
    sum raised OverflowError: the summary stopped."""
    big = 10 ** 308
    rows = [_srow("m", i, 0, 0.5, 1.0, cost=c, tin=c, tout=5) for i, c in enumerate((big, big, 0.5))]
    m = bench.summarize(rows)["policies"]["m"]
    assert m["cost_usd_total"] is None and m["cost_usd_per_case"] is None and m["input_tokens_total"] is None
    assert m["output_tokens_total"] == 15 and m["n"] == 3


def test_a_model_name_or_cap_no_float_can_hold_keeps_summary_json_strict(tmp_path, cases8, fake):
    """A model that named itself 1e999 put Infinity into summary.json as its version, and --max-cost inf
    was taken as a cap."""
    say = ('{"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}, '
           '"rationale": "x", "model": 1e999}')
    cs, out = cases8[:2], tmp_path / "out"
    rows = bench.run(cs, models={"m": fake(say=say)}, rows_path=out / "bench" / "rows.jsonl", log=[].append)
    m = [r for r in rows if r["policy"] == "m"]
    assert {r["version"] for r in m} == {r["model_served"] for r in m} == {"inf"}
    bench.save(out / "bench", cs, rows, bench.summarize(rows))

    def strict(name):
        raise AssertionError(f"{name} in summary.json")
    json.loads((out / "bench" / "summary.json").read_text(), parse_constant=strict)
    for cap in ("inf", "-inf", "nan", "-1"):
        with pytest.raises(ValueError, match="max_cost_usd must be a dollar amount"):
            bench.run(cs, models={"m": fake()}, max_cost_usd=float(cap))
    for cap in ("inf", "nan", "-1"):
        with pytest.raises(SystemExit, match="--max-cost must be a dollar amount"):
            main(["bench", "--assays", "barr", "--seeds", "101", "--out", str(tmp_path / "cap"), "--max-cost", cap,
                  "--model", f"m={fake()}"])
    assert not (tmp_path / "cap").exists()


@pytest.mark.parametrize("named", ["null", "false", "true", '["a"]', '{"x": 1}'])
def test_a_model_named_by_no_string_has_no_name(tmp_path, cases8, fake, named):
    """str() of every name that is not a string made such a name the version "None", "False" or "['a']"
    on rows, in summary.json and on both pages."""
    say = ('{"call": "genuine", "suspect_wells": [], "exclude_wells": [], "next": {"type": "none"}, '
           f'"rationale": "x", "model": {named}}}')
    rows = bench.run(cases8[:1], models={"m": fake(say=say)}, rows_path=tmp_path / "rows.jsonl", log=[].append)
    (m,) = [r for r in rows if r["policy"] == "m"]
    assert m["version"] is None and m["model_served"] is None
    summ = bench.summarize(rows)
    assert summ["policies"]["m"]["version"] is None and summ["policies"]["m"]["versions_served"] == []
    assert bench_report.served([m]) == "-"
    page = milestone_report._bench({"summary": summ, "assays": ["barr"], "seeds": [101], "labels": {}})
    assert "<td>m</td><td>-</td>" in page and "None" not in page and "False" not in page
    # a number stays a name, as text
    assert bench._name(5) == "5" and bench._name(float("inf")) == "inf" and bench._name("") == ""


def test_save_replaces_scores_and_summary_whole(tmp_path, cases8, monkeypatch):
    """save() rewrote scores.jsonl in place, so bench_report reading as a run ended could see it cut or
    empty ('holds no scored rows')."""
    rows = bench.run(cases8[:2])
    out, summ, names = tmp_path / "bench", bench.summarize(rows), ("scores.jsonl", "summary.json")
    bench.save(out, cases8[:2], rows, summ)
    before = {n: (out / n).stat().st_ino for n in names}
    bench.save(out, cases8[:2], rows, summ)
    assert all((out / n).stat().st_ino != before[n] for n in names)     # a new file each time, never cut
    assert len((out / "scores.jsonl").read_text().splitlines()) == len(rows)
    assert json.loads((out / "summary.json").read_text()) == json.loads(json.dumps(summ))
    assert not list(out.glob("*.tmp"))

    def refused(src, dst):          # Windows, while a reader holds the file open
        raise PermissionError(errno.EACCES, "Access is denied")

    monkeypatch.setattr(bench.os, "replace", refused)
    monkeypatch.setattr(bench.time, "sleep", lambda s: None)
    bench.save(out, cases8[:2], rows[:3], summ)
    assert len((out / "scores.jsonl").read_text().splitlines()) == 3 and not list(out.glob("*.tmp"))



def test_a_failed_save_leaves_no_temporary_file(tmp_path, cases8, monkeypatch):
    """A save that failed left scores.jsonl.tmp behind."""
    rows, out = bench.run(cases8[:1]), tmp_path / "bench"

    def broken(src, dst):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(bench.os, "replace", broken)
    with pytest.raises(OSError, match="Input/output error"):
        bench.save(out, cases8[:1], rows)
    assert not list(out.glob("*.tmp"))


def test_two_saves_at_once_do_not_trip_on_each_other(tmp_path):
    """Both writers used scores.jsonl.tmp, so one moved the other's file away (FileNotFoundError)."""
    path, errors, texts = tmp_path / "scores.jsonl", [], ("a\n" * 500, "b\n" * 500)

    def writer(text):
        try:
            for _ in range(200):
                bench._write_whole(path, text)
        except Exception as e:     # noqa: BLE001 - any error is the failure
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(t,)) for t in texts]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and path.read_text() in texts and not list(tmp_path.glob("*.tmp"))


# ----------------------------------------------------------------------------- the milestone's own folder

def test_milestone_leaves_a_bench_run_folder_alone(tmp_path):
    """milestone used to rewrite OUT/bench/scores.jsonl, packets/ and answers/ beside a paid run's rows."""
    out = tmp_path / "out"
    (out / "bench").mkdir(parents=True)
    paid = {"rows.jsonl": '{"paid": 1}\n', "scores.jsonl": '{"paid": 2}\n', "summary.json": '{"paid": 3}\n'}
    for name, text in paid.items():
        (out / "bench" / name).write_text(text)
    assert main(["milestone", "--no-ot-sim", "--sweep", "0", "--bench-seeds", "102", "--out", str(out)]) == 0
    assert sorted(p.name for p in (out / "bench").iterdir()) == sorted(paid)
    assert {name: (out / "bench" / name).read_text() for name in paid} == paid
    mine = out / "milestone_bench"
    assert len((mine / "scores.jsonl").read_text().splitlines()) == 8 * len(bench.BUILTIN)
    assert _files(mine / "packets") == _files(mine / "answers") == 8
    assert (out / "report.html").is_file()
