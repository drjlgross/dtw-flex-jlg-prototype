"""Track O of the agent benchmark (flexbench.offline_track): the SIMULATED BANK, the session rules an agent works
under, the held-out scoring and the baselines."""
from __future__ import annotations

import functools
import json
import sys

import numpy as np
import pytest

from flexbench import lhmodel as M
from flexbench import offline_track as O


@pytest.fixture(scope="module")
def bank():
    return O.Bank()


@pytest.fixture
def fast(monkeypatch):
    """Scoring with a short bootstrap (the full one is 2000 resamples)."""
    monkeypatch.setattr(O, "score_theta", functools.partial(O.score_theta, n_boot=200))


def test_catalog_hides_the_truth_and_the_held_out_runs(bank):
    cat = O.Session(bank).catalog()
    text = json.dumps(cat)
    assert cat["label"] == "SIMULATED BANK" and cat["budget"] == O.BUDGET
    assert len(cat["drawable"]) == 16 and len(cat["scored"]) == 8
    assert {c["id"].split("/")[1] for c in cat["scored"]} == set(O.HELD_OUT)
    assert all(c["id"].endswith("/expert") is False for c in cat["scored"])
    assert set(cat) == {"label", "budget", "submissions", "sessions", "repeats_per_session", "drawable", "scored",
                        "prior", "dims"}
    assert all(set(c) <= {"id", "task", "setting", "liquid_class", "held_out"} for c in cat["drawable"] + cat["scored"])
    assert json.dumps(bank.truth.to_dict()) not in text and str(O.TRUTH_SEED) not in text
    assert cat["prior"] == M.Theta.prior().to_dict()


def test_session_rules(bank):
    s = O.Session(bank, budget=2)
    held = next(c for c in bank.conditions.values() if c.held_out)
    with pytest.raises(ValueError, match="not a drawable"):
        s.draw(held.id, "s1")
    with pytest.raises(ValueError, match="no session"):
        s.draw("uniform-dye-100/expert", "s9")
    a = s.draw("uniform-dye-100/expert", "s1")
    b = s.draw("uniform-dye-100/expert", "s1")
    assert (a["repeat"], b["repeat"]) == (0, 1) and a["reading"] != b["reading"]
    assert a["label"] == "SIMULATED BANK" and len(a["reading"]) == 96
    with pytest.raises(ValueError, match="budget"):
        s.draw("uniform-dye-100/expert", "s2")
    with pytest.raises(ValueError, match="time_scale"):
        s.submit(M.Theta.prior(), 3.0)


def test_repeats_run_out(bank):
    s = O.Session(bank)
    for _ in range(O.REPEATS):
        s.draw("uniform-water-50/slow", "s2")
    with pytest.raises(ValueError, match="all drawn"):
        s.draw("uniform-water-50/slow", "s2")


def test_bank_is_fixed_and_sessions_differ(bank):
    th = [O.session_theta(bank.truth, i) for i in range(3)]
    assert th[0].k_flow != th[1].k_flow and th[0].evap_ul_min != th[2].evap_ul_min
    again = O.truth()
    assert again.to_dict() == bank.truth.to_dict()
    x = bank.run_dims("uniform-dye-100/dispense_high", "s1", 0)
    assert set(x) >= set(O.DIMS) and all(np.isfinite(x[d]) for d in O.DIMS)
    runs = bank.held_out_runs()
    assert len(runs) == 8 * 3 * O.REPEATS and {r["day"] for r in runs} == {1, 8, 15}


def test_truth_beats_the_prior_on_held_out_runs(bank, fast):
    prior = O.score_theta(bank, M.Theta.prior())
    oracle = O.Session(bank)
    O.baseline_oracle(oracle)
    best = oracle.final()["result"]
    assert prior["label"].startswith("SIMULATED BANK") and "MEASURED" not in prior["label"]
    assert 0.0 <= prior["summary"] < best["summary"] <= 1.0
    assert set(best["dims"]) == set(O.DIMS)


def test_submissions_are_capped(bank, fast):
    s = O.Session(bank, submissions=1)
    s.submit(M.Theta.prior().to_dict())
    with pytest.raises(ValueError, match="submissions"):
        s.submit(M.Theta.prior())


def test_command_agent(bank, fast, tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "task = json.loads(sys.stdin.readline())\n"
        "c = task['drawable'][0]['id']\n"
        "print(json.dumps({'type': 'draw', 'condition': c, 'session': 's1'}), flush=True)\n"
        "d = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'type': 'draw', 'condition': task['scored'][0]['id'], 'session': 's1'}), flush=True)\n"
        "e = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'type': 'submit', 'theta': task['prior'], 'time_scale': 1.0}), flush=True)\n"
        "r = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'type': 'done'}), flush=True)\n")
    s = O.Session(bank)
    fin = O.run_command_agent(s, f"{sys.executable} {script}")
    assert len(s.draws) == 1 and len(s.submissions) == 1
    assert fin["result"]["summary"] == O.score_theta(bank, M.Theta.prior())["summary"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_least_squares_uses_the_budget(bank, fast):
    s = O.Session(bank, budget=3)
    O.baseline_ls_random(s)
    assert len(s.draws) == 3 and len(s.submissions) == 1
    assert all(not bank.conditions[d["condition"]].held_out for d in s.draws)
    assert 0.5 <= s.final()["time_scale"] <= 2.0


@pytest.mark.slow
def test_baselines_order(tmp_path):
    res = O.run(out=tmp_path, quiet=True)
    by = {r["agent"]: r["summary"] for r in res["agents"]}
    assert by["no_revision"] < by["ls_active"] < by["oracle"]
    assert by["no_revision"] < by["ls_random"] < by["oracle"]
    assert json.loads((tmp_path / "offline" / "results.json").read_text())["label"] == "SIMULATED BANK"
