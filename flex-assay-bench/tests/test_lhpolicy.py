"""Residual policy, baselines, training, paired evaluation and the proposal sheet. SIMULATED."""
from __future__ import annotations

import csv
import json

import numpy as np
import pytest

from flexbench import envelope
from flexbench import lhenv as E
from flexbench import lhmodel as M
from flexbench import lhpolicy as P


def test_zero_policy_is_the_expert():
    env = E.LiquidHandlingEnv(seed=0)
    a = env.run_episode(P.ResidualPolicy(), 7)
    b = env.run_episode(P.expert(), 7)
    assert a["rewards"] == b["rewards"]


def test_save_load_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    pol = P.ResidualPolicy(rng.normal(size=(E.ACTION_DIM, P.N_FEAT)), {"note": "test"})
    path = pol.save(tmp_path / "p.json")
    d = json.loads(path.read_text())
    assert d["label"] == "SIMULATED" and d["author"] == "Di Hu"
    back = P.load(path)
    assert np.allclose(back.W, pol.W, atol=1e-6)
    obs = E.observation(E.DEV_TASKS[3], None)
    assert np.allclose(back.act(obs), pol.act(obs), atol=1e-5)


def test_short_training_runs_and_never_does_worse_than_expert_on_validation():
    env = E.LiquidHandlingEnv(seed=0)
    pol = P.train_cem(env, iterations=2, population=6, seed=1, batch=3, valid_seeds=E.VALID_SEEDS[:4])
    assert pol.meta["valid_mean_return"] >= pol.meta["valid_expert_return"]
    assert pol.meta["label"] == "SIMULATED"


def test_compare_reports_paired_intervals():
    env = E.LiquidHandlingEnv(E.HIDDEN_TASKS)
    res = P.compare(env, {"naive": P.naive()}, E.HIDDEN_SEEDS[:2], E.HIDDEN_TASKS[:2])
    assert res["label"] == "SIMULATED" and res["n_episodes"] == 4
    d = res["policies"]["naive"]["diff_vs_expert"]
    assert d["lo"] <= d["mean"] <= d["hi"]
    assert res["policies"]["expert"]["diff_vs_expert"]["mean"] == 0.0
    single = P.evaluate(env, P.naive(), E.HIDDEN_SEEDS[:2], E.HIDDEN_TASKS[:2])
    assert single["diff_vs_expert"] == d


def test_oracle_is_at_least_the_expert_on_its_search_plates():
    env = E.LiquidHandlingEnv(E.HIDDEN_TASKS)
    env.reset(seed=1, task=E.HIDDEN_TASKS[1])
    orc = P.oracle(iterations=2, population=6, plates=2)
    a = orc.search(env, env.task, env.theta)
    assert a.shape == (E.ACTION_DIM,)
    seeds = [int(x) for x in np.random.default_rng([0, 11]).integers(0, 2 ** 31 - 1, 2)]
    v = orc._value(env, env.task, env.theta, a, seeds)
    v0 = orc._value(env, env.task, env.theta, np.zeros(E.ACTION_DIM), seeds)
    assert v >= v0


def test_trained_policy_file_loads_and_acts_inside_the_envelope():
    if not P.TRAINED_PATH.exists():
        pytest.skip("no trained policy committed")
    pol = P.load()
    assert pol.meta["label"] == "SIMULATED"
    env = E.LiquidHandlingEnv(E.HIDDEN_TASKS)
    for t in E.HIDDEN_TASKS:
        obs = env.reset(seed=0, task=t)
        lc, _ = env.liquid_class(pol.act(obs, env))
        assert envelope.check(lc, t) == []


def test_propose_writes_a_sheet_inside_the_envelope(tmp_path):
    sheet = P.propose(P.ResidualPolicy(np.full((E.ACTION_DIM, P.N_FEAT), 0.05)), [E.HIDDEN_TASKS[0]], tmp_path)
    assert sheet["label"] == "SIMULATED" and sheet["inside_envelope"]
    assert [p["settings"] for p in sheet["plates"]] == ["expert", "policy"]
    for p in sheet["plates"]:
        t = E.HIDDEN_TASKS[0]
        assert envelope.check(M.LiquidClass.from_dict(p["lc"]), t) == []
        assert p["twin_prediction"]["label"] == "SIMULATED"
    with open(tmp_path / "proposal.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * len(M.FIELDS)
    assert json.loads((tmp_path / "proposal.json").read_text())["plates"][1]["settings"] == "policy"


def test_measured_summary_normalises_the_reading():
    t = E.HIDDEN_TASKS[0]
    p = M.run_plate(t, M.EXPERT(t), seed=2)
    vals = {w: 3.0 * v + 0.2 for w, v in p.well_values("signal").items()}     # another reader's gain
    s = P.measured_summary(t, vals)
    assert s["bias"] == 0.0 and 0 < s["cv"] < 0.2
    assert np.all(np.abs(s["column_mean"]) < 0.3)


def test_cli_propose(tmp_path, capsys):
    rc = P.main(["propose", "--policy", str(tmp_path / "missing.json"), "--out", str(tmp_path / "prop")])
    assert rc == 0
    assert (tmp_path / "prop" / "proposal.csv").exists()
    assert "Nothing was sent to a robot" in capsys.readouterr().out
