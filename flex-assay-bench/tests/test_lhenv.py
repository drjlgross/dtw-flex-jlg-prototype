"""Liquid-handling environment: residual actions, the guard, observations, paired episodes. SIMULATED."""
from __future__ import annotations

import numpy as np
import pytest

from flexbench import lhenv as E
from flexbench import lhmodel as M


def test_task_sets_are_disjoint_and_valid():
    dev = {t.label() for t in E.DEV_TASKS}
    hidden = {t.label() for t in E.HIDDEN_TASKS}
    assert not dev & hidden
    assert not set(E.DEV_SEEDS) & set(E.HIDDEN_SEEDS) and not set(E.VALID_SEEDS) & set(E.HIDDEN_SEEDS)
    for t in E.DEV_TASKS + E.HIDDEN_TASKS:
        M.plan_strokes(t, M.EXPERT(t))          # validates and fits the reservoir
    owner = E.HIDDEN_TASKS[0]
    assert (owner.kind, owner.liquid, owner.volume_ul, owner.fold, owner.points) == ("dilution", "dye", 100.0, 2.0, 11)


def test_zero_residual_is_the_expert_and_inverse_round_trips():
    for t in E.DEV_TASKS:
        assert E.apply_residual(t, np.zeros(E.ACTION_DIM)) == M.EXPERT(t)
    t = E.DEV_TASKS[0]
    a = np.array([0.3, -0.5, 0.4, -0.2, 0.5, 0.0, 0.0, 0.2, 0.6, 0.0, 0.3])
    back = E.residual_of(t, E.apply_residual(t, a))
    assert np.allclose(back, a, atol=1e-6)


def test_step_runs_the_guarded_class_and_labels_everything():
    env = E.LiquidHandlingEnv(seed=0)
    obs = env.reset(seed=5)
    assert obs.shape == (E.OBS_DIM,) and obs[E.OBS["has_prev"]] == 0.0
    obs, r, done, info = env.step(np.full(E.ACTION_DIM, 1.0))
    assert 0.0 <= r <= 1.0 and not done
    assert info["label"] == "SIMULATED" and info["status"] == "environment built, twin not yet within tolerance"
    assert obs[E.OBS["has_prev"]] == 1.0
    from flexbench import envelope
    lc = M.LiquidClass.from_dict(info["lc"])
    assert envelope.check(lc, env.task) == []
    for _ in range(env.plates_per_episode - 1):
        obs, r, done, info = env.step(np.zeros(E.ACTION_DIM))
    assert done
    with pytest.raises(RuntimeError):
        env.step(np.zeros(E.ACTION_DIM))


def test_same_seed_same_episode():
    env = E.LiquidHandlingEnv(seed=0)

    class Zero:
        def act(self, obs, env):
            return np.zeros(E.ACTION_DIM)

    a = env.run_episode(Zero(), 42)
    b = env.run_episode(Zero(), 42)
    assert a["rewards"] == b["rewards"] and a["task"] == b["task"]
    c = env.run_episode(Zero(), 42, task=E.DEV_TASKS[0])
    assert c["task"] == E.DEV_TASKS[0].label()


def test_observation_reports_the_previous_plate():
    t = E.DEV_TASKS[0]
    p = M.run_plate(t, M.EXPERT(t), seed=1)
    o = E.observation(t, M.summary(t, p))
    assert o[E.OBS["cv"]] > 0
    assert np.count_nonzero(o[E.OBS["columns"]]) == t.cols
