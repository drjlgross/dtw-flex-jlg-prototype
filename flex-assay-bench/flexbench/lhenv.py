"""Liquid-handling environment for learning liquid classes in the twin. SIMULATED; model ASSUMED.

An episode is one instrument and liquid (a Theta drawn from the priors) and one task, run for
plates_per_episode plates. Each step the policy proposes a residual on top of my expert liquid
class (lhmodel.EXPERT) in normalised units; the residual becomes a liquid class, envelope.guard clamps it
into my limits (plain code, never learned), the twin runs the plate, and the reward is
lhmodel.score's reward in [0, 1]. The next observation carries what a person sees on the plate reader:
per-column and per-channel mean errors and the CV.

Level 3 is an environment whose dynamics come from a twin within tolerance (level 2c).
This one is built; its twin is not yet within tolerance (no real plate has been fitted), so every number
it produces is SIMULATED on an ASSUMED model.

Task sets: DEV_TASKS for training and HIDDEN_TASKS for evaluation only (never used in training), each with
fixed episode seeds (DEV_SEEDS, HIDDEN_SEEDS). HIDDEN_TASKS[0] is my dye plate: 11-point
2-fold dilution in 8 replicate rows with a water column, 100 uL per well.
"""
from __future__ import annotations

import math

import numpy as np

from . import envelope
from . import lhmodel as M

LABEL = M.LABEL
STATUS = "environment built, twin not yet within tolerance"

# residual units: one unit of action moves each field this much from the expert
ACTION_FIELDS = M.FIELDS
STEP = {"asp_z_mm": 1.0, "disp_z_mm": 2.0, "asp_flow_ul_s": 1.5, "disp_flow_ul_s": 1.5, "blowout_frac": 0.1,
        "prewet_cycles": 1.5, "mix_cycles": 3.0, "mix_frac": 0.3, "delay_s": 1.0, "touch_tip": 1.0,
        "air_gap_ul": 10.0}
LOG2_FIELDS = ("asp_flow_ul_s", "disp_flow_ul_s")       # flows move in doublings: x 2^(1.5 a)
ACTION_DIM = len(ACTION_FIELDS)
ACTION_LIMIT = 1.0

DEV_TASKS = (
    M.Task("uniform", "water", 50.0, "plate96"),
    M.Task("uniform", "water", 200.0, "plate96"),
    M.Task("uniform", "dye", 100.0, "plate96", base_ul=100.0),
    M.Task("uniform", "dmso", 20.0, "plate96"),
    M.Task("uniform", "dmso", 50.0, "plate96"),
    M.Task("uniform", "viscous", 30.0, "plate96"),
    M.Task("uniform", "viscous", 100.0, "plate96"),
    M.Task("uniform", "cells", 50.0, "plate96"),
    M.Task("uniform", "cells", 150.0, "plate96"),
    M.Task("uniform", "water", 300.0, "deep96"),
    M.Task("uniform", "viscous", 400.0, "deep96"),
    M.Task("uniform", "dmso", 200.0, "deep96", base_ul=200.0),
    M.Task("dilution", "water", 100.0, "plate96", fold=2.0, points=8),
    M.Task("dilution", "dmso", 100.0, "plate96", fold=3.0, points=8),
    M.Task("dilution", "viscous", 150.0, "plate96", fold=2.0, points=6),
    M.Task("dilution", "dye", 120.0, "plate96", fold=4.0, points=6),
    M.Task("dilution", "water", 300.0, "deep96", fold=2.0, points=11),
    M.Task("dilution", "dmso", 400.0, "deep96", fold=2.0, points=11),
)
HIDDEN_TASKS = (
    M.Task("dilution", "dye", 100.0, "plate96", fold=2.0, points=11, name="dye plate: 11-point 2-fold, 100 uL"),
    M.Task("uniform", "dye", 100.0, "plate96"),
    M.Task("uniform", "dmso", 30.0, "plate96"),
    M.Task("uniform", "cells", 100.0, "plate96"),
    M.Task("uniform", "water", 600.0, "deep96"),
    M.Task("dilution", "viscous", 120.0, "plate96", fold=2.0, points=8),
    M.Task("dilution", "water", 500.0, "deep96", fold=2.0, points=11),
)
DEV_SEEDS = tuple(range(1000, 1400))           # training draws episodes from these
VALID_SEEDS = tuple(range(2000, 2024))         # model selection during training (dev tasks)
HIDDEN_SEEDS = tuple(range(9001, 9009))        # evaluation only, with HIDDEN_TASKS

LIQ = tuple(M.LIQUIDS)
TASK_FEATURES = ("dilution", *[f"liquid_{x}" for x in LIQ], "deep96", "log2_volume_100", "base_fraction",
                 "log2_fold_minus_1", "points_minus_8_over_4")
N_TASK = len(TASK_FEATURES)
OBS = {"task": slice(0, N_TASK), "has_prev": N_TASK, "columns": slice(N_TASK + 1, N_TASK + 13),
       "channels": slice(N_TASK + 13, N_TASK + 21), "cv": N_TASK + 21, "bias": N_TASK + 22}
OBS_DIM = N_TASK + 23


def task_features(task: M.Task) -> np.ndarray:
    f = np.zeros(N_TASK)
    f[0] = 1.0 if task.kind == "dilution" else 0.0
    f[1 + LIQ.index(task.liquid)] = 1.0
    f[1 + len(LIQ)] = 1.0 if task.plate == "deep96" else 0.0
    i = 2 + len(LIQ)
    f[i] = math.log2(M.main_volume(task) / 100.0)
    f[i + 1] = task.base_ul / task.well_ul if task.kind == "uniform" else 0.0
    f[i + 2] = math.log2(task.fold) - 1.0 if task.kind == "dilution" else 0.0
    f[i + 3] = (task.points - 8) / 4.0 if task.kind == "dilution" else 0.0
    return f


def observation(task: M.Task, summary: dict | None) -> np.ndarray:
    """Task features, then the previous plate as read: has_prev, 12 column means and 8 channel means of
    the relative error, the CV and the bias (fractions). Zeros before the first plate."""
    o = np.zeros(OBS_DIM)
    o[OBS["task"]] = task_features(task)
    if summary is not None:
        o[OBS["has_prev"]] = 1.0
        o[OBS["columns"]] = np.clip(summary["column_mean"], -1.0, 3.0)
        o[OBS["channels"]] = np.clip(summary["channel_mean"], -1.0, 3.0)
        o[OBS["cv"]] = min(summary["cv"], 1.0)
        o[OBS["bias"]] = float(np.clip(summary["bias"], -1.0, 3.0))
    return o


def apply_residual(task: M.Task, action, base: M.LiquidClass | None = None) -> M.LiquidClass:
    """The liquid class for a residual action (unguarded): expert + STEP * action, flows in doublings."""
    a = np.clip(np.asarray(action, dtype=float).reshape(ACTION_DIM), -ACTION_LIMIT, ACTION_LIMIT)
    a = np.where(np.isfinite(a), a, 0.0)
    e = base or M.EXPERT(task)
    v = {}
    for k, f in enumerate(ACTION_FIELDS):
        x = getattr(e, f)
        if f in LOG2_FIELDS:
            v[f] = float(x) * 2.0 ** (STEP[f] * a[k])
        elif f == "touch_tip":
            v[f] = bool(x) if abs(a[k]) < 0.5 else bool(a[k] >= 0.5)
        elif f in ("prewet_cycles", "mix_cycles"):
            v[f] = int(round(float(x) + STEP[f] * a[k]))
        else:
            v[f] = float(x) + STEP[f] * a[k]
    return M.LiquidClass(**v)


def residual_of(task: M.Task, lc: M.LiquidClass) -> np.ndarray:
    """The residual action closest to a liquid class (the inverse of apply_residual, clipped)."""
    e = M.EXPERT(task)
    a = np.zeros(ACTION_DIM)
    for k, f in enumerate(ACTION_FIELDS):
        x, x0 = getattr(lc, f), getattr(e, f)
        if f in LOG2_FIELDS:
            a[k] = math.log2(max(float(x), 1e-6) / float(x0)) / STEP[f]
        elif f == "touch_tip":
            a[k] = 0.0 if bool(x) == bool(x0) else (1.0 if x else -1.0)
        else:
            a[k] = (float(x) - float(x0)) / STEP[f]
    return np.clip(a, -ACTION_LIMIT, ACTION_LIMIT)


class LiquidHandlingEnv:
    """reset(seed=None, task=None) -> obs; step(action) -> (obs, reward, done, info).

    action: a residual vector of ACTION_DIM in [-1, 1] (on top of EXPERT(task)) or a LiquidClass; either way
    it passes through envelope.guard. Common random numbers: an episode seed fixes the task (when not
    given), Theta and every plate's noise, so two policies run on the same seeds are paired."""

    label = LABEL
    status = STATUS

    def __init__(self, tasks=DEV_TASKS, theta_sampler=M.Theta.sample, plates_per_episode: int = 4, seed: int = 0):
        self.tasks = tuple(t.validate() for t in tasks)
        self.theta_sampler = theta_sampler
        self.plates_per_episode = int(plates_per_episode)
        self.rng = np.random.default_rng(seed)
        self.task: M.Task | None = None
        self.theta: M.Theta | None = None
        self.k = 0
        self._expert: dict = {}

    def expert(self, task: M.Task | None = None) -> M.LiquidClass:
        t = task or self.task
        if t not in self._expert:
            self._expert[t] = M.EXPERT(t)
        return self._expert[t]

    def reset(self, seed: int | None = None, task: M.Task | None = None) -> np.ndarray:
        if seed is None:
            seed = int(self.rng.integers(0, 2 ** 31 - 1))
        self.episode_seed = int(seed)
        rng = np.random.default_rng([self.episode_seed, 7])
        pick = int(rng.integers(len(self.tasks)))
        self.task = (task or self.tasks[pick]).validate()
        self.theta = self.theta_sampler(rng)
        self.plate_seeds = [int(x) for x in rng.integers(0, 2 ** 31 - 1, self.plates_per_episode)]
        self.k = 0
        self.last = None
        return observation(self.task, None)

    def liquid_class(self, action) -> tuple[M.LiquidClass, list[dict]]:
        """The guarded liquid class an action stands for in the current task."""
        if isinstance(action, M.LiquidClass):
            raw = action
        else:
            raw = apply_residual(self.task, action, self.expert())
        return envelope.guard(raw, self.task)

    def step(self, action):
        if self.task is None or self.k >= self.plates_per_episode:
            raise RuntimeError("call reset() first")
        lc, viol = self.liquid_class(action)
        plate = M.run_plate(self.task, lc, self.theta, seed=self.plate_seeds[self.k])
        sc = M.score(self.task, plate)
        summ = M.summary(self.task, plate, sc)
        self.k += 1
        self.last = plate
        done = self.k >= self.plates_per_episode
        info = {"label": LABEL, "status": STATUS, "task": self.task.label(), "plate": self.k, "lc": lc.to_dict(),
                "violations": viol, "score": sc}
        return observation(self.task, summ), float(sc["reward"]), done, info

    def run_episode(self, policy, seed: int, task: M.Task | None = None) -> dict:
        """Run one episode with policy.act(obs, env); returns the mean reward and per-plate details."""
        obs = self.reset(seed=seed, task=task)
        rewards, infos = [], []
        done = False
        while not done:
            obs, r, done, info = self.step(policy.act(obs, self))
            rewards.append(r)
            infos.append(info)
        return {"seed": seed, "task": self.task.label(), "return": float(np.mean(rewards)), "rewards": rewards,
                "infos": infos}
