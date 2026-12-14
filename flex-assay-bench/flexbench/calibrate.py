"""Fit the twin's parameters (lhmodel.Theta) to measured plates: the step from ASSUMED to fitted.

fit(observations, prior) -> (theta_hat, intervals)
- location parameters (channel biases, flow, height, dispense, blowout, mixing, carryover, evaporation):
  maximum a posteriori by weighted least squares (scipy.optimize.least_squares) on each parameter's
  unconstrained scale, the priors as extra residuals; each well weighted by the spread the model predicts
  for it (noisy simulations);
- the reader's gain is a nuisance parameter shared by all plates of one fit (one reader, one tracer):
  absolute volume is not identified by a reading alone, only differences between wells, rows and plates;
  the blank is the plate's blank column when it has one;
- noise terms (pipetting CV and readout noise) by moment matching: one scale on all of them;
- identifiability first: a parameter is fitted only when the plates shrink its prior spread by at least
  30 percent (Fisher information at the prior, the gain marginalised); the rest stay at the prior and say so;
- intervals: parametric bootstrap (refit simulated plates drawn from the fitted model), or the Laplace
  approximation when n_boot=0.

The first real plate this is meant for is my dye plate: an 11-point 2-fold dilution in 8
replicate rows with a water column, exactly as protocols/dye_96_p1000.py runs it (dye_run() describes
those settings to the twin). read_plate(path) reads its CSV with ingest.read_plate_csv. Fitted values
are only as good as the plates: a single dilution plate identifies the row pattern and the readout noise,
not the absolute volume (that needs a gravimetric check) and not the mixing efficiency when mixing is
already complete.
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
from dataclasses import dataclass

import numpy as np

from . import lhmodel as M

LABEL = M.LABEL
LOCATION = tuple(n for n in M.NAMES if not n.startswith(("cv_", "read_")))
NOISE = ("cv_t50", "cv_t200", "cv_t1000", "read_cv", "read_sd")
GAIN_PRIOR_SD = 1.0          # log scale: the reader's gain is unknown to a factor of about 2.7
IDENTIFIED = 0.7             # fitted when the plates shrink the prior sd by at least 30 percent


@dataclass
class Observation:
    """One read plate: the task and settings it was run with, and well -> reading."""
    task: M.Task
    lc: M.LiquidClass
    values: dict
    steps: dict | None = None
    name: str = ""

    def grid(self) -> np.ndarray:
        g = np.full((M.ROWS, M.COLS), np.nan)
        for w, v in self.values.items():
            w = w.strip().upper()
            r, c = "ABCDEFGH".index(w[0]), int(w[1:]) - 1
            if 0 <= c < M.COLS and v is not None and math.isfinite(float(v)):
                g[r, c] = float(v)
        return g

    def blank(self) -> float:
        """The plate's own blank (median of column 12 for a dilution), else the model's BLANK."""
        if self.task.kind == "dilution":
            col = self.grid()[:, M.COLS - 1]
            if np.isfinite(col).sum() >= 3:
                return float(np.nanmedian(col))
        return M.BLANK


def dye_run() -> tuple[M.Task, M.LiquidClass, dict]:
    """My dye plate as protocols/dye_96_p1000.py runs it, from design.build: water into columns
    1-11 and 12 by contact, the dye stock into column 11's water and mixed, ten 2-fold carries with fresh
    tips, the last carry's extra to the waste trough. Flows are labware.FLOW for the 200 uL tips (the plan
    leaves flow unset), push-out is design._push_out. Returns (task, main class, per-step classes)."""
    from . import labware as L
    from .design import Config, build
    plan = build(Config(assay="dye", dye_layout="plate"))
    groups = [op for op in plan["ops"] if op["op"] == "group"]

    def first(step):
        return next(g for g in groups if g["step"] == step)

    def lc_of(tr, tips, mix_well):
        fl = L.FLOW[tr["flow"] or tips]
        mix = tr.get("mix_after")
        return M.LiquidClass(asp_z_mm=float(tr["asp_z"]), disp_z_mm=float(tr["disp_z"]),
                             asp_flow_ul_s=float(fl["aspirate"]), disp_flow_ul_s=float(fl["dispense"]),
                             blowout_frac=round(float(tr["push_out"]) / float(tr["vol"]), 4), prewet_cycles=0,
                             mix_cycles=int(mix[0]) if mix else 0,
                             mix_frac=round(float(mix[1]) / mix_well, 4) if mix else 0.6,
                             delay_s=0.0, touch_tip=False, air_gap_ul=0.0)

    dil, prep, ser = first("diluent"), first("compound_prep"), first("serial_dilution")
    D = float(dil["transfers"][0]["vol"])
    carry = ser["transfers"][0]
    T = float(carry["vol"])
    stock = prep["transfers"][0]
    task = M.Task("dilution", "dye", D, "plate96", fold=round((D + T) / T, 6), points=len(
        [g for g in groups if g["step"] == "serial_dilution"]) + 1, top_fraction=round(stock["vol"] / (D + T), 6),
        name="dye plate as committed (protocols/dye_96_p1000.py)")
    waste = next(tr for g in groups if g["step"] == "serial_dilution" for tr in g["transfers"]
                 if tr["dst"]["lw"] == "res12")
    steps = {"diluent": lc_of(dil["transfers"][0], dil["tips"], D + T),
             "top": lc_of(stock, prep["tips"], D + T),
             "carry": lc_of(carry, ser["tips"], D + T),
             "waste": lc_of(waste, ser["tips"], D + T)}
    return task.validate(), steps["carry"], steps


def read_plate(path, task: M.Task | None = None, lc: M.LiquidClass | None = None, steps: dict | None = None,
               name: str = "") -> Observation:
    """A measured plate CSV (either shape ingest.read_plate_csv reads) as an Observation. Defaults to my dye
    plate run as committed. A partial file reads as a partial plate; fit() refuses one with too few wells."""
    from .ingest import read_plate_csv
    if task is None:
        task, lc, steps = dye_run()
    return Observation(task, lc, read_plate_csv(pathlib.Path(path)), steps, name or pathlib.Path(path).name)


def simulate_observation(task: M.Task, lc: M.LiquidClass, theta: M.Theta, seed: int, steps: dict | None = None,
                         gain: float = 1.0, name: str = "") -> Observation:
    """A SIMULATED plate drawn from the twin, as a reading (for recovery tests and the bootstrap)."""
    p = M.run_plate(task, lc, theta, seed=seed, steps=steps)
    sig = M.BLANK + gain * (p.signal - M.BLANK)
    return Observation(task, lc, {k: v for k, v in _wells(sig).items()}, steps, name or f"simulated seed {seed}")


def _wells(a: np.ndarray) -> dict:
    return {f"{M.L.ROWS[r]}{c + 1}": float(a[r, c]) for r in range(M.ROWS) for c in range(M.COLS)
            if math.isfinite(a[r, c])}


def predict(obs: Observation, theta: M.Theta, gain: float = 1.0) -> np.ndarray:
    """Expected reading of this plate under theta (every random draw at its mean)."""
    p = M.run_plate(obs.task, obs.lc, theta, seed=0, steps=obs.steps, noise=False)
    return obs.blank() + gain * (p.signal - M.BLANK)


def well_sd(obs: Observation, theta: M.Theta, gain: float = 1.0, k: int = 12, seed: int = 0) -> np.ndarray:
    """Spread of each well's reading the model predicts (k noisy plates), with a small floor."""
    sims = np.array([M.run_plate(obs.task, obs.lc, theta, seed=seed + 1000 + i, steps=obs.steps).signal
                     for i in range(k)])
    sd = gain * np.nanstd(sims, axis=0, ddof=1)
    return np.maximum(np.nan_to_num(sd, nan=1.0), 1e-4)


class _Problem:
    def __init__(self, observations, prior: M.Theta, names, fit_gain: bool):
        self.obs = list(observations)
        self.prior = prior
        self.names = list(names)
        self.fit_gain = fit_gain
        self.mu = np.array([M.to_u(n, prior.get(n)) for n in self.names])
        self.sd0 = np.array([M.prior_u(n)[1] for n in self.names])
        self.y = [o.grid() for o in self.obs]
        self.sd = [well_sd(o, prior) for o in self.obs]
        self.mask = [np.isfinite(y) & np.isfinite(s) for y, s in zip(self.y, self.sd)]
        self.w_gain = 1.0       # the reader gain the noise weights use: fit() sets it, and holds it while solving

    def theta(self, u) -> tuple[M.Theta, float]:
        k = len(self.names)
        th = self.prior.with_values(self.names, [M.from_u(n, x) for n, x in zip(self.names, u[:k])])
        gain = math.exp(u[k]) if self.fit_gain else 1.0
        return th, gain

    def x0(self) -> np.ndarray:
        return np.concatenate([self.mu, [0.0] if self.fit_gain else []])

    def scale(self) -> np.ndarray:
        return np.concatenate([self.sd0, [GAIN_PRIOR_SD] if self.fit_gain else []])

    def residuals(self, u, y=None) -> np.ndarray:
        th, gain = self.theta(u)
        ys = y if y is not None else self.y
        out = []
        for o, yy, sd, m in zip(self.obs, ys, self.sd, self.mask):
            f = predict(o, th, gain)
            mm = m & np.isfinite(f)
            out.append(((yy - f) / (self.w_gain * sd))[mm])
        k = len(self.names)
        out.append((u[:k] - self.mu) / self.sd0)
        if self.fit_gain:
            out.append(np.array([u[k] / GAIN_PRIOR_SD]))
        return np.concatenate(out)

    def jacobian(self, u, h=1e-4) -> np.ndarray:
        r0 = self.residuals(u)
        J = np.zeros((r0.size, u.size))
        for i in range(u.size):
            du = np.zeros_like(u)
            du[i] = h * max(1.0, abs(u[i]))
            J[:, i] = (self.residuals(u + du) - r0) / du[i]
        return J


def identifiability(observations, prior: M.Theta | None = None, names=LOCATION, fit_gain: bool = True) -> dict:
    """Posterior sd / prior sd per parameter at the prior (Laplace, gain marginalised): under IDENTIFIED
    means these plates can pin the parameter down."""
    prior = prior or M.Theta.prior()
    pb = _Problem(observations, prior, names, fit_gain)
    J = pb.jacobian(pb.x0())
    cov = np.linalg.pinv(J.T @ J)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    return {n: round(float(sd[i] / pb.sd0[i]), 4) for i, n in enumerate(pb.names)}


def _solve(pb: _Problem, x0, y=None):
    from scipy.optimize import least_squares
    res = least_squares(lambda u: pb.residuals(u, y), x0, method="trf", x_scale=pb.scale(), diff_step=1e-4,
                        max_nfev=200)
    return res.x


def fit(observations, prior: M.Theta | None = None, names=None, n_boot: int = 30, seed: int = 0,
        fit_gain: bool = True) -> tuple[M.Theta, dict]:
    """Fit Theta to read plates. names=None: the location parameters these plates identify (posterior sd
    under IDENTIFIED x the prior sd), the rest stay at the prior. Returns (theta_hat, intervals): intervals has
    one entry per parameter {estimate, lo, hi, prior, fitted, identified_ratio, method}, plus
    reader_gain and noise_scale, and a label (SIMULATED when the plates are simulated, else the fit of
    MEASURED plates on an ASSUMED structure)."""
    observations = list(observations)
    if not observations:
        raise ValueError("not enough data: no plates to fit")
    th0 = prior if prior is not None else M.Theta.prior()
    for o in observations:      # a file in a layout the reader does not know reads as an empty plate: never fit one
        n, want = int(np.isfinite(o.grid()).sum()), int(np.isfinite(predict(o, th0)).sum())
        if n < max(8, want / 2):
            raise ValueError(f"not enough data: {o.name} has {n} of its {want} wells with a number; the reader reads "
                             "a plate grid (rows A-H, columns 1-12) or Well,Value rows")
    observations = list(observations)
    prior = prior or M.Theta.prior()
    ratio = identifiability(observations, prior, LOCATION, fit_gain)
    if names is None:
        names = [n for n in LOCATION if ratio[n] < IDENTIFIED]
    names = list(names)
    pb = _Problem(observations, prior, names, fit_gain)
    u_hat = _solve(pb, pb.x0()) if names or fit_gain else pb.x0()
    if fit_gain:
        # The noise is read through the reader's gain too, so the weights use the fitted gain. It is held fixed
        # while solving: a weight that moved with the gain would pull the fit toward a larger gain.
        pb.w_gain = pb.theta(u_hat)[1]
        u_hat = _solve(pb, u_hat)
        pb.w_gain = pb.theta(u_hat)[1]
    th_hat, gain_hat = pb.theta(u_hat)
    # noise: one scale on every noise term, by moment matching of the weighted residuals
    k_data = sum(int(m.sum()) for m in pb.mask)
    if k_data - len(u_hat) < 30:
        raise ValueError(f"not enough data: {k_data} usable wells for {len(u_hat)} fitted values")
    r = pb.residuals(u_hat)[:k_data]
    dof = max(k_data - len(u_hat), 1)
    noise_scale = math.sqrt(float(np.sum(r ** 2)) / dof)
    th_hat = th_hat.with_values(NOISE, [prior.get(n) * noise_scale for n in NOISE])
    est = {n: th_hat.get(n) for n in names}
    lo, hi, method = {}, {}, ""
    if n_boot > 0 and (names or fit_gain):
        method = f"parametric bootstrap, {n_boot} refits"
        rng = np.random.default_rng([seed, 5])
        draws = []
        for b in range(n_boot):
            ys = []
            for o in observations:
                sim = simulate_observation(o.task, o.lc, th_hat, int(rng.integers(0, 2 ** 31 - 1)), o.steps, gain_hat)
                g = sim.grid()
                g = g - M.BLANK + o.blank()
                ys.append(g)
            draws.append(_solve(pb, u_hat, ys))
        draws = np.array(draws)
        for i, n in enumerate(names):
            vals = np.array([M.from_u(n, x) for x in draws[:, i]])
            lo[n], hi[n] = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        if fit_gain:
            g = np.exp(draws[:, len(names)])
            lo["reader_gain"], hi["reader_gain"] = float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))
    elif names or fit_gain:
        method = "Laplace approximation at the fit"
        J = pb.jacobian(u_hat)
        cov = np.linalg.pinv(J.T @ J)
        sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
        for i, n in enumerate(names):
            lo[n], hi[n] = M.from_u(n, u_hat[i] - 1.96 * sd[i]), M.from_u(n, u_hat[i] + 1.96 * sd[i])
        if fit_gain:
            k = len(names)
            lo["reader_gain"], hi["reader_gain"] = math.exp(u_hat[k] - 1.96 * sd[k]), math.exp(u_hat[k] + 1.96 * sd[k])
    measured = any(not o.name.startswith("simulated") for o in observations)
    out = {"label": "fit of MEASURED plates on an ASSUMED model structure" if measured else LABEL,
           "plates": [o.name or o.task.label() for o in observations], "method": method,
           "parameters": {}}
    for n in M.NAMES:
        fitted = n in est
        entry = {"estimate": round(th_hat.get(n), 6), "prior": round(prior.get(n), 6), "fitted": fitted,
                 "identified_ratio": ratio.get(n)}
        if fitted:
            entry.update(lo=round(min(lo[n], hi[n]), 6), hi=round(max(lo[n], hi[n]), 6))
        elif n in NOISE:
            entry["note"] = "noise term: prior x noise_scale"
        else:
            entry["note"] = "not identified by these plates: kept at the prior"
        out["parameters"][n] = entry
    if fit_gain:
        out["reader_gain"] = {"estimate": round(gain_hat, 6), "lo": round(lo.get("reader_gain", gain_hat), 6),
                              "hi": round(hi.get("reader_gain", gain_hat), 6)}
    out["noise_scale"] = round(noise_scale, 4)
    return th_hat, out


def fit_dye_plate(path, n_boot: int = 30) -> tuple[M.Theta, dict]:
    """The first real plate: my dye plate CSV, fitted with the parameters it identifies."""
    return fit([read_plate(path)], n_boot=n_boot)


def to_json(theta: M.Theta, intervals: dict) -> dict:
    return {"label": intervals["label"], "theta": theta.to_dict(), "intervals": intervals,
            "fields": [f.name for f in dataclasses.fields(M.Theta)]}
