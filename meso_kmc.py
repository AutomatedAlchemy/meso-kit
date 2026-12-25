"""Kinetic Monte Carlo: random walk of single vacancies on a square lattice.

Residence-time algorithm (kinetic Monte Carlo): a vacancy has four jumps of rate Gamma/4 each, so the total rate is Gamma.
Each step picks one of the four jumps (all equally likely) and advances the clock by
dt = -ln(u)/Gamma, u uniform in (0, 1]. With Eb, T, nu: Gamma = nu exp(-Eb/(k_B T)).
Diffusion coefficient in 2D: D = Gamma a^2 / 4. The vacancy's own D has no correlation
factor. A tracer atom would need f = 0.467 on the square lattice: the exact value of the vacancy
mechanism there is f = 1/(pi - 1) = 0.46694 (J. L. Bocquet, Philos. Mag. 94, 3603-3631 (2014),
https://doi.org/10.1080/14786435.2014.965768, which names it as a known result of random walk theory).
The walkers are independent; D is the slope of <R^2>(t) = 4 D t over common times.
"""
from __future__ import annotations

import math
import os

import numpy as np

try:
    from . import meso_common as mc
except ImportError:
    import meso_common as mc

K_B_EV = 8.617333262e-5  # eV/K
STEPS = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int32)


def rate(params):
    if params.get("rate") is not None:
        return float(params["rate"])
    return float(params["nu"]) * math.exp(-float(params["Eb"]) / (K_B_EV * float(params["T"])))


def simulate(walkers, jumps, gamma, seed=1):
    """Positions (W, jumps+1, 2) in lattice units and clock times (W, jumps+1)."""
    rng = np.random.default_rng(seed)
    choice = rng.integers(0, 4, size=(walkers, jumps))
    pos = np.zeros((walkers, jumps + 1, 2), dtype=np.int32)
    np.cumsum(STEPS[choice], axis=1, out=pos[:, 1:, :])
    u = 1.0 - rng.random((walkers, jumps))          # in (0, 1]
    times = np.zeros((walkers, jumps + 1))
    np.cumsum(-np.log(u) / gamma, axis=1, out=times[:, 1:])
    return pos, times


def positions_at(pos, times, t):
    """Position of every walker at time t (the last jump at or before t)."""
    idx = (times <= t).sum(axis=1) - 1
    return pos[np.arange(pos.shape[0]), idx]


def msd_curve(pos, times, gamma, jumps, n_times=40, frac=0.75):
    """<R^2>(t) at n_times times up to frac * jumps / Gamma (most walkers have not run out
    of jumps by then: at frac = 0.75 and 100 jumps about 0.6 % have)."""
    t_max = frac * jumps / gamma
    ts = np.linspace(t_max / n_times, t_max, n_times)
    msd = np.array([float((positions_at(pos, times, t).astype(float) ** 2).sum(axis=1).mean())
                    for t in ts])
    return ts, msd


def fit_d(ts, msd, a):
    """D from <R^2> = 4 D t through the origin (a: lattice constant)."""
    slope = float(np.sum(ts * msd) / np.sum(ts * ts))
    return slope * a * a / 4.0


def d_with_error(pos, times, gamma, jumps, a, groups=20):
    ts, msd = msd_curve(pos, times, gamma, jumps)
    d = fit_d(ts, msd, a)
    w = pos.shape[0]
    size = w // groups
    parts = []
    for g in range(groups):
        sl = slice(g * size, (g + 1) * size)
        t2, m2 = msd_curve(pos[sl], times[sl], gamma, jumps, n_times=20)
        parts.append(fit_d(t2, m2, a))
    err = float(np.std(parts, ddof=1) / math.sqrt(groups))
    return d, err, ts, msd


def run(params, outdir="."):
    walkers = int(params["walkers"])
    jumps = int(params["jumps"])
    a = float(params["a"])
    gamma = rate(params)
    if not (math.isfinite(gamma) and gamma > 0):
        raise ValueError(f"the jump rate Gamma = {gamma:g} 1/s must be finite and positive")
    pos, times = simulate(walkers, jumps, gamma, int(params["seed"]))
    d, d_err, ts, msd = d_with_error(pos, times, gamma, jumps, a)
    d_theory = gamma * a * a / 4.0
    ratio = d / d_theory
    # estimator at the last jump: <R_n^2> / (4 <t_n>)
    r2_end = float((pos[:, -1].astype(float) ** 2).sum(axis=1).mean()) * a * a
    d_end = r2_end / (4.0 * float(times[:, -1].mean()))
    tol = 0.05
    checks = [mc.spec("D_msd_over_theory", ratio, lo=1 - tol, hi=1 + tol,
                      note=f"D from <R^2>(t) = 4 D t against Gamma a^2/4; statistical error "
                           f"{d_err / d_theory:.3f}; {walkers} walkers x {jumps} jumps")]
    values = {"walkers": walkers, "jumps": jumps, "a_A": a, "Gamma_per_s": gamma,
              "D_theory_A2_s": d_theory, "D_msd_A2_s": d, "D_msd_err_A2_s": d_err,
              "D_msd_m2_s": d * 1e-20, "D_theory_m2_s": d_theory * 1e-20,
              "D_last_jump_A2_s": d_end, "ratio": ratio,
              "rate_from": "--rate" if params.get("rate") is not None else "nu exp(-Eb/(k_B T))"}
    # film: density of the walkers on the lattice over time
    frames = int(params.get("frames", 100))
    t_end = 0.75 * jumps / gamma
    half = int(math.ceil(3.5 * math.sqrt(jumps))) + 1
    edges = np.arange(-half, half + 2) - 0.5
    rows, field = [], []
    for k, t in enumerate(np.linspace(0, t_end, frames)):
        p = positions_at(pos, times, t)
        h, _, _ = np.histogram2d(p[:, 1], p[:, 0], bins=[edges, edges])
        field.append(h / walkers)
        r2 = float((p.astype(float) ** 2).sum(axis=1).mean()) * a * a
        rows.append((t, r2))
    field = np.array(field, dtype=np.float32)
    vmax = float(np.percentile(field[min(3, len(field) - 1)], 99.9)) or float(field.max())
    curves = (["t", "MSD_A2", "MSD_theory_A2"], [(t, m * a * a, 4 * d_theory * t) for t, m in zip(ts, msd)])
    lang = mc.lang_of(params)
    L = lambda en, de: mc.tr(lang, en, de)          # noqa: E731
    meta = {"kit": "meso-kit", "run": os.path.basename(os.path.abspath(outdir)), "lang": lang,
            "title": L(f"kMC vacancies, {walkers} walkers, Γ = {mc.num(gamma, '.3g', lang)} 1/s",
                       f"kMC Leerstellen, {walkers} Läufer, Γ = {mc.num(gamma, '.3g', lang)} 1/s"),
            "unit_t": "s",
            "sync_default": "t", "curve_default": "MSD_A2",
            "columns": {"msd": {"label": "<R²>", "unit": "Å²"},
                        "MSD_A2": {"label": L("<R²> measured", "<R²> gemessen"), "unit": "Å²"},
                        "MSD_theory_A2": {"label": "<R²> = 4 D t", "unit": "Å²"}},
            "field_label": L("residence density", "Aufenthaltsdichte"), "cmap": "magma", "vmin": 0.0, "vmax": vmax,
            "extent": [-half * a - a / 2, half * a + a / 2, -half * a - a / 2, half * a + a / 2],
            "unit_xy": "Å", "x_label": "x in Å", "y_label": "y in Å"}
    mc.write_film(os.path.join(outdir, "film"), meta, rows, ["msd"], field=field, curves=curves)
    mc.write_csv(os.path.join(outdir, "msd.csv"), ["t_s", "msd_A2"], [(t, m * a * a) for t, m in zip(ts, msd)])
    return values, checks, {"film_dir": "film", "msd": "msd.csv"}
