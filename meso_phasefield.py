"""Phase field: Cahn-Hilliard (conserved) and Allen-Cahn (not conserved) in one spectral code.

Free energy F = sum [ f(c) + kappa/2 |grad c|^2 ] dx^2 with the double well
f = (c^2 - 1)^2 / 4, f'(c) = c^3 - c. Mobility 1, dx = 1, periodic n x n box.

Time steps (both in Fourier space, scipy.fft):
  ch: semi-implicit with a stabilisation term A = 2 (A >= max f''/2 for |c| <= 1):
      c^(k+1) = [c^k (1 + dt A k^2) - dt k^2 F(f'(c^k))] / (1 + dt A k^2 + dt kappa k^4)
  ac: Strang splitting: half a step of the local reaction dc/dt = c - c^3 (solved exactly,
      c(h) = c e^h / sqrt(1 + c^2 (e^2h - 1))), one exact step of dc/dt = kappa lap c
      (factor exp(-kappa k^2 dt)), half a reaction step.
      The stabilised step used for ch slows Allen-Cahn kinetics by 1 + A dt (a disk shrank at
      0.3 of the sharp-interface rate R^2 = R0^2 - 2 kappa t at dt = 1). The split step gives
      the rate within 1 % at dt = 1, so t in an ac run is the model time.
Length scale L(t) from the interface length: L = 2 n^2 / (number of nearest-neighbour pairs
with opposite sign of c), i.e. twice the area per interface length (stripes of width w give L = 2w, the period).
The first moment of the structure factor, 2 pi / <k>_S, is written next to it (column L_sk)
but not fitted: its log-log slope stays well below the interface measure in the fitted
windows (0.25 instead of 0.33 for ch).
Replicas: R independent starts (seeds seed, seed+1, ...) run as one (R, n, n) array; the
growth exponent is fitted to the replica mean of L(t). The film shows replica 0.
Equations: Allen-Cahn and Cahn-Hilliard.
"""
from __future__ import annotations

import math
import os

import numpy as np
import scipy.fft as sfft

try:
    from . import meso_common as mc
except ImportError:
    import meso_common as mc

STAB_A = 2.0
FIT_WINDOWS = {"ch": (500.0, 1.0e4), "ac": (50.0, 2000.0)}
EXPONENT_RANGES = {"ch": (0.28, 0.38), "ac": (0.45, 0.55)}
DEFAULT_TIME = {"ch": 1.0e4, "ac": 2000.0}
DEFAULT_N = {"ch": 256, "ac": 512}
DEFAULT_REPLICAS = {"ch": 1, "ac": 4}
AXES = (-2, -1)
UNIT_T = ("time units", "Zeiteinheiten")   # model time (dimensionless), as the film readout shows it
UNIT_XY = ("lattice spacings", "Gitterabständen")


def log10_t(t):
    """log10 of t; None for t = 0, where the logarithm does not exist (an empty csv cell)."""
    return math.log10(t) if t > 0 else None


class Model:
    def __init__(self, n, model, dt=1.0, kappa=1.0, workers=1):
        self.n = int(n)
        self.model = model
        self.dt = float(dt)
        self.kappa = float(kappa)
        self.workers = int(workers)
        k1 = 2 * np.pi * sfft.fftfreq(self.n)
        kr = 2 * np.pi * sfft.rfftfreq(self.n)
        self.k2 = k1[:, None] ** 2 + kr[None, :] ** 2
        self.kmag = np.sqrt(self.k2)
        # weights for sums over the half spectrum of rfft2: columns 1..n/2-1 count twice
        w = np.full(kr.shape, 2.0)
        w[0] = 1.0
        if self.n % 2 == 0:
            w[-1] = 1.0
        self.wk = np.broadcast_to(w[None, :], self.k2.shape)
        dt, A, kap = self.dt, STAB_A, self.kappa
        if model == "ch":
            self.lhs = 1.0 + dt * A * self.k2 + dt * kap * self.k2 ** 2
            self.keep = 1.0 + dt * A * self.k2
            self.push = dt * self.k2
        elif model == "ac":
            self.decay = np.exp(-kap * self.k2 * dt)
            self.react_e = math.exp(dt)          # e^(2h) with h = dt/2
        else:
            raise ValueError(f"unknown model {model!r} (ch or ac)")

    def fft(self, c):
        return sfft.rfft2(c, axes=AXES, workers=self.workers)

    def ifft(self, ch):
        return sfft.irfft2(ch, s=(self.n, self.n), axes=AXES, workers=self.workers)

    def _react_half(self, c):
        e2 = self.react_e
        return c * math.sqrt(e2) / np.sqrt(1.0 + c * c * (e2 - 1.0))

    def step(self, c, ch):
        if self.model == "ch":
            nl = self.fft(c ** 3 - c)
            ch = (ch * self.keep - self.push * nl) / self.lhs
            return self.ifft(ch), ch
        c = self._react_half(c)
        c = self.ifft(self.fft(c) * self.decay)
        c = self._react_half(c)
        return c, None

    def energy(self, c, ch=None):
        """F per site: mean of f(c) plus kappa/2 |grad c|^2 from Parseval. Batched over
        leading axes."""
        if ch is None:
            ch = self.fft(c)
        bulk = np.mean((c * c - 1.0) ** 2, axis=AXES) / 4.0
        grad = np.sum(self.wk * self.k2 * np.abs(ch) ** 2, axis=AXES) / self.n ** 4
        return bulk + 0.5 * self.kappa * grad

    def length_interface(self, c):
        s = c > 0
        pairs = (np.count_nonzero(s != np.roll(s, 1, -2), axis=AXES)
                 + np.count_nonzero(s != np.roll(s, 1, -1), axis=AXES))
        with np.errstate(divide="ignore"):
            return np.where(pairs > 0, 2.0 * self.n * self.n / np.maximum(pairs, 1), np.nan)

    def length(self, ch):
        s = self.wk * np.abs(ch) ** 2
        s[..., 0, 0] = 0.0
        total = s.sum(axis=AXES)
        kmean = np.sum(s * self.kmag, axis=AXES) / np.where(total > 0, total, np.nan)
        return 2 * np.pi / kmean


def initial(n, c0, noise, seed, replicas=1):
    """Uniform noise in [-noise, noise] around c0; replica r uses the seed seed + r."""
    return np.stack([c0 + noise * (2.0 * np.random.default_rng(seed + r).random((n, n)) - 1.0)
                     for r in range(replicas)])


def growth_exponent(t, L, window):
    t = np.asarray(t, float)
    L = np.asarray(L, float)
    sel = (t >= window[0]) & (t <= window[1]) & np.isfinite(L) & (L > 0)
    if sel.sum() < 3:
        return None, None
    p, cov = np.polyfit(np.log(t[sel]), np.log(L[sel]), 1, cov=True)
    return float(p[0]), float(math.sqrt(cov[0, 0]))


def simulate_from(c, model="ch", steps=200, dt=1.0, kappa=1.0, frames=0, sample_every=10,
                  workers=1, log_frames=True):
    """Run from the field c, shape (n, n) or (R, n, n). Returns dict with t, L, L_sk,
    energy, mean (replica means, sampled every sample_every steps), L_each and
    mean_abs_each (R values of L and of mean |c| per sample), snapshots (list of (step, c of replica 0)) when frames > 0, and final."""
    c = np.asarray(c, dtype=float)
    single = c.ndim == 2
    if single:
        c = c[None]
    n = c.shape[-1]
    m = Model(n, model, dt, kappa, workers)
    ch = m.fft(c) if model == "ch" else None
    snaps_at = set(mc.frame_indices(steps, frames, log=log_frames)) if frames else set()
    out = {"step": [], "t": [], "L": [], "L_each": [], "L_sk": [], "energy": [],
           "energy_each": [], "mean": [], "mean_each": [], "mean_abs_each": [], "snapshots": []}
    for k in range(steps + 1):
        if k % sample_every == 0 or k == steps:
            spec = ch if ch is not None else m.fft(c)
            L_each = m.length_interface(c)
            e_each = m.energy(c, spec)
            out["step"].append(k)
            out["t"].append(k * dt)
            out["L_each"].append([float(v) for v in L_each])
            out["L"].append(float(np.mean(L_each)))
            out["L_sk"].append(float(np.mean(m.length(spec))))
            out["energy_each"].append([float(v) for v in e_each])
            out["energy"].append(float(np.mean(e_each)))
            mean_each = np.mean(c, axis=AXES)
            out["mean_each"].append([float(v) for v in mean_each])
            out["mean"].append(float(np.mean(mean_each)))
            out["mean_abs_each"].append([float(v) for v in np.mean(np.abs(c), axis=AXES)])
        if k in snaps_at:
            out["snapshots"].append((k, c[0].astype(np.float32)))
        if k < steps:
            c, ch = m.step(c, ch)
    out["final"] = c[0] if single else c
    out["replicas"] = c.shape[0]
    return out


def simulate(n=64, model="ch", steps=200, dt=1.0, c0=0.0, noise=0.05, kappa=1.0, seed=1,
             frames=0, sample_every=10, workers=1, log_frames=True, replicas=1):
    c = initial(n, c0, noise, seed, replicas)
    return simulate_from(c if replicas > 1 else c[0], model, steps, dt, kappa, frames,
                         sample_every, workers, log_frames)


def energy_increase(energy):
    """Largest relative step-to-step increase of F (0 when F never increases). energy is
    a list of numbers or of per-replica lists."""
    e = np.asarray(energy, float)
    if e.ndim == 1:
        e = e[:, None]
    if len(e) < 2:
        return 0.0
    rise = np.diff(e, axis=0) / np.maximum(np.abs(e[:-1]), 1e-300)
    return float(max(0.0, rise.max()))


def checks_for(model, out, fit_window=None, exponent_range=None):
    checks = []
    values = {}
    rise = energy_increase(out["energy_each"])
    values["energy_first"] = out["energy"][0]
    values["energy_last"] = out["energy"][-1]
    values["energy_max_rel_increase"] = rise
    checks.append(mc.spec("energy_never_increases", rise, lo=0.0, hi=1e-9,
                          note="largest relative increase of F between samples, any replica"))
    if model == "ch":
        mean = np.asarray(out["mean_each"])
        drift = float(np.max(np.abs(mean - mean[0])))
        values["mean_drift"] = drift
        checks.append(mc.spec("mass_conservation", drift, lo=0.0, hi=1e-10,
                              note="largest change of the mean concentration, any replica"))
    window = fit_window or FIT_WINDOWS[model]
    lo, hi = exponent_range or EXPONENT_RANGES[model]
    t_end = out["t"][-1]
    if t_end >= window[1] * 0.999:
        expo, err = growth_exponent(out["t"], out["L"], window)
        values["growth_exponent"] = expo
        values["growth_exponent_se"] = err
        values["fit_window"] = list(window)
        L_each = np.asarray(out["L_each"], float)
        if L_each.shape[1] > 1:
            values["growth_exponent_each"] = [growth_exponent(out["t"], L_each[:, r], window)[0]
                                              for r in range(L_each.shape[1])]
        checks.append(mc.spec("growth_exponent", expo, lo=lo, hi=hi,
                              note=f"slope of log L (interface length, mean of {L_each.shape[1]} "
                                   f"replica(s)) against log t over t = {window[0]:g}..{window[1]:g}; "
                                   f"theory {'1/3' if model == 'ch' else '1/2'}"))
        finite = bool(np.all(np.isfinite(L_each[-1])))
        if not finite:
            checks.append(mc.spec("box_large_enough", 0.0, lo=1.0,
                                  note="a replica coarsened to one phase; use a larger --n"))
    else:
        checks.append(mc.spec("growth_exponent", None,
                              note=f"run ends at t = {t_end:g}; the fit needs t up to {window[1]:g}"))
    return values, checks


def run(params, outdir="."):
    model = params["model"]
    dt = float(params["dt"])
    steps = int(params["steps"]) if params.get("steps") else int(round(DEFAULT_TIME[model] / dt))
    n = int(params.get("n") or DEFAULT_N[model])
    replicas = int(params.get("replicas") or DEFAULT_REPLICAS[model])
    out = simulate(n=n, model=model, steps=steps, dt=dt, c0=params["c0"], noise=params["noise"],
                   kappa=params["kappa"], seed=params["seed"], frames=params.get("frames", 120),
                   sample_every=int(params.get("sample_every", 10)),
                   workers=int(params.get("threads", 1)), replicas=replicas)
    values, checks = checks_for(model, out)
    values.update({"model": model, "n": n, "replicas": replicas, "steps": steps, "dt": dt,
                   "t_end": steps * dt, "L_final": out["L"][-1], "L_sk_final": out["L_sk"][-1],
                   "L_end_over_n": out["L"][-1] / n,
                   "time_step": "semi-implicit, stabilised (A = 2); at dt = 1, L(t) is within about 7 % of a "
                                "dt = 0.1 run for t >= 100 (measured at n 128, seeds 1 and 2)" if model == "ch"
                   else "Strang splitting, exact reaction and exact diffusion",
                   "length_measure": "interface length: 2 n^2 / opposite-sign neighbour pairs"})
    snaps = out["snapshots"]
    field = np.stack([c for _, c in snaps])
    rows = [(k * dt, k, log10_t(k * dt)) for k, _ in snaps]
    L_film = [each[0] for each in out["L_each"]]          # replica 0 is the filmed one
    abs_film = [each[0] for each in out["mean_abs_each"]]
    curves = (["t", "log10_t", "L_film", "mean_abs_c", "L", "L_sk", "energy", "mean_c"],
              list(zip(out["t"], [log10_t(t) for t in out["t"]], L_film, abs_film, out["L"],
                       out["L_sk"], out["energy"], out["mean"])))
    lang = mc.lang_of(params)
    L = lambda en, de: mc.tr(lang, en, de)          # noqa: E731
    name = (L("Cahn-Hilliard (conserved)", "Cahn-Hilliard (erhalten)") if model == "ch"
            else L("Allen-Cahn (not conserved)", "Allen-Cahn (nicht erhalten)"))
    seed = int(params["seed"])
    if replicas > 1:
        film_note = L(f"film and column L_film: replica 1 of {replicas} (seed {seed}); "
                      f"column L is the mean of all {replicas} replicas (seeds {seed} to "
                      f"{seed + replicas - 1}), the exponent is fitted to it",
                      f"Film und Spalte L_film: Replikat 1 von {replicas} (Seed {seed}); "
                      f"Spalte L ist der Mittelwert aller {replicas} Replikate (Seeds {seed} bis "
                      f"{seed + replicas - 1}), an ihn ist der Exponent angepasst")
    else:
        film_note = L(f"one run, seed {seed}; L_film and L are equal",
                      f"ein Lauf, Seed {seed}; L_film und L sind gleich")
    unit_xy = L(*UNIT_XY)
    meta = {"kit": "meso-kit", "run": os.path.basename(os.path.abspath(outdir)), "lang": lang,
            "title": f"{name}, {n}x{n}", "unit_t": L(*UNIT_T), "sync_default": "log10_t",
            "curve_default": "L_film",
            "columns": {"step": {"label": L("time step", "Zeitschritt"), "unit": ""},
                        "log10_t": {"label": "log10 t", "unit": ""},
                        "L_film": {"label": L("L (filmed replica)", "L (gefilmtes Replikat)"),
                                   "unit": unit_xy},
                        "mean_abs_c": {"label": L("mean |c| (filmed replica)",
                                                  "mittleres |c| (gefilmtes Replikat)"), "unit": ""},
                        "L": {"label": (L(f"L (mean over {replicas} replicas)",
                                          f"L (Mittel über {replicas} Replikate)")
                                        if replicas > 1 else "L"), "unit": unit_xy},
                        "L_sk": {"label": L("L from the structure factor", "L aus dem Strukturfaktor"),
                                 "unit": unit_xy},
                        "energy": {"label": L("free energy per site", "freie Energie pro Platz"),
                                   "unit": ""},
                        "mean_c": {"label": (L(f"mean c (mean over {replicas} replicas)",
                                               f"mittleres c (Mittel über {replicas} Replikate)")
                                             if replicas > 1 else L("mean c", "mittleres c")),
                                   "unit": ""}},
            "field_label": L("order parameter c", "Ordnungsparameter c"),
            "cmap": "RdBu_r", "vmin": -1.0, "vmax": 1.0,
            "extent": [0.0, float(n), 0.0, float(n)], "unit_xy": unit_xy,
            "x_label": "x", "y_label": "y", "model": model, "film_replica": 0, "film_seed": seed,
            "growth_exponent": values.get("growth_exponent"),
            "note": L("frames spaced logarithmically in t (synchronised on log10_t); ",
                      "Bilder logarithmisch in t verteilt (Synchronisation über log10_t); ")
                    + film_note}
    mc.write_film(os.path.join(outdir, "film"), meta, rows, ["step", "log10_t"], field=field,
                  curves=curves)
    mc.save_npy(os.path.join(outdir, "c_final.npy"), np.asarray(out["final"], dtype=np.float32))
    return values, checks, {"film_dir": "film", "field_final": "c_final.npy"}
