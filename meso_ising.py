"""2D Ising model, J = k_B = 1, Metropolis with the checkerboard update.

All temperatures of one lattice size run together as one array (nT, L, L). One sweep is
two half-sweeps over the two sublattices of the checkerboard; within a half-sweep no two
updated spins are neighbours, so the parallel update is exact Metropolis. Default size
as in a typical lecture exercise: 50 x 50 lattice, 1E7 Metropolis steps = 4000 sweeps.

Exact results used by the checks (Onsager):
  T_c = 2 / ln(1 + sqrt 2) = 2.26919
  |M|(T) = (1 - sinh(2/T)^-4)^(1/8) below T_c
  u(T) = -coth(2K) [1 + (2/pi)(2 tanh^2(2K) - 1) K(k^2)], K = 1/T, k = 2 sinh(2K)/cosh^2(2K)
         with K(m) = scipy.special.ellipk(m), the complete elliptic integral of the first kind.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.special import ellipk

try:
    from . import meso_common as mc
except ImportError:
    import meso_common as mc

T_C = 2.0 / math.log(1.0 + math.sqrt(2.0))
N_BLOCKS = 20


def onsager_m(T):
    if T >= T_C:
        return 0.0
    return (1.0 - math.sinh(2.0 / T) ** -4) ** 0.125


def onsager_energy(T):
    K = 1.0 / T
    k = 2.0 * math.sinh(2 * K) / math.cosh(2 * K) ** 2
    return -1.0 / math.tanh(2 * K) * (1.0 + 2.0 / math.pi * (2.0 * math.tanh(2 * K) ** 2 - 1.0)
                                      * float(ellipk(k * k)))


def _t_text(T, lang="en"):
    """A temperature for a film title, at least one decimal: 2.0 -> '2.0' ('2,0' in German)."""
    text = format(float(T), ".4g")
    if "." not in text and "e" not in text:
        text += ".0"
    return text.replace(".", ",") if lang == "de" else text


def _neighbours(s):
    return (np.roll(s, 1, 1) + np.roll(s, -1, 1) + np.roll(s, 1, 2) + np.roll(s, -1, 2))


def simulate(L, temps, sweeps, therm, seed, start="cold", film_index=(), frames=0, film_every=None):
    """Run one lattice size at all temperatures. Returns per-sweep magnetisation and
    energy per spin of the measured sweeps (m, e: sweeps x nT), the magnetisation after
    every sweep of the whole run including the thermalisation (m_all: (therm + sweeps + 1)
    x nT, row k = after k sweeps, row 0 the start) and snapshots for the film temperatures:
    every film_every sweeps, or `frames` evenly spaced ones, plus the last sweep."""
    if int(therm) < 0 or int(sweeps) < 1:
        raise ValueError("therm must be >= 0 and sweeps >= 1")
    temps = np.asarray(temps, float)
    nT = len(temps)
    rng = np.random.default_rng([int(seed), int(L)])
    if start == "cold":
        s = np.ones((nT, L, L), dtype=np.int8)
    else:
        s = np.where(rng.random((nT, L, L)) < 0.5, 1, -1).astype(np.int8)
    ii, jj = np.indices((L, L))
    masks = [((ii + jj) % 2 == p)[None, :, :] for p in (0, 1)]
    beta = (1.0 / temps)[:, None, None].astype(np.float32)
    # acceptance for dE = 4 and 8 (dE <= 0 is always accepted)
    total = therm + sweeps
    if film_every:
        snap_every = max(1, int(film_every))
    else:
        snap_every = max(1, total // frames) if frames else 0
    snaps = {int(i): [] for i in film_index}
    snap_sweeps = []
    m_meas = np.full((sweeps, nT), np.nan)   # a row never filled shows up as NaN
    e_meas = np.full((sweeps, nT), np.nan)
    n_sites = L * L
    m_all = np.full((total + 1, nT), np.nan)
    m_all[0] = s.sum(axis=(1, 2)) / n_sites
    for sweep in range(total + 1):
        if snap_every and (sweep % snap_every == 0 or sweep == total):
            snap_sweeps.append(sweep)
            for i in snaps:
                snaps[i].append(s[i].astype(np.float32))
        if sweep == total:
            break
        for mask in masks:
            de = 2 * s * _neighbours(s)               # int8 values -8..8
            prob = np.exp(-beta * de.astype(np.float32))
            flip = mask & (rng.random((nT, L, L), dtype=np.float32) < prob)
            s = np.where(flip, -s, s).astype(np.int8)
        m_all[sweep + 1] = s.sum(axis=(1, 2)) / n_sites
        if sweep >= therm:
            k = sweep - therm
            m_meas[k] = m_all[sweep + 1]
            bonds = s * (np.roll(s, 1, 1) + np.roll(s, 1, 2))
            e_meas[k] = -bonds.sum(axis=(1, 2), dtype=np.int64) / n_sites
    return {"m": m_meas, "e": e_meas, "m_all": m_all, "snapshots": snaps,
            "snap_sweeps": snap_sweeps, "snap_every": snap_every, "final": s}


def _blocks(series, nb=N_BLOCKS):
    n = (len(series) // nb) * nb
    return series[:n].reshape(nb, -1, *series.shape[1:])


def observables(m, e, L, temps):
    """Per temperature: |M|, energy per spin, Binder cumulant U4 = 1 - <m^4>/(3<m^2>^2),
    susceptibility, each with an error from N_BLOCKS blocks (jackknife for U4), and an
    estimate of the integrated autocorrelation time of |M| in sweeps."""
    absm = np.abs(m)
    bm = _blocks(absm).mean(axis=1)            # (nb, nT)
    be = _blocks(e).mean(axis=1)
    m2 = _blocks(m ** 2).mean(axis=1)
    m4 = _blocks(m ** 4).mean(axis=1)
    nb = bm.shape[0]

    def err(b):
        return b.std(axis=0, ddof=1) / math.sqrt(nb)

    def u4(m2s, m4s):
        return 1.0 - m4s / (3.0 * m2s ** 2)

    u_all = u4(m2.mean(axis=0), m4.mean(axis=0))
    jk = np.array([u4(np.delete(m2, i, 0).mean(axis=0), np.delete(m4, i, 0).mean(axis=0))
                   for i in range(nb)])
    u_err = np.sqrt((nb - 1) / nb * ((jk - jk.mean(axis=0)) ** 2).sum(axis=0))
    var = absm.var(axis=0)
    blen = len(absm) // nb
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(var > 0, 0.5 * blen * bm.var(axis=0, ddof=1) / var, 0.0)
    n_sites = L * L
    chi = n_sites * (np.mean(m ** 2, axis=0) - np.mean(absm, axis=0) ** 2) / np.asarray(temps)
    rows = []
    for i, T in enumerate(temps):
        rows.append({"L": L, "T": float(T), "absM": float(absm[:, i].mean()), "absM_err": float(err(bm)[i]),
                     "e": float(e[:, i].mean()), "e_err": float(err(be)[i]),
                     "U4": float(u_all[i]), "U4_err": float(u_err[i]), "chi": float(chi[i]),
                     "tau_int_absM": float(tau[i]),
                     "onsager_absM": onsager_m(T), "onsager_e": onsager_energy(T)})
    return rows, jk


def binder_crossing(rows, jk_by_L, L1=16, L2=32, window=(2.19, 2.35)):
    """Temperature where U4(L2) - U4(L1) changes sign: weighted quadratic fit of the
    difference over the temperatures in window, root inside the window where the
    difference falls. (A straight line through each U4(T) gave 2.25 on the same data,
    because U4(T) of L = 32 is curved there.) Error from the jackknife samples.
    Returns (T_cross, err, n_temps) or (None, None, n)."""
    r1 = {round(r["T"], 9): (i, r) for i, r in enumerate([r for r in rows if r["L"] == L1])}
    r2 = {round(r["T"], 9): (i, r) for i, r in enumerate([r for r in rows if r["L"] == L2])}
    common = sorted(t for t in r1 if t in r2 and window[0] <= t <= window[1])
    if len(common) < 4:
        return None, None, len(common)
    T = np.array(common)
    err = np.array([math.hypot(r1[t][1]["U4_err"], r2[t][1]["U4_err"]) for t in common])
    w = 1.0 / np.maximum(err, 1e-6)
    i1 = [r1[t][0] for t in common]
    i2 = [r2[t][0] for t in common]

    def root(du):
        p = np.polyfit(T - T_C, du, 2, w=w)
        cands = [z.real + T_C for z in np.roots(p) if abs(z.imag) < 1e-12]
        cands = [z for z in cands if window[0] <= z <= window[1]
                 and np.polyval(np.polyder(p), z - T_C) < 0]
        return min(cands, key=lambda z: abs(z - T_C)) if cands else float("nan")

    du = np.array([r2[t][1]["U4"] - r1[t][1]["U4"] for t in common])
    t0 = root(du)
    j1, j2 = jk_by_L[L1][:, i1], jk_by_L[L2][:, i2]
    samples = np.array([root(j2[k] - j1[k]) for k in range(min(len(j1), len(j2)))])
    nb = len(samples)
    t_err = float(np.sqrt((nb - 1) / nb * np.nansum((samples - np.nanmean(samples)) ** 2)))
    return (None if not np.isfinite(t0) else float(t0)), t_err, len(common)


def checks_for(rows, jk_by_L):
    checks = []
    for T, ref, tol in ((1.5, None, 0.01), (2.0, None, 0.02)):
        for r in rows:
            if abs(r["T"] - T) < 1e-6 and r["L"] >= 32:
                band = max(tol, 3 * r["absM_err"])
                dev = r["absM"] - onsager_m(T)
                checks.append(mc.spec(f"absM_T{T:g}_L{r['L']}", dev, lo=-band, hi=band,
                                      note=f"|M| - Onsager {onsager_m(T):.4f}; |M| = {r['absM']:.4f} "
                                           f"+- {r['absM_err']:.4f}, tolerance max({tol}, 3 sigma)"))
    for T in (3.0, 5.0):
        for r in rows:
            if abs(r["T"] - T) < 1e-6:
                band = max(0.01, 3 * r["e_err"])
                dev = r["e"] - onsager_energy(T)
                checks.append(mc.spec(f"energy_T{T:g}_L{r['L']}", dev, lo=-band, hi=band,
                                      note=f"e - Onsager {onsager_energy(T):.4f}; e = {r['e']:.4f} "
                                           f"+- {r['e_err']:.4f}, tolerance max(0.01, 3 sigma)"))
    sizes = {r["L"] for r in rows}
    if 16 in sizes and 32 in sizes:
        ts = [r["T"] for r in rows if r["L"] == 32]
        if min(ts) <= 2.24 and max(ts) >= 2.30:
            t0, t_err, n = binder_crossing(rows, jk_by_L)
            checks.append(mc.spec("binder_crossing_16_32", t0, lo=T_C - 0.02, hi=T_C + 0.02,
                                  note=f"sign change of U4(32) - U4(16), quadratic fit in 2.19..2.35 ({n} temperatures), "
                                       f"jackknife error {t_err if t_err is None else round(t_err, 4)}; "
                                       f"T_c = {T_C:.4f}"))
    return checks


def run(params, outdir="."):
    sizes = [int(v) for v in params["L"]]
    temps = [float(v) for v in params["T"]]
    film_T = [float(v) for v in (params.get("film_T") or [temps[0]])]
    film_idx = []
    for ft in film_T:
        i = int(np.argmin([abs(T - ft) for T in temps]))
        if abs(temps[i] - ft) > 1e-6:
            raise ValueError(f"film temperature {ft:g} is not one of the run temperatures")
        film_idx.append(i)
    rows = []
    jk_by_L = {}
    film_dirs = {}
    for li, L in enumerate(sizes):
        want_film = li == 0
        out = simulate(L, temps, int(params["sweeps"]), int(params["therm"]), int(params["seed"]),
                       params.get("start", "cold"), film_idx if want_film else (),
                       int(params.get("frames", 200)) if want_film else 0,
                       params.get("film_every") if want_film else None)
        r, jk = observables(out["m"], out["e"], L, temps)
        rows.extend(r)
        jk_by_L[L] = jk
        if want_film:
            for k, i in enumerate(film_idx):
                folder = "film" if k == 0 else f"film_T{temps[i]:.2f}"
                if folder in film_dirs.values():
                    continue
                snaps = out["snapshots"][i]
                field = np.stack(snaps)
                m_series = [abs(float(f.sum())) / (L * L) for f in snaps]
                hist_rows = list(zip(out["snap_sweeps"], m_series))
                # |M| after every sweep of the whole run, thermalisation included
                dense = [(k2, abs(float(v))) for k2, v in enumerate(out["m_all"][:, i])]
                therm = int(params["therm"])
                every = out["snap_every"]
                last = out["snap_sweeps"][-1]
                lang = mc.lang_of(params)
                tx = lambda en, de: mc.tr(lang, en, de)          # noqa: E731
                tail = ("" if last % every == 0
                        else tx(f" and after the last sweep ({last})",
                               f" und nach dem letzten Sweep ({last})"))
                note = tx(f"one frame every {every} sweeps{tail}; curves.csv has |M| after every "
                         f"sweep; the first {therm} sweeps are thermalisation (not averaged)",
                         f"Bild alle {every} Sweeps{tail}; curves.csv hat |M| nach jedem Sweep; "
                         f"die ersten {therm} Sweeps sind Thermalisierung (nicht gemittelt)")
                meta = {"kit": "meso-kit", "run": os.path.basename(os.path.abspath(outdir)),
                        "lang": lang,
                        "title": f"{tx('Ising model', 'Ising-Modell')} {L}x{L}, "
                                 f"T = {_t_text(temps[i], lang)}", "unit_t": "sweeps" if lang == "en" else "Sweeps",
                        "sync_default": "t", "curve_default": "absM",
                        "columns": {"absM": {"label": "|M|", "unit": ""}},
                        "field_label": tx("spin", "Spin"), "field_values": [-1, 1],
                        "cmap": "gray", "vmin": -1.0, "vmax": 1.0,
                        "extent": [0.0, float(L), 0.0, float(L)],
                        "unit_xy": tx("lattice sites", "Gitterplätzen"),
                        "x_label": "x", "y_label": "y", "T": temps[i], "L": L,
                        "start": params.get("start", "cold"), "film_every": every,
                        "therm": therm, "note": note}
                mc.write_film(os.path.join(outdir, folder), meta, hist_rows, ["absM"], field=field,
                              curves=(["t", "absM"], dense))
                film_dirs["film_dir" if k == 0 else f"film_dir_T{temps[i]:.2f}"] = folder
    checks = checks_for(rows, jk_by_L)
    header = ["L", "T", "absM", "absM_err", "e", "e_err", "U4", "U4_err", "chi", "tau_int_absM",
              "onsager_absM", "onsager_e"]
    mc.write_csv(os.path.join(outdir, "observables.csv"), header, [[r[h] for h in header] for r in rows])
    near = [r for r in rows if abs(r["T"] - T_C) < 0.15]
    values = {"sizes": sizes, "temperatures": temps, "sweeps": int(params["sweeps"]),
              "therm": int(params["therm"]), "T_c": T_C, "observables": rows,
              "tau_int_near_Tc": [{"L": r["L"], "T": r["T"], "tau_int_absM": r["tau_int_absM"]}
                                  for r in near]}
    outputs = dict(film_dirs)
    outputs["observables"] = "observables.csv"
    return values, checks, outputs
