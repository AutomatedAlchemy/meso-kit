"""Evaluation of measured diffusion data: erf fit, Boltzmann-Matano, layer growth, Arrhenius.

Formulas
- erf:   c = c_r + (c_l - c_r)/2 * erfc((x - x0) / (2 sqrt(D t))), least squares for D, x0.
- matano: Matano plane x_M from int_{-inf}^{x_M} (c_l - c) dx = int_{x_M}^{+inf} (c - c_r) dx;
          D(c') = -1/(2t) * int_{c_r}^{c'} (x - x_M) dc / (dc/dx at c'), c' in 10..90 % of the step.
- layer: w^2 = k t through the origin; D = w^2 / (24 dx_Cu t) = k / (24 dx_Cu)
         (parabolic layer growth in a diffusion couple). The formula was taken from the lab
         instructions of the lecture this kit was written for. The 24 is a mass balance: an AB layer
         between A2B and AB2 has composition steps of 1/6 at both boundaries (dx_Cu neglected
         against 1/6), so dw/dt = 2 * 6 * D dx_Cu / w. It holds only for an A2B/AB/AB2 couple with
         a linear gradient, equal atomic volumes and no diffusion in the two neighbours.
- arrhenius: ln D = ln D0 - Q / (R T).
"""
from __future__ import annotations

import io
import math
import os
import re

import numpy as np
from scipy import optimize, stats
from scipy.signal import savgol_filter
from scipy.special import erfc

try:
    from . import meso_common as mc
    from . import meso_expr as mx
except ImportError:
    import meso_common as mc
    import meso_expr as mx

R_GAS = 8.314462618  # J/(mol K)


# ── reading ─────────────────────────────────────────────────────────────────

def read_tables(path, sheets=None):
    """{sheet name: DataFrame}. CSV gives one table named after the file (separator ';',
    tab or ',', decimal comma allowed with ';' and tab, see meso_expr.read_table_text).
    sheets: None (first sheet), a list of names, or ["all"]."""
    import pandas as pd

    path = str(path)
    if path.lower().endswith((".xlsx", ".xlsm", ".xls")):
        book = pd.read_excel(path, sheet_name=None)
        names = list(book)
        if not sheets:
            wanted = names[:1]
        elif list(sheets) == ["all"]:
            wanted = names
        else:
            wanted = list(sheets)
            missing = [s for s in wanted if s not in book]
            if missing:
                raise ValueError(f"sheet(s) {missing} not in {os.path.basename(path)}; "
                                 f"sheets: {names}")
        return {name: _strip_header(book[name], f"{os.path.basename(path)}, sheet {name}")
                for name in wanted}
    if sheets and list(sheets) not in (["all"],):
        raise ValueError("--sheet only applies to XLSX files")
    text, sep, _ = mx.read_table_text(path)
    table = pd.read_csv(io.StringIO(text), sep=sep, na_values=mx.missing_marks())
    return {os.path.splitext(os.path.basename(path))[0]: _strip_header(table, os.path.basename(path))}


def _strip_header(df, source):
    """df with the spaces around the column names removed, so that the names in --t-col and the
    like are compared without them. Two names that become equal are a TableError."""
    mx.check_header_names(list(df.columns), source)
    df.columns = [c.strip() if isinstance(c, str) else c for c in df.columns]
    return df


def pick_column(df, name, after=None, hint=None):
    """The column called name; or, without a name, the first column whose name contains
    hint, else the first numeric column after `after`, else the first one before it."""
    cols = list(df.columns)
    if name:
        if name not in cols:
            raise ValueError(f"column {name!r} not found; columns: {cols}")
        return name
    if hint:
        for col in cols:
            if hint in str(col).lower():
                return col
    start = cols.index(after) + 1 if after in cols else 0
    for col in cols[start:] + cols[:max(start - 1, 0)]:
        if _is_number_column(df[col]) and df[col].notna().sum() > 2:
            return col
    raise ValueError(f"no numeric column found; columns: {cols}")


def _is_number_column(series):
    from pandas.api import types
    return types.is_numeric_dtype(series.dtype) and not types.is_bool_dtype(series.dtype)


def _numeric_columns(df):
    return [c for c in df.columns if _is_number_column(df[c]) and df[c].notna().any()]


def pick_layer_columns(df, t_name=None, w_name=None):
    """(time column, width column) of a layer table, see meso_expr.choose_layer_columns."""
    return mx.choose_layer_columns(list(df.columns), _numeric_columns(df), t_name, w_name,
                                   _text_cells(df), _text_cells(df, unreadable=True))


def _text_cells(df, unreadable=False):
    """{column name: (first cell that is text, its line in the file)} for the columns that
    are not numbers. The line counts the header as line 1. With unreadable, only a cell that
    xy() cannot turn into a number counts (numbers stored as text, '2', do not)."""
    found = {}
    numeric = set(_numeric_columns(df))
    for col in df.columns:
        if col in numeric:
            continue
        for i, value in enumerate(df[col]):
            if isinstance(value, str) and value.strip() and not (
                    unreadable and mx.is_number_cell(value)):
                found[col] = (value.strip(), i + 2)
                break
    return found


def pick_x_column(df, name=None):
    """The position column of a profile: the one given, else the one whose name has a
    position word as a whole word, else the first numeric column."""
    found = mx.choose_x_column(list(df.columns), _numeric_columns(df), name)
    return found if found is not None else pick_column(df, None)


def _as_floats(column):
    """A column as floats; in a text column the cells are read as mx.is_number_cell expects."""
    if _is_number_column(column):
        return np.asarray(column, dtype=float)
    return np.array([mx.read_number(v) for v in column], dtype=float)


def xy(df, x_col, y_col):
    x = _as_floats(df[x_col])
    y = _as_floats(df[y_col])
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def wt_to_at(w_pct, base, solute):
    """wt% of solute (balance base) -> at% of solute."""
    ms, mb = mx.ATOMIC_MASS[solute], mx.ATOMIC_MASS[base]
    w = np.asarray(w_pct, dtype=float)
    ns = w / ms
    nb = (100.0 - w) / mb
    return 100.0 * ns / (ns + nb)


def plateaus(c):
    n = max(3, len(c) // 100)
    return float(np.median(c[:n])), float(np.median(c[-n:]))


# ── erf ─────────────────────────────────────────────────────────────────────

def fit_erf(x, c, t, c_left=None, c_right=None):
    """Least squares for D and x0; the plateaus c_l and c_r are fitted too unless given
    (start values: medians of the first and last 1 % of the points). Returns a dict
    with D, D_ci95 (half width of the 95 % interval), x0, rmse, r2."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    cl0, cr0 = plateaus(c)
    fixed = (c_left, c_right)
    cl0 = cl0 if c_left is None else c_left
    cr0 = cr0 if c_right is None else c_right
    mid = 0.5 * (cl0 + cr0)
    i_mid = int(np.argmin(np.abs(c - mid)))
    span = x[-1] - x[0]
    free = [i for i, v in enumerate(fixed) if v is None]

    def unpack(p):
        x0, s = p[0], p[1]
        ends = [cl0, cr0]
        for j, i in enumerate(free):
            ends[i] = p[2 + j]
        return x0, s, ends[0], ends[1]

    def model_p(xx, *p):
        x0, s, cl, cr = unpack(p)
        return cr + 0.5 * (cl - cr) * erfc((xx - x0) / s)

    p0 = [x[i_mid], span / 10] + [(cl0, cr0)[i] for i in free]
    lo = [x[0], span * 1e-6] + [-np.inf] * len(free)
    hi = [x[-1], 10 * span] + [np.inf] * len(free)
    popt, pcov = optimize.curve_fit(model_p, x, c, p0=p0, bounds=(lo, hi), maxfev=20000)
    x0, s, cl, cr = unpack(popt)
    s_err = math.sqrt(max(pcov[1, 1], 0.0))
    D = s * s / (4 * t)
    dD = s / (2 * t) * s_err
    n = len(x)
    tq = stats.t.ppf(0.975, max(n - len(popt), 1))
    resid = c - model_p(x, *popt)
    ss_tot = float(np.sum((c - c.mean()) ** 2))
    return {"D_m2_s": D, "D_ci95_m2_s": tq * dD, "x0_m": x0,
            "x0_ci95_m": tq * math.sqrt(max(pcov[0, 0], 0.0)), "c_left": cl, "c_right": cr,
            "rmse": float(np.sqrt(np.mean(resid ** 2))),
            "r2": 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else None,
            "model": lambda xx: model_p(xx, *popt)}


# ── Boltzmann-Matano ────────────────────────────────────────────────────────

def matano(x, c, t, smooth=0.05, frac=(0.1, 0.9), n_grid=17):
    """Boltzmann-Matano on one profile. The data are resampled to a uniform grid and
    smoothed with a Savitzky-Golay filter (window = smooth * N, cubic); dc/dx comes from
    the same filter. Returns x_M, plateaus, the pointwise table and D on a c' grid."""
    x = np.asarray(x, float)
    c = np.asarray(c, float)
    n = len(x)
    xu = np.linspace(x[0], x[-1], n)
    cu = np.interp(xu, x, c)
    dx = xu[1] - xu[0]
    win = int(round(smooth * n))
    win = max(5, win + 1 - win % 2)
    win = min(win, n - 1 - (n % 2 == 0))
    if smooth > 0:
        cs = savgol_filter(cu, win, 3)
        dcdx = savgol_filter(cu, win, 3, deriv=1, delta=dx)
    else:
        cs = cu
        dcdx = np.gradient(cu, dx)
    cl, cr = plateaus(c)
    step = cl - cr
    if abs(step) <= 1e-12 * max(abs(cl), abs(cr), 1.0):
        raise ValueError("the profile has no step between its two ends")
    # Matano plane: the area condition is linear in x_M (its derivative is c_l - c_r).
    area_right = float(np.trapezoid(cs - cr, xu))
    x_m = xu[0] + area_right / step
    # I_i = int_{c_r}^{c_i} (x - x_M) dc = int_{x_N}^{x_i} (x - x_M) dc/dx dx
    g = (xu - x_m) * dcdx
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * dx)])
    integral = cum - cum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        D = -integral / (2.0 * t * dcdx)
    u = (cs - cr) / step
    sel = (u >= frac[0]) & (u <= frac[1])
    table = {"x": xu[sel], "c": cs[sel], "u": u[sel], "dcdx": dcdx[sel], "D": D[sel]}
    # D on an even c' grid between frac[0] and frac[1] of the step
    # u_full/D_full: the monotone central part only, so that interpolation in u is unique
    lo_i, hi_i = _central_range(u)
    u_grid = np.linspace(frac[0], frac[1], n_grid)
    d_grid = interp_on_u(u[lo_i:hi_i], D[lo_i:hi_i], u_grid)
    return {"x_M": float(x_m), "c_left": cl, "c_right": cr, "window": win, "table": table, "t": t,
            "u_full": u[lo_i:hi_i], "D_full": D[lo_i:hi_i],
            "u_grid": u_grid, "c_grid": cr + u_grid * step, "D_grid": d_grid,
            "x_u": xu, "c_smooth": cs}


def _central_range(u):
    """Index range around u = 0.5 over which u is strictly monotone."""
    i = int(np.argmin(np.abs(u - 0.5)))
    sign = np.sign(np.gradient(u)[i]) or 1.0
    du = np.diff(u) * sign
    lo = i
    while lo > 0 and du[lo - 1] > 0:
        lo -= 1
    hi = i
    while hi < len(du) and du[hi] > 0:
        hi += 1
    return lo, hi + 1


def interp_on_u(u, values, u_grid):
    """Interpolate values(u) at u_grid; u need not be sorted (the profile may run either way)."""
    if len(u) < 2:
        return np.full(len(u_grid), np.nan)
    order = np.argsort(u)
    return np.interp(u_grid, u[order], values[order], left=np.nan, right=np.nan)


def matano_mean(result, avg_range=None, n=9):
    """Mean D over an even grid of n c' values: avg_range (lo, hi) in the units of the
    analysed c, or 10..90 % of the step. Returns (mean, c values, D values)."""
    cl, cr = result["c_left"], result["c_right"]
    if avg_range:
        lo, hi = avg_range
    else:
        lo, hi = sorted((cr + 0.1 * (cl - cr), cr + 0.9 * (cl - cr)))
    c_pts = np.linspace(lo, hi, n)
    u_pts = (c_pts - cr) / (cl - cr)
    d = interp_on_u(result["u_full"], result["D_full"], u_pts)
    return float(np.nanmean(d)), c_pts, d


# ── layer growth and Arrhenius ──────────────────────────────────────────────

def fit_layer(t, w, dx_cu=None):
    """w^2 = k t through the origin, unweighted. Returns k (m^2/s) with its standard error, R^2
    (centred), the exponent of w against t (layer_exponent) and D = k/(24 dx_Cu). The 24 holds
    for an A2B/AB/AB2 couple with a linear gradient and no starting layer; dx_Cu is a fraction."""
    t = np.asarray(t, float)
    w2 = np.asarray(w, float) ** 2
    k = float(np.sum(w2 * t) / np.sum(t * t))
    resid = w2 - k * t
    ss_tot = float(np.sum((w2 - w2.mean()) ** 2))
    r2 = 1 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else None
    n = len(t)
    k_se = math.sqrt(float(np.sum(resid ** 2)) / max(n - 1, 1) / float(np.sum(t * t))) if n > 1 else None
    out = {"k_m2_s": k, "k_se_m2_s": k_se, "r2": r2, "n": n}
    out.update(layer_exponent(t, w))
    if dx_cu:
        out["D_m2_s"] = k / (24.0 * dx_cu)
        out["D_se_m2_s"] = None if k_se is None else k_se / (24.0 * dx_cu)
    return out


EXPONENT_WARNING = ("the width does not grow with the square root of time within the scatter of "
                    "the data, so k = w^2/t changes with the times used and D from it is doubtful")


def layer_exponent(t, w):
    """Exponent n of w = a t^n from a straight line through ln w against ln t, with its
    standard error and the 95 % interval (t distribution, n_points - 2 degrees of freedom).
    Needs three different times; else the exponent is None and `exponent_note` says why.
    `exponent_half_in_ci95` is False when 0.5 lies outside the interval; `exponent_warning`
    then holds the sentence that says what that means."""
    t = np.asarray(t, float)
    w = np.asarray(w, float)
    ok = np.isfinite(t) & np.isfinite(w) & (t > 0) & (w > 0)
    left_out = int(len(t) - np.count_nonzero(ok))
    t, w = t[ok], w[ok]
    out = {"exponent": None, "exponent_se": None, "exponent_ci95": None, "exponent_n": int(len(t)),
           "exponent_left_out": left_out,
           "exponent_half_in_ci95": None, "exponent_warning": None, "exponent_note": None}
    if len(np.unique(t)) < 3:
        out["exponent_note"] = "no exponent can be given: fewer than three different times"
        return out
    lt, lw = np.log(t), np.log(w)
    res = stats.linregress(lt, lw)
    se = float(res.stderr)
    if not math.isfinite(se):
        # the same width at every time: scipy gives nan; the scatter around the line is 0
        resid = lw - (res.intercept + res.slope * lt)
        se = math.sqrt(float(np.sum(resid ** 2)) / (len(t) - 2) / float(np.sum((lt - lt.mean()) ** 2)))
    half = float(stats.t.ppf(0.975, len(t) - 2)) * se
    n = float(res.slope)
    out.update(exponent=n, exponent_se=se, exponent_ci95=[n - half, n + half])
    # 1e-9 keeps rounding noise in exact data from counting as a difference from 0.5
    inside = abs(n - 0.5) <= max(half, 1e-9)
    out["exponent_half_in_ci95"] = bool(inside)
    if not inside:
        out["exponent_warning"] = EXPONENT_WARNING
    return out


def fit_arrhenius(T, D):
    """ln D against 1/T. Returns Q (kJ/mol) and D0 (m^2/s) with standard errors."""
    T = np.asarray(T, float)
    D = np.asarray(D, float)
    if len(T) < 2:
        raise ValueError("an Arrhenius fit needs at least two temperatures")
    xinv = 1.0 / T
    y = np.log(D)
    res = stats.linregress(xinv, y)
    n = len(T)
    q = -res.slope * R_GAS / 1000.0
    se_ok = n > 2
    return {"Q_kJ_mol": q, "Q_se_kJ_mol": res.stderr * R_GAS / 1000.0 if se_ok else None,
            "D0_m2_s": math.exp(res.intercept),
            "D0_se_m2_s": math.exp(res.intercept) * res.intercept_stderr if se_ok else None,
            "ln_D0": res.intercept, "r2": res.rvalue ** 2, "n": n}


# ── synthetic profiles for the checks ───────────────────────────────────────

def synthetic_erf(D=1e-12, t=3600.0, noise=0.01, n=401, length=1e-3, seed=1):
    x = np.linspace(0, length, n)
    c = 0.5 * erfc((x - length / 2) / (2 * math.sqrt(D * t)))
    rng = np.random.default_rng(seed)
    return x, c + noise * rng.standard_normal(n)


def synthetic_matano(D0=1e-13, t=3600.0, nx=801, length=1e-3, r=1.0):
    """Profile from the own diffusion solver with D(c) = D0 exp(3c), Crank-Nicolson."""
    try:
        from . import meso_diffusion as md
    except ImportError:
        import meso_diffusion as md
    params = {"length": length, "nx": nx, "time": t, "D": f"expr:{D0!r}*exp(3*c)",
              "scheme": "cn", "bc": "noflux", "init": "step", "c_left": 1.0, "c_right": 0.0,
              "r": r, "dt": None}
    x, dx, c0, Dfun, d_max, dt, Nt = md.setup(params)
    out = md.simulate(c0, dx, Dfun, dt, Nt, "cn", "noflux")
    return x, out["c"], (Nt - 1) * dt


def check_matano_synthetic(D0=1e-13, t=3600.0, nx=801, smooth=0.05, tol=0.10):
    x, c, t_end = synthetic_matano(D0, t, nx)
    res = matano(x, c, t_end, smooth=smooth)
    truth = D0 * np.exp(3 * res["c_grid"])
    rel = np.abs(res["D_grid"] / truth - 1)
    worst = float(np.nanmax(rel))
    return mc.spec("matano_synthetic_max_rel_error", worst, lo=0.0, hi=tol,
                   note=f"D(c) = {D0:g}*exp(3c), c' = 0.1..0.9, {nx} points, smooth {smooth}"), res


def check_erf_synthetic(D=1e-12, t=3600.0, noise=0.01, tol=0.03, seed=1):
    x, c = synthetic_erf(D, t, noise, seed=seed)
    fit = fit_erf(x, c, t)
    rel = abs(fit["D_m2_s"] / D - 1)
    return mc.spec("erf_synthetic_rel_error", rel, lo=0.0, hi=tol,
                   note=f"erf profile D = {D:g} m2/s with {noise:.0%} noise"), fit


# ── run ─────────────────────────────────────────────────────────────────────

def _plot(path, draw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import io

    fig, axes = draw(plt)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    mc.simrun.write_bytes(path, buf.getvalue())


def run(params, data_path, outdir="."):
    method = params["method"]
    if method == "erf":
        return _run_erf(params, data_path, outdir)
    if method == "matano":
        return _run_matano(params, data_path, outdir)
    if method == "layer":
        return _run_layer(params, data_path, outdir)
    if method == "arrhenius":
        return _run_arrhenius(params, data_path, outdir)
    raise ValueError(f"unknown method {method!r}")


def _profile(params, df):
    x_col = pick_x_column(df, params.get("x_col"))
    c_col = pick_column(df, params.get("c_col"), after=x_col)
    x, c_raw = xy(df, x_col, c_col)
    x = x * mx.LENGTH_UNITS[params.get("unit_x") or "m"]
    c = c_raw
    if params.get("to_atpct"):
        base, solute = mx.parse_pair(params["to_atpct"])
        c = wt_to_at(c_raw, base, solute)
    return x, c, c_raw, x_col, c_col


def _run_erf(params, data_path, outdir):
    tables = read_tables(data_path, params.get("sheet"))
    name, df = next(iter(tables.items()))
    x, c, _, x_col, c_col = _profile(params, df)
    t = params["times_s"][0]
    fit = fit_erf(x, c, t)
    values = {k: v for k, v in fit.items() if k != "model"}
    values.update({"sheet": name, "x_col": x_col, "c_col": c_col, "t_s": t, "n_points": len(x)})
    checks = [mc.spec("fit_r2", fit["r2"], lo=0.0, warn_lo=0.99, note="R^2 of the erf fit"),
              mc.spec("D_rel_ci95", fit["D_ci95_m2_s"] / fit["D_m2_s"], lo=0.0, warn_hi=0.2,
                      note="half width of the 95 % interval relative to D")]
    mc.write_csv(os.path.join(outdir, "fit_profile.csv"), ["x_m", "c", "c_fit"],
                 zip(x, c, fit["model"](x)))

    def draw(plt):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(x * 1e6, c, ".", ms=3, label="data")
        ax.plot(x * 1e6, fit["model"](x), "r-", label=f"erf fit, D = {fit['D_m2_s']:.3g} m²/s")
        ax.set_xlabel("x in µm")
        ax.set_ylabel(c_col)
        ax.legend()
        return fig, ax

    _plot(os.path.join(outdir, "fit.png"), draw)
    return values, checks, {"table": "fit_profile.csv", "plot": "fit.png"}


def _run_matano(params, data_path, outdir):
    tables = read_tables(data_path, params.get("sheet"))
    times = params["times_s"]
    temps = params.get("temperatures_K") or []
    if len(times) == 1 and len(tables) > 1:
        raise ValueError(f"{len(tables)} sheets need {len(tables)} times (--time T1 T2 ...)")
    if len(times) != len(tables):
        raise ValueError(f"{len(tables)} sheet(s) but {len(times)} time(s)")
    if temps and len(temps) != len(tables):
        raise ValueError(f"{len(tables)} sheet(s) but {len(temps)} temperature(s)")
    smooth = float(params.get("smooth", 0.05))
    avg = params.get("avg_range")
    per_sheet = []
    rows = []
    grid_rows = []
    checks = []
    results = []
    for i, (name, df) in enumerate(tables.items()):
        x, c, c_raw, x_col, c_col = _profile(params, df)
        res = matano(x, c, times[i], smooth=smooth)
        avg_conv = None
        if avg:
            lo, hi = avg
            if params.get("to_atpct"):
                base, solute = mx.parse_pair(params["to_atpct"])
                lo, hi = (float(v) for v in wt_to_at(np.array([lo, hi]), base, solute))
            avg_conv = (lo, hi)
        d_mean, c_pts, d_pts = matano_mean(res, avg_conv)
        entry = {"sheet": name, "t_s": times[i], "T_K": temps[i] if temps else None,
                 "x_M_m": res["x_M"], "c_left": res["c_left"], "c_right": res["c_right"],
                 "D_mean_m2_s": d_mean, "window_points": res["window"], "x_col": x_col,
                 "c_col": c_col, "n_points": len(x),
                 "avg_range": list(avg_conv) if avg_conv else None}
        per_sheet.append(entry)
        results.append((name, res, c_pts, d_pts))
        for xx, cc, uu, gg, dd in zip(*(res["table"][k] for k in ("x", "c", "u", "dcdx", "D"))):
            rows.append((name, xx, cc, uu, gg, dd))
        for cc, dd in zip(c_pts, d_pts):
            grid_rows.append((name, cc, dd))
        bad = float(np.mean(~(res["table"]["D"] > 0))) if len(res["table"]["D"]) else 1.0
        checks.append(mc.spec(f"D_positive[{name}]", 1.0 - bad, lo=0.9, warn_lo=1.0,
                              note="share of points with D > 0 between 10 and 90 % of the step"))
        inside = x[0] < res["x_M"] < x[-1]
        checks.append(mc.spec(f"matano_plane_inside[{name}]", 1.0 if inside else 0.0, lo=1.0,
                              note=f"x_M = {res['x_M'] * 1e6:.1f} µm"))
    c_unit = "at%" if params.get("to_atpct") else (per_sheet[0]["c_col"])
    mc.write_csv(os.path.join(outdir, "matano_table.csv"),
                 ["sheet", "x_m", "c", "u", "dcdx_per_m", "D_m2_s"], rows)
    mc.write_csv(os.path.join(outdir, "matano_grid.csv"), ["sheet", "c", "D_m2_s"], grid_rows)
    values = {"sheets": per_sheet, "c_unit": c_unit, "smooth": smooth}
    outputs = {"table": "matano_table.csv", "grid": "matano_grid.csv", "plot": "fit.png"}
    arr = None
    if temps and len(per_sheet) >= 2:
        arr = fit_arrhenius([e["T_K"] for e in per_sheet], [e["D_mean_m2_s"] for e in per_sheet])
        values["arrhenius"] = arr
        checks.append(mc.spec("Q_positive", arr["Q_kJ_mol"], unit="kJ/mol", lo=0.0))
        checks.append(mc.spec("arrhenius_r2", arr["r2"], lo=0.0, warn_lo=0.95))

    def draw(plt):
        fig, axes = plt.subplots(1, 3 if arr else 2, figsize=(14 if arr else 10, 4.5))
        for name, res, c_pts, d_pts in results:
            axes[0].plot(res["x_u"] * 1e6, res["c_smooth"], label=name)
            axes[0].axvline(res["x_M"] * 1e6, ls="--", lw=0.8, color="grey")
            axes[1].semilogy(res["table"]["c"], np.where(res["table"]["D"] > 0, res["table"]["D"], np.nan),
                             lw=1, label=name)
        axes[0].set_xlabel("x in µm")
        axes[0].set_ylabel(f"c in {c_unit}")
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel(f"c in {c_unit}")
        axes[1].set_ylabel("D in m²/s")
        if arr:
            T = np.array([e["T_K"] for e in per_sheet])
            D = np.array([e["D_mean_m2_s"] for e in per_sheet])
            axes[2].plot(1e4 / T, np.log(D), "o")
            tt = np.linspace(T.min(), T.max(), 50)
            axes[2].plot(1e4 / tt, arr["ln_D0"] - arr["Q_kJ_mol"] * 1000 / (R_GAS * tt), "r-",
                         label=f"Q = {arr['Q_kJ_mol']:.0f} kJ/mol")
            axes[2].set_xlabel("10⁴/T in 1/K")
            axes[2].set_ylabel("ln(D / (m²/s))")
            axes[2].legend()
        return fig, axes

    _plot(os.path.join(outdir, "fit.png"), draw)
    return values, checks, outputs


def _run_layer(params, data_path, outdir):
    tables = read_tables(data_path, params.get("sheet"))
    name, df = next(iter(tables.items()))
    t_col, w_col = pick_layer_columns(df, params.get("t_col"), params.get("w_col"))
    (unit_t, src_t), (unit_w, src_w) = mx.layer_units(params, t_col, w_col)
    t, w = xy(df, t_col, w_col)
    mx.check_layer_times(t, t_col)
    t = t * mx.parse_time("1" + unit_t)
    w = w * mx.LENGTH_UNITS[unit_w]
    fit = fit_layer(t, w, params.get("dx_cu"))
    values = dict(fit, sheet=name, t_col=t_col, w_col=w_col, unit_t=unit_t, unit_t_source=src_t,
                  unit_w=unit_w, unit_w_source=src_w)
    checks = [mc.spec("fit_r2", fit["r2"], warn_lo=0.95,
                      note="R^2 of the line w^2 = k t (centred); it shows the scatter around the "
                           "line, see the exponent for the square-root law")]
    if fit["exponent"] is None:
        checks.append(mc.spec("exponent", None, note=fit["exponent_note"]))
    else:
        half = max(fit["exponent_ci95"][1] - fit["exponent"], 1e-9)
        checks.append(mc.spec("exponent", fit["exponent"], warn_lo=0.5 - half, warn_hi=0.5 + half,
                              note="warns when 0.5 is outside the 95 % interval"))
    if not params.get("dx_cu"):
        checks.append(mc.spec("D_from_layer", None, note="give --dx-cu for D = w^2/(24 dx_Cu t)"))
    mc.write_csv(os.path.join(outdir, "layer_table.csv"), ["t_s", "w_m", "w2_m2", "w2_fit_m2"],
                 zip(t, w, w ** 2, fit["k_m2_s"] * t))

    def draw(plt):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(t, w ** 2 * 1e12, "o", label="data")
        tt = np.linspace(0, t.max(), 50)
        ax.plot(tt, fit["k_m2_s"] * tt * 1e12, "r-", label=f"w² = k t, k = {fit['k_m2_s']:.3g} m²/s")
        ax.set_xlabel("t in s")
        ax.set_ylabel("w² in µm²")
        ax.legend()
        return fig, ax

    _plot(os.path.join(outdir, "fit.png"), draw)
    return values, checks, {"table": "layer_table.csv", "plot": "fit.png"}


def _run_arrhenius(params, data_path, outdir):
    tables = read_tables(data_path, params.get("sheet"))
    name, df = next(iter(tables.items()))
    t_col = pick_column(df, params.get("T_col"), hint="t")
    d_col = pick_column(df, params.get("D_col"), after=t_col)
    T, D = xy(df, t_col, d_col)
    if (params.get("unit_T") or "K") == "C":
        T = T + 273.15
    fit = fit_arrhenius(T, D)
    values = dict(fit, sheet=name, T_col=t_col, D_col=d_col)
    checks = [mc.spec("Q_positive", fit["Q_kJ_mol"], unit="kJ/mol", lo=0.0),
              mc.spec("fit_r2", fit["r2"], warn_lo=0.95)]
    mc.write_csv(os.path.join(outdir, "arrhenius_table.csv"), ["T_K", "inv_T", "D_m2_s", "ln_D"],
                 zip(T, 1 / T, D, np.log(D)))

    def draw(plt):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(1e4 / T, np.log(D), "o")
        tt = np.linspace(T.min(), T.max(), 50)
        ax.plot(1e4 / tt, fit["ln_D0"] - fit["Q_kJ_mol"] * 1000 / (R_GAS * tt), "r-",
                label=f"Q = {fit['Q_kJ_mol']:.1f} kJ/mol")
        ax.set_xlabel("10⁴/T in 1/K")
        ax.set_ylabel("ln(D / (m²/s))")
        ax.legend()
        return fig, ax

    _plot(os.path.join(outdir, "fit.png"), draw)
    return values, checks, {"table": "arrhenius_table.csv", "plot": "fit.png"}
