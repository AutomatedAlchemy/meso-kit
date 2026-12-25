"""1D diffusion dc/dt = d/dx (D(c) dc/dx) with explicit, implicit and Crank-Nicolson steps.

Notation as in common lecture scripts for explicit and implicit Euler: dt time step, T total
time, Nt = int(T/dt + 1e-9) + 1 time points, t_i = i*dt, and
r = D*dt/dx^2. For constant D the explicit step is
    c_i(new) = c_i + r*(c_(i+1) - 2*c_i + c_(i-1)),
the same update rule as y[i+1] = y[i]*(1 - 10*dt) of a plain explicit Euler script for one Fourier mode.
D is taken at half points, D_(i+1/2) = D((c_i + c_(i+1))/2); implicit steps use D from
the previous step.
"""
from __future__ import annotations

import math
import os

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import erf

try:
    from . import meso_common as mc
    from . import meso_expr as mx
except ImportError:
    import meso_common as mc
    import meso_expr as mx

THETA = {"explicit": 0.0, "implicit": 1.0, "cn": 0.5}
UNSTABLE_LIMIT = 2.0      # blow-up: max|c| above this
OVERSHOOT_TOL = 1e-3      # overshoot: c leaves the range of the start by this fraction of it
MONOTONE_TOL = 1e-9       # non-monotone: a neighbour difference against the start's direction above this fraction of the range
FREEZE_LIMIT = 1e30       # stop updating a diverged profile (keeps float32 finite); no values after
NP_FUNCS = {"exp": np.exp, "log": np.log, "sqrt": np.sqrt}
REFERENCE_NOTE = {"fixed": "erf with mirror images for fixed ends (exact on the finite bar)",
                  "noflux": "erf with mirror images for zero flux at both ends (exact on the finite bar)"}
SCHEME_NAME = {"explicit": ("explicit", "explizit"), "implicit": ("implicit", "implizit"),
               "cn": ("Crank-Nicolson", "Crank-Nicolson")}
FILM_UNSTABLE_FACTOR = 2   # unstable explicit run: film frames up to this multiple of the blow-up step


def d_function(text):
    """D(c) from a number or an 'expr:' string; returns f(c) for numpy arrays."""
    f = mx.compile_expr(str(text), NP_FUNCS)

    def D(c):
        value = f(np.asarray(c, dtype=float))
        return np.broadcast_to(np.asarray(value, dtype=float), np.shape(c)).copy()

    return D


def grid(length, nx):
    x = np.linspace(0.0, float(length), int(nx))
    return x, float(length) / (int(nx) - 1)


def initial_profile(init, x, c_left=1.0, c_right=0.0, slab_width=None, data=None):
    """step: c_left left of the middle, c_right right of it, the mean at the middle.
    slab: c_left within slab_width (default L/5) around the middle, c_right outside.
    file: data = (x_data, c_data) interpolated, or c_data with len(x) values."""
    length = x[-1] - x[0]
    mid = x[0] + 0.5 * length
    tol = 1e-9 * length
    if init == "step":
        c = np.where(x < mid - tol, c_left, c_right).astype(float)
        c[np.abs(x - mid) <= tol] = 0.5 * (c_left + c_right)
        return c
    if init == "slab":
        w = slab_width if slab_width else length / 5.0
        a, b = mid - w / 2, mid + w / 2
        c = np.where((x > a + tol) & (x < b - tol), c_left, c_right).astype(float)
        c[(np.abs(x - a) <= tol) | (np.abs(x - b) <= tol)] = 0.5 * (c_left + c_right)
        return c
    if init == "file":
        xd, cd = data
        if xd is None:
            if len(cd) != len(x):
                raise ValueError(f"the profile file has {len(cd)} values, the grid {len(x)}")
            return np.asarray(cd, dtype=float).copy()
        order = np.argsort(xd)
        return np.interp(x, np.asarray(xd)[order], np.asarray(cd)[order])
    raise ValueError(f"unknown init {init!r}")


def read_profile_file(path):
    """Two numeric columns (x in m, c) or one column (c per grid point); comma,
    semicolon, tab or space separated. Header lines, comments and empty lines are skipped; a
    line with text after the first row of numbers is a TableError."""
    rows = mx.read_numeric_rows(path)
    width = min(len(r) for r in rows)
    arr = np.array([r[:width] for r in rows])
    if width == 1:
        return None, arr[:, 0]
    return arr[:, 0], arr[:, 1]


def half_point_D(c, D):
    return D(0.5 * (c[:-1] + c[1:]))


def operator_bands(Dh, dx, bc):
    """Tridiagonal A with (A c)_i = (Dh_i (c_(i+1)-c_i) - Dh_(i-1) (c_i-c_(i-1)))/dx^2.
    Returns (lower, main, upper), each of length n (lower[0], upper[-1] unused).
    Rows 0 and n-1: zero for fixed, the mirrored half cell for noflux."""
    n = len(Dh) + 1
    k = Dh / dx ** 2
    lower = np.zeros(n)
    main = np.zeros(n)
    upper = np.zeros(n)
    lower[1:-1] = k[:-1]
    upper[1:-1] = k[1:]
    main[1:-1] = -(k[:-1] + k[1:])
    if bc == "noflux":
        main[0], upper[0] = -2 * k[0], 2 * k[0]
        main[-1], lower[-1] = -2 * k[-1], 2 * k[-1]
    return lower, main, upper


def apply_bands(bands, c):
    lower, main, upper = bands
    out = main * c
    out[1:] += lower[1:] * c[:-1]
    out[:-1] += upper[:-1] * c[1:]
    return out


def step(c, dt, dx, D, scheme, bc):
    """One time step. Explicit: c + dt*A c. Implicit/CN: (I - th dt A) c' = c + (1-th) dt A c."""
    theta = THETA[scheme]
    bands = operator_bands(half_point_D(c, D), dx, bc)
    rhs = c + (1.0 - theta) * dt * apply_bands(bands, c) if theta < 1 else c.copy()
    if theta == 0.0:
        new = rhs
    else:
        lower, main, upper = bands
        n = len(c)
        ab = np.zeros((3, n))
        ab[0, 1:] = -theta * dt * upper[:-1]
        ab[1, :] = 1.0 - theta * dt * main
        ab[2, :-1] = -theta * dt * lower[1:]
        new = solve_banded((1, 1), ab, rhs)
    if bc == "fixed":
        new[0], new[-1] = c[0], c[-1]
    return new


def trapz_mass(c, dx):
    return float(dx * (c.sum() - 0.5 * (c[0] + c[-1])))


def _init_pieces(x, init, c_left, c_right, slab_width=None):
    """The step or slab start as constant pieces (p, q, value) covering [x0, x1]."""
    x0, x1 = float(x[0]), float(x[-1])
    mid = x0 + 0.5 * (x1 - x0)
    if init == "step":
        return [(x0, mid, c_left), (mid, x1, c_right)]
    w = slab_width if slab_width else (x1 - x0) / 5.0
    return [(x0, mid - w / 2, c_right), (mid - w / 2, mid + w / 2, c_left), (mid + w / 2, x1, c_right)]


def _heat_linear(x, s, p, q, alpha, beta):
    """Free-space heat solution at x of the start alpha + beta*y on [p, q] (zero outside),
    s = 2 sqrt(D t)."""
    up, uq = (x - p) / s, (x - q) / s
    return ((alpha + beta * x) * 0.5 * (erf(up) - erf(uq))
            + beta * s / (2.0 * math.sqrt(math.pi)) * (np.exp(-up * up) - np.exp(-uq * uq)))


def erf_reference(x, t, D, init, c_left, c_right, slab_width=None, bc="infinite"):
    """Exact solution for constant D and a step or slab start, by the method of images.

    bc "infinite": the plain erf solution of an unbounded bar.
    bc "noflux": zero flux at x0 and x1, the start mirrored at both ends (period 2L).
    bc "fixed": both ends keep their start values; c = linear steady state + v, where v
    (zero at both ends) is the start minus that line, extended oddly (period 2L).
    The images reach 6 diffusion lengths beyond the bar, so the sum is exact to
    rounding for any t."""
    if t <= 0:
        return initial_profile(init, x, c_left, c_right, slab_width)
    x = np.asarray(x, dtype=float)
    s = 2.0 * math.sqrt(D * t)
    pieces = _init_pieces(x, init, c_left, c_right, slab_width)
    if bc == "infinite":
        x0, x1 = float(x[0]), float(x[-1])
        ext = [(-np.inf if p == x0 else p, np.inf if q == x1 else q, v) for p, q, v in pieces]
        return sum(_heat_linear(x, s, p, q, v, 0.0) for p, q, v in ext)
    x0, x1 = float(x[0]), float(x[-1])
    length = x1 - x0
    xr = x - x0                                   # bar on [0, length]
    n_img = int(math.ceil(6.0 * s / (2.0 * length))) + 1
    out = np.zeros_like(xr)
    if bc == "noflux":
        for k in range(-n_img, n_img + 1):
            sh = 2.0 * k * length
            for p, q, v in pieces:
                p, q = p - x0, q - x0
                out += _heat_linear(xr, s, p + sh, q + sh, v, 0.0)
                out += _heat_linear(xr, s, -q + sh, -p + sh, v, 0.0)
        return out
    if bc == "fixed":
        a_end, b_end = pieces[0][2], pieces[-1][2]
        slope = (b_end - a_end) / length
        for k in range(-n_img, n_img + 1):
            sh = 2.0 * k * length
            for p, q, v in pieces:
                p, q = p - x0, q - x0
                alpha = v - a_end                 # v(y) = alpha - slope*y on [p, q]
                out += _heat_linear(xr, s, p + sh, q + sh, alpha + slope * sh, -slope)
                # odd image: -v(-(y - sh)) = -alpha - slope*(y - sh) on [-q + sh, -p + sh]
                out += _heat_linear(xr, s, -q + sh, -p + sh, -alpha + slope * sh, -slope)
        return a_end + slope * xr + out
    raise ValueError(f"unknown bc {bc!r}")


def direction_known(c0):
    """True when the start is monotone, so first_nonmonotone_step means something."""
    c0 = np.asarray(c0, dtype=float)
    span = float(c0.max() - c0.min()) or 1.0
    return monotone_direction(c0, MONOTONE_TOL * span) is not None


def time_steps(T, dt):
    """Nt = int(T/dt) + 1 time points as in the lecture scripts (small guard against
    float round-down, e.g. 0.3/0.1)."""
    return int(T / dt + 1e-9) + 1


def monotone_direction(c, tol):
    """+1 when c never falls, -1 when it never rises (neighbour differences against that
    direction at most tol), None when it does both or is constant."""
    d = np.diff(c)
    if not np.any(np.abs(d) > tol):
        return None
    if np.all(d >= -tol):
        return 1
    if np.all(d <= tol):
        return -1
    return None


def simulate(c0, dx, D, dt, Nt, scheme, bc, snap_steps=(), curve_every=1):
    """Run Nt-1 steps. Returns dict with c (final), snapshots {step: c}, curve rows
    (step, max|c|, mass; both None from the freeze step on), first_nonmonotone_step
    (first step at which a start that was monotone is no longer monotone; None when the
    start is not monotone), first_overshoot_step (first step with c outside the range of
    c0 by more than OVERSHOOT_TOL of that range), blow_up_step (first step with
    max|c| > 2) and frozen_step (each or None).

    A profile with max|c| above FREEZE_LIMIT (or not finite) is not updated any more;
    from that step on the solver has no values, and snapshots stop there."""
    c = np.asarray(c0, dtype=float).copy()
    lo0, hi0 = float(c.min()), float(c.max())
    span = (hi0 - lo0) if hi0 > lo0 else 1.0
    tol = OVERSHOOT_TOL * span
    mono_tol = MONOTONE_TOL * span
    direction = monotone_direction(c, mono_tol)
    first_nonmonotone = None
    snaps = {}
    want = set(int(s) for s in snap_steps)
    curve = []
    first_overshoot = None
    blow_up = None
    frozen_at = None
    for n in range(Nt):
        if frozen_at is None and n in want:
            snaps[n] = c.copy()
        if n % curve_every == 0 or n == Nt - 1:
            if frozen_at is None:
                curve.append((n, float(np.max(np.abs(c))), trapz_mass(c, dx)))
            else:
                curve.append((n, None, None))
        if n == Nt - 1:
            break
        if frozen_at is None:
            c = step(c, dt, dx, D, scheme, bc)
            peak = float(np.max(np.abs(c)))
            finite = bool(np.isfinite(peak))
            if (direction is not None and first_nonmonotone is None
                    and (not finite or monotone_direction(c, mono_tol) != direction)):
                first_nonmonotone = n + 1
            if first_overshoot is None and (not finite or float(np.nanmin(c)) < lo0 - tol
                                            or float(np.nanmax(c)) > hi0 + tol):
                first_overshoot = n + 1
            if blow_up is None and (peak > UNSTABLE_LIMIT or not finite):
                blow_up = n + 1
            if not finite or peak > FREEZE_LIMIT:
                frozen_at = n + 1
    return {"c": c, "snapshots": snaps, "curve": curve, "first_nonmonotone_step": first_nonmonotone,
            "first_overshoot_step": first_overshoot,
            "blow_up_step": blow_up, "frozen_step": frozen_at}


def setup(params, profile_data=None):
    """Grid, initial profile, D, dt and Nt from the job parameters."""
    x, dx = grid(params["length"], params["nx"])
    init = params["init"]
    c0 = initial_profile(init, x, params["c_left"], params["c_right"],
                         params.get("slab_width"), profile_data)
    D = d_function(params["D"])
    cs = np.linspace(float(c0.min()), float(c0.max()), 101)
    d_max = float(np.max(D(cs)))
    d_min = float(np.min(D(cs)))
    if not np.isfinite(d_max) or d_min < 0 or d_max <= 0:
        raise ValueError(f"D(c) must be finite and positive on [{cs[0]}, {cs[-1]}]; "
                         f"got {d_min:.3g} .. {d_max:.3g}")
    if params.get("dt"):
        dt = float(params["dt"])
    else:
        dt = float(params.get("r") or 0.4) * dx ** 2 / d_max
    Nt = time_steps(float(params["time"]), dt)
    return x, dx, c0, D, d_max, dt, Nt


def run(params, outdir=".", profile_data=None):
    """Full solver run with film/ and summary values. Returns (values, checks, outputs)."""
    x, dx, c0, D, d_max, dt, Nt = setup(params, profile_data)
    scheme, bc = params["scheme"], params["bc"]
    n_steps = Nt - 1
    r = d_max * dt / dx ** 2
    const_D = not mx.depends_on_c(params["D"])
    frames = params.get("frames", 200)
    film_until = params.get("film_until")
    film_steps = n_steps
    if film_until is not None:
        # frame times equally spaced over 0..film_until, rounded to whole steps: two runs
        # with the same dt and options get the same frame times, whatever the scheme
        film_steps = min(n_steps, int(float(film_until) / dt + 1e-9))
        snaps = sorted({min(film_steps, int(round(v)))
                        for v in np.linspace(0.0, film_steps, max(2, int(frames)))})
    else:
        if scheme == "explicit" and r > 0.5:
            # find the blow-up step first (cheap), then film the steps around it: frames
            # spread evenly over the whole run would show it in 3 of 200 frames
            probe = simulate(c0, dx, D, dt, Nt, scheme, bc, (), max(1, n_steps))
            if probe["blow_up_step"] is not None:
                film_steps = min(n_steps, FILM_UNSTABLE_FACTOR * probe["blow_up_step"])
        snaps = mc.frame_indices(film_steps, frames)
    curve_every = max(1, n_steps // 2000)
    out = simulate(c0, dx, D, dt, Nt, scheme, bc, snaps, curve_every)
    c = out["c"]
    frozen = out["frozen_step"]
    t_end = n_steps * dt
    init = params["init"]
    have_ref = const_D and init in ("step", "slab")
    d_const = float(D(np.array([0.0]))[0]) if const_D else None

    def at(step_no):
        return None if step_no is None else step_no * dt

    checks = []
    values = {"scheme": scheme, "bc": bc, "nx": int(params["nx"]), "dx_m": dx, "dt_s": dt,
              "Nt": Nt, "t_end_s": t_end, "r": r, "D_max_m2_s": d_max,
              "first_nonmonotone_step": out["first_nonmonotone_step"],
              "first_nonmonotone_t": at(out["first_nonmonotone_step"]),
              "first_overshoot_step": out["first_overshoot_step"],
              "first_overshoot_t": at(out["first_overshoot_step"]),
              "blow_up_step": out["blow_up_step"], "blow_up_t": at(out["blow_up_step"]),
              "frozen_step": frozen, "frozen_t": at(frozen),
              "max_abs_c": None if frozen is not None else float(np.max(np.abs(c))),
              "film_until_s": None if film_until is None else float(film_until)}
    unstable = out["blow_up_step"] is not None
    stop_note = ("" if frozen is None else
                 f"; max|c| passed {FREEZE_LIMIT:g} at step {frozen} (t = {frozen * dt:.4g} s), "
                 f"the profile is not computed after that and values stop there")
    over = out["first_overshoot_step"]
    zig = out["first_nonmonotone_step"]
    if direction_known(c0):
        zig_note = ("the profile stays monotone" if zig is None else
                    f"the profile is first not monotone (zigzag) at step {zig} (t = {zig * dt:.4g} s)")
    else:
        zig_note = "the start is not monotone, so no zigzag step is reported"
    over_note = ("c stayed within the range of the start" if over is None else
                 f"c first leaves the range of the start (by more than {OVERSHOOT_TOL:g} of it) at "
                 f"step {over} (t = {over * dt:.4g} s)")
    blow_note = ("max|c| never exceeds 2" if not unstable else
                 f"blow-up (max|c| > {UNSTABLE_LIMIT:g}) first at step {out['blow_up_step']} "
                 f"(t = {out['blow_up_step'] * dt:.4g} s)")
    if scheme == "explicit":
        if r > 0.5:
            head = "r > 0.5: explicit scheme unstable" + ("" if unstable else
                                                          ", no blow-up seen within this run")
        else:
            head = "r <= 0.5: explicit scheme stable"
        checks.append(mc.spec("stable", r, warn_hi=0.5,
                              note=f"{head}; zigzag: {zig_note}; overshoot: {over_note}; {blow_note}{stop_note}"))
    else:
        checks.append(mc.spec("stable", r, note=f"{scheme} is unconditionally stable for any r; "
                              f"zigzag: {zig_note}; overshoot: {over_note}; {blow_note}{stop_note}"))
    if have_ref:
        diff_len = 2 * math.sqrt(d_const * t_end)
        values["diffusion_length_m"] = diff_len
        values["reference"] = REFERENCE_NOTE[bc]
        note = f"max |c - c_ref| at t = {t_end:.4g} s; reference: {REFERENCE_NOTE[bc]}"
        if frozen is not None:
            values["erf_max_error"] = None
            checks.append(mc.spec("erf_max_error", None,
                                  note=f"not computed: the profile froze at step {frozen} "
                                       f"(t = {frozen * dt:.4g} s); values stop there"))
        else:
            ref_end = erf_reference(x, t_end, d_const, init, params["c_left"], params["c_right"],
                                    params.get("slab_width"), bc=bc)
            err = float(np.max(np.abs(c - ref_end)))
            values["erf_max_error"] = err
            if scheme == "cn" and not unstable:
                checks.append(mc.spec("erf_max_error", err, lo=0.0, hi=1e-3, note=note))
            else:
                checks.append(mc.spec("erf_max_error", err, warn_hi=1e-3,
                                      note=note + "; tolerance 1e-3 is enforced for cn only"))
    if bc == "noflux":
        if frozen is not None:
            values["mass_rel_change"] = None
            checks.append(mc.spec("mass_conservation", None,
                                  note=f"not computed: the profile froze at step {frozen}"))
        else:
            m0 = trapz_mass(c0, dx)
            m1 = trapz_mass(c, dx)
            rel = abs(m1 - m0) / max(abs(m0), 1e-300)
            values["mass_rel_change"] = rel
            if unstable:
                checks.append(mc.spec("mass_conservation", rel, warn_hi=1e-10,
                                      note="relative change of the trapezoid integral; scheme diverged"))
            else:
                checks.append(mc.spec("mass_conservation", rel, lo=0.0, hi=1e-10,
                                      note="relative change of the trapezoid integral of c"))

    # film/
    steps = sorted(out["snapshots"])
    film_end = steps[-1]
    values["film_end_step"] = film_end
    values["film_end_t"] = film_end * dt
    profile = np.array([out["snapshots"][s] for s in steps])
    reference = None
    if have_ref:
        reference = np.array([erf_reference(x, s * dt, d_const, init, params["c_left"],
                                            params["c_right"], params.get("slab_width"), bc=bc)
                              for s in steps])
    x_unit, x_scale = ("µm", 1e6) if params["length"] < 1e-2 else ("m", 1.0)
    lo = min(params["c_left"], params["c_right"], float(c0.min()))
    hi = max(params["c_left"], params["c_right"], float(c0.max()))
    pad = 0.15 * (hi - lo if hi > lo else 1.0)
    curves = (["t", "step", "max_abs_c", "mass"],
              [(n * dt, n, peak, mass) for n, peak, mass in out["curve"]])
    lang = mc.lang_of(params)
    L = lambda en, de: mc.tr(lang, en, de)          # noqa: E731
    N = lambda v, f=".3g": mc.num(v, f, lang)       # noqa: E731
    title = L(f"Diffusion 1D, {SCHEME_NAME[scheme][0]}, r = {N(r)}",
              f"Diffusion 1D, {SCHEME_NAME[scheme][1]}, r = {N(r)}")
    notes = [L(f"last frame at t = {N(film_end * dt, '.4g')} s (step {film_end})",
               f"letztes Bild bei t = {N(film_end * dt, '.4g')} s (Schritt {film_end})")]
    if film_until is not None:
        notes.append(L(f"frames equally spaced from t = 0, requested up to "
                       f"{N(float(film_until), '.4g')} s, rounded to whole time steps "
                       f"({len(steps)} frames)",
                       f"Bilder in gleichen Abständen ab t = 0, angefordert bis "
                       f"{N(float(film_until), '.4g')} s, auf ganze Zeitschritte gerundet "
                       f"({len(steps)} Bilder)"))
    elif film_end < n_steps:
        notes.append(L(f"frames cover steps 0 to {film_end} ({FILM_UNSTABLE_FACTOR} times the step "
                       f"at which max|c| exceeds 2); the run goes to step {n_steps}",
                       f"Bilder decken die Schritte 0 bis {film_end} ab "
                       f"({FILM_UNSTABLE_FACTOR}-mal der Schritt, an dem max|c| > 2 wird); "
                       f"der Lauf geht bis Schritt {n_steps}"))
    if frozen is not None:
        cut = film_end < frozen <= (film_steps if film_until is not None else n_steps)
        notes.append(L(f"from step {frozen} (t = {N(frozen * dt)} s) the calculation has diverged "
                       f"(max|c| > 1e30): no values in curves.csv after that"
                       + (" and no frames; the film ends before it" if cut else ""),
                       f"ab Schritt {frozen} (t = {N(frozen * dt)} s) ist die Rechnung "
                       f"zerfallen (max|c| > 1e30): danach keine Werte in curves.csv"
                       + (" und keine Bilder; der Film endet davor" if cut else "")))
    meta = {"kit": "meso-kit", "run": os.path.basename(os.path.abspath(outdir)), "title": title,
            "unit_t": "s", "sync_default": "t", "curve_default": "max_abs_c",
            "lang": lang,
            "columns": {"step": {"label": L("time step", "Zeitschritt"), "unit": ""},
                        "max_abs_c": {"label": "max |c|", "unit": ""},
                        "mass": {"label": L("mass", "Masse"), "unit": ""}},
            "field_label": L("concentration c", "Konzentration c"), "cmap": "viridis",
            "vmin": lo - pad, "vmax": hi + pad,
            "extent": [float(x[0] * x_scale), float(x[-1] * x_scale), lo - pad, hi + pad],
            "unit_xy": x_unit, "x_label": f"x in {x_unit}", "y_label": "c",
            "scheme": scheme, "r": r, "reference": REFERENCE_NOTE[bc] if have_ref else None,
            "film_end_step": film_end, "film_end_t": film_end * dt,
            "first_nonmonotone_step": out["first_nonmonotone_step"],
            "first_overshoot_step": out["first_overshoot_step"],
            "blow_up_step": out["blow_up_step"], "frozen_step": frozen,
            "note": "; ".join(notes)}
    mc.write_film(os.path.join(outdir, "film"), meta, [(s * dt, s) for s in steps], ["step"],
                  profile=profile, x=x * x_scale, reference=reference, curves=curves)
    final = c if frozen is None else np.full_like(c, np.nan)
    mc.save_npy(os.path.join(outdir, "profile_final.npy"), np.vstack([x, final]))
    outputs = {"film_dir": "film", "profile": "profile_final.npy"}
    return values, checks, outputs
