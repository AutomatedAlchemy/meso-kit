"""Acceptance run: the full-size check cases of all solvers in one run folder.

Each case writes cases/<name>.json when it is finished; a resumed run skips those.
Timings are wall-clock seconds on the host that ran it (indicative only).
"""
from __future__ import annotations

import os
import time

import numpy as np

try:
    from . import meso_common as mc
    from . import meso_diffusion as md
    from . import meso_expr as mx
    from . import meso_fit as mf
    from . import meso_ising as mi
    from . import meso_kmc as mk
    from . import meso_phasefield as mp
except ImportError:
    import meso_common as mc
    import meso_diffusion as md
    import meso_expr as mx
    import meso_fit as mf
    import meso_ising as mi
    import meso_kmc as mk
    import meso_phasefield as mp

CASES = ("diffusion", "fit", "phasefield", "ising", "kmc")


def _prefix(name, checks):
    out = []
    for c in checks:
        c = dict(c)
        c["name"] = f"{name}.{c['name']}"
        out.append(c)
    return out


def case_diffusion(threads):
    values, checks = {}, []
    base = {"length": 1e-3, "nx": 401, "time": 3600.0, "D": "1e-12", "bc": "fixed",
            "init": "step", "c_left": 1.0, "c_right": 0.0, "dt": None}
    # 1) Crank-Nicolson against erf
    p = dict(base, scheme="cn", r=0.4)
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    t0 = time.time()
    out = md.simulate(c0, dx, D, dt, Nt, "cn", "fixed")
    values["cn_seconds"] = time.time() - t0
    ref = md.erf_reference(x, (Nt - 1) * dt, 1e-12, "step", 1.0, 0.0)
    err = float(np.max(np.abs(out["c"] - ref)))
    values["cn_erf_max_error"] = err
    checks.append(mc.spec("cn_erf_max_error", err, lo=0.0, hi=1e-3,
                          note="nx 401, r 0.4, D 1e-12 m2/s, t 3600 s"))
    # 2) explicit at r = 0.6 must be reported unstable within 200 steps
    p = dict(base, scheme="explicit", r=0.6)
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    out = md.simulate(c0, dx, D, dt, min(Nt, 201), "explicit", "fixed")
    step = out["blow_up_step"]
    values["explicit_r06_blow_up_step"] = step
    values["explicit_r06_first_overshoot_step"] = out["first_overshoot_step"]
    checks.append(mc.spec("explicit_r0.6_blow_up_step", step if step is not None else 0, lo=1,
                          hi=200, note="first step with max|c| > 2 (blow-up); 0 means not seen within "
                                       f"200 steps; c first leaves [0, 1] at step {out['first_overshoot_step']}"))
    # 3) explicit at r = 0.4 stays bounded
    p = dict(base, scheme="explicit", r=0.4)
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    out = md.simulate(c0, dx, D, dt, Nt, "explicit", "fixed")
    peak = float(np.max(np.abs(out["c"])))
    checks.append(mc.spec("explicit_r0.4_max_abs_c", peak, lo=0.0, hi=1.0 + 1e-12,
                          note="stable explicit run stays within the initial bounds"))
    # 4) mass conservation with noflux and D(c)
    p = dict(base, scheme="cn", r=0.4, bc="noflux", D="expr:1e-13*exp(3*c)")
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    out = md.simulate(c0, dx, D, dt, Nt, "cn", "noflux")
    rel = abs(md.trapz_mass(out["c"], dx) / md.trapz_mass(c0, dx) - 1)
    values["noflux_mass_rel_change"] = rel
    checks.append(mc.spec("noflux_mass_rel_change", rel, lo=0.0, hi=1e-10))
    return values, checks


def case_fit(threads):
    spec_erf, fit = mf.check_erf_synthetic()
    spec_mat, res = mf.check_matano_synthetic()
    truth = 1e-13 * np.exp(3 * res["c_grid"])
    values = {"erf_D_m2_s": fit["D_m2_s"], "erf_D_ci95_m2_s": fit["D_ci95_m2_s"],
              "matano_c_grid": res["c_grid"].tolist(), "matano_D_grid": res["D_grid"].tolist(),
              "matano_D_true": truth.tolist()}
    return values, [spec_erf, spec_mat]


def case_phasefield(threads):
    values, checks = {}, []
    for model in ("ch", "ac"):
        t0 = time.time()
        out = mp.simulate(n=mp.DEFAULT_N[model], model=model, steps=int(mp.DEFAULT_TIME[model]),
                          dt=1.0, frames=0, workers=threads, replicas=mp.DEFAULT_REPLICAS[model])
        v, c = mp.checks_for(model, out)
        v["seconds"] = time.time() - t0
        values[model] = v
        checks.extend(_prefix(model, c))
    return values, checks


def case_ising(threads):
    values, checks = {}, []
    t0 = time.time()
    temps = [1.5, 2.0, 3.0, 5.0]
    out = mi.simulate(64, temps, 5000, 2000, 1)
    rows_a, jk_a = mi.observables(out["m"], out["e"], 64, temps)
    values["L64_seconds"] = time.time() - t0
    checks.extend(mi.checks_for(rows_a, {64: jk_a}))
    t0 = time.time()
    temps = mx.parse_temperature_list(["2.20:2.34:0.007"])
    rows_b, jk_b = [], {}
    for L in (16, 32):
        out = mi.simulate(L, temps, 20000, 2000, 1)
        r, jk = mi.observables(out["m"], out["e"], L, temps)
        rows_b.extend(r)
        jk_b[L] = jk
    values["binder_seconds"] = time.time() - t0
    checks.extend(mi.checks_for(rows_b, jk_b))
    values["observables"] = rows_a + rows_b
    return values, checks


def case_kmc(threads):
    params = {"walkers": 10000, "jumps": 100, "a": 1.0, "Eb": 0.5, "T": 800.0, "nu": 1e13,
              "rate": None, "seed": 1}
    gamma = mk.rate(params)
    pos, times = mk.simulate(10000, 100, gamma, 1)
    d, err, ts, msd = mk.d_with_error(pos, times, gamma, 100, 1.0)
    theory = gamma / 4.0
    values = {"Gamma_per_s": gamma, "D_msd_A2_s": d, "D_err_A2_s": err, "D_theory_A2_s": theory}
    return values, [mc.spec("D_msd_over_theory", d / theory, lo=0.95, hi=1.05,
                            note=f"10000 walkers x 100 jumps, statistical error {err / theory:.3f}")]


FUNCS = {"diffusion": case_diffusion, "fit": case_fit, "phasefield": case_phasefield,
         "ising": case_ising, "kmc": case_kmc}


def run(params, outdir="."):
    names = params.get("cases") or list(CASES)
    threads = int(params.get("threads", 1))
    os.makedirs(os.path.join(outdir, "cases"), exist_ok=True)
    values, checks = {}, []
    total = 0.0
    for name in names:
        path = os.path.join(outdir, "cases", f"{name}.json")
        if os.path.exists(path):
            data = mc.simrun.read_json(path)
            print(f"accept: {name} finished before, kept")
        else:
            t0 = time.time()
            v, c = FUNCS[name](threads)
            data = {"values": v, "checks": _prefix(name, c), "seconds": time.time() - t0}
            mc.simrun.write_json(path, data)
            print(f"accept: {name} done in {data['seconds']:.1f} s")
        values[name] = data["values"]
        values[name]["seconds"] = data["seconds"]
        total += data["seconds"]
        checks.extend(data["checks"])
    values["total_seconds"] = total
    checks.append(mc.spec("total_seconds", total, unit="s", lo=0.0, warn_hi=360.0,
                          note="target under 6 minutes (indicative; other load on the host counts)"))
    return values, checks, {"cases": "cases"}
