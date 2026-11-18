"""meso-kit: 1D diffusion solver (small cases of the brief's checks, optional comparison with lecture scripts via MESO_KIT_LECTURE_DIR)."""
import importlib
import importlib.util
import math
import os
import runpy
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

KIT_DIR = Path(__file__).resolve().parents[1]
# Optional: a folder with the lecture scripts fwd_euler.py and bwd_euler.py (not part of the kit).
LECTURE_PY = Path(os.environ.get("MESO_KIT_LECTURE_DIR") or "/nonexistent")


def _main():
    name = "meso_kit_test_diffusion_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, KIT_DIR / "main.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_main()
md = importlib.import_module("meso_kit.meso_diffusion")

BASE = {"length": 1e-3, "nx": 401, "time": 3600.0, "D": "1e-12", "bc": "fixed", "init": "step",
        "c_left": 1.0, "c_right": 0.0, "dt": None, "r": 0.4, "frames": 20}


def _sim(**over):
    p = dict(BASE, **over)
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    out = md.simulate(c0, dx, D, dt, Nt, p["scheme"], p["bc"])
    return x, dx, c0, dt, Nt, out


def test_r_and_nt_follow_lecture_notation():
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(BASE, scheme="cn", r=0.4))
    assert dx == pytest.approx(2.5e-6)
    assert dt == pytest.approx(0.4 * dx ** 2 / 1e-12)          # r = D dt / dx^2
    assert Nt == round(3600 / dt) + 1                           # Nt = int(T/dt) + 1, T/dt = 1440
    assert md.time_steps(0.3, 0.1) == 4                         # guard against 2.9999


def test_cn_against_erf():
    x, dx, c0, dt, Nt, out = _sim(scheme="cn")
    ref = md.erf_reference(x, (Nt - 1) * dt, 1e-12, "step", 1.0, 0.0)
    err = float(np.max(np.abs(out["c"] - ref)))
    assert err < 1e-3
    assert out["blow_up_step"] is None


def test_erf_reference_hand_value():
    # c = 1/2 erfc((x - L/2)/(2 sqrt(D t))) at x - L/2 = sqrt(D t): 1/2 erfc(1/2) = 0.239750
    xs = np.array([0.0, 0.5e-3, 0.5e-3 + math.sqrt(1e-12 * 3600), 1e-3])
    c = md.erf_reference(xs, 3600, 1e-12, "step", 1, 0)
    np.testing.assert_allclose(c, [1.0, 0.5, 0.2397500611, 0.0], atol=1e-8)


@pytest.mark.parametrize("init, bc, expected", [
    # t -> infinity, written down by hand: noflux keeps the mass, fixed ends give a line
    ("step", "noflux", lambda x: 0.5 + 0 * x),
    ("slab", "noflux", lambda x: 0.2 + 0 * x),
    ("step", "fixed", lambda x: 1.0 - x / 1e-3),
    ("slab", "fixed", lambda x: 0 * x),
])
def test_finite_bar_reference_long_time_limit(init, bc, expected):
    x = np.linspace(0, 1e-3, 101)
    c = md.erf_reference(x, 1e8, 1e-12, init, 1.0, 0.0, bc=bc)
    np.testing.assert_allclose(c, expected(x), atol=1e-9)


@pytest.mark.parametrize("bc", ["noflux", "fixed"])
def test_finite_bar_reference_short_time_equals_free_erf(bc):
    x = np.linspace(0, 1e-3, 401)
    a = md.erf_reference(x, 3600, 1e-12, "step", 1.0, 0.0, bc=bc)
    b = md.erf_reference(x, 3600, 1e-12, "step", 1.0, 0.0)
    # the first image sits 4.2 diffusion lengths from the bar end: erfc(4.2) ~ 2e-9
    np.testing.assert_allclose(a, b, atol=1e-8)


@pytest.mark.parametrize("bc", ["noflux", "fixed"])
@pytest.mark.parametrize("init", ["step", "slab"])
def test_cn_long_run_against_finite_bar(bc, init, tmp_path):
    p = dict(BASE, scheme="cn", bc=bc, init=init, time=1e5, nx=101, r=2.0)
    values, checks, _ = md.run(p, str(tmp_path))
    chk = [c for c in checks if c["name"] == "erf_max_error"][0]
    assert chk["value"] < 1e-3 and chk["hi"] == 1e-3


def test_explicit_r06_unstable_within_200_steps():
    p = dict(BASE, scheme="explicit", r=0.6)
    x, dx, c0, D, d_max, dt, Nt = md.setup(p)
    out = md.simulate(c0, dx, D, dt, 201, "explicit", "fixed")
    step = out["blow_up_step"]
    assert step is not None and 1 <= step <= 200


def test_explicit_r04_stays_bounded():
    x, dx, c0, dt, Nt, out = _sim(scheme="explicit", r=0.4, time=600.0)
    assert out["blow_up_step"] is None
    assert float(np.max(np.abs(out["c"]))) <= 1.0 + 1e-12


@pytest.mark.parametrize("scheme", ["explicit", "implicit", "cn"])
def test_noflux_conserves_mass_with_dc(scheme):
    x, dx, c0, dt, Nt, out = _sim(scheme=scheme, bc="noflux", D="expr:1e-13*exp(3*c)",
                                  time=900.0, r=0.4)
    rel = abs(md.trapz_mass(out["c"], dx) / md.trapz_mass(c0, dx) - 1)
    assert rel < 1e-10


def test_half_point_D():
    D = md.d_function("expr:2*c")
    c = np.array([0.0, 1.0, 3.0])
    assert md.half_point_D(c, D).tolist() == [1.0, 4.0]


def test_run_writes_profile_film(tmp_path):
    values, checks, outputs = md.run(dict(BASE, scheme="cn", frames=12, time=600.0), str(tmp_path))
    film = tmp_path / "film"
    meta = __import__("json").loads((film / "meta.json").read_text())
    assert meta["kind"] == "profile" and meta["version"] == 1
    prof = np.load(film / "profile.npy")
    xs = np.load(film / "x.npy")
    ref = np.load(film / "reference.npy")
    rows = (film / "frames.csv").read_text().splitlines()
    assert rows[0].startswith("frame,t")
    assert prof.dtype == np.float32 and prof.shape == ref.shape == (len(rows) - 1, 401)
    assert xs.shape == (401,)
    assert {c["name"] for c in checks} >= {"stable", "erf_max_error"}
    assert outputs["film_dir"] == "film"


def _mode_setup(nx=11):
    """Grid on [0, 1] with fixed ends and the mode sin(pi x); D such that the discrete
    eigenvalue lambda = 4 D/dx^2 sin^2(pi dx/2) equals 10, as dy/dt = -10 y in the
    lecture scripts."""
    dx = 1.0 / (nx - 1)
    D = 10.0 * dx ** 2 / (4.0 * math.sin(math.pi * dx / 2) ** 2)
    x = np.linspace(0, 1, nx)
    return x, dx, D, np.sin(np.pi * x)


@pytest.mark.parametrize("scheme, factor", [
    ("explicit", lambda dt: 1 - 10 * dt),
    ("implicit", lambda dt: 1 / (1 + 10 * dt)),
    ("cn", lambda dt: (1 - 5 * dt) / (1 + 5 * dt)),
])
def test_single_mode_amplification(scheme, factor):
    """Hand-derived amplification factors of one Fourier mode."""
    x, dx, D, c0 = _mode_setup()
    Df = md.d_function(repr(D))
    out = md.simulate(c0, dx, Df, 0.05, 5, scheme, "fixed")
    assert out["c"][5] / c0[5] == pytest.approx(factor(0.05) ** 4, rel=1e-10)


def _lecture_y(script):
    path = LECTURE_PY / script
    if not path.is_file():
        pytest.skip("set MESO_KIT_LECTURE_DIR to a folder with fwd_euler.py and bwd_euler.py")
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    show = plt.show
    plt.show = lambda *a, **k: None
    try:
        g = runpy.run_path(str(path), run_name="lecture_script")
    finally:
        plt.show = show
        plt.close("all")
    return g


@pytest.mark.parametrize("script, scheme", [("fwd_euler.py", "explicit"),
                                            ("bwd_euler.py", "implicit")])
def test_against_lecture_scripts(script, scheme, capsys):
    """The lecture scripts integrate dy/dt = -10 y. Grid with nx = 3 on [0, 1]: one interior
    point, c_1' = D (0 - 2 c_1 + 0)/dx^2 = -(2 D/dx^2) c_1, so D = 10 dx^2/2 = 1.25 gives
    exactly dy/dt = -10 y. With the scripts' dt, T and Nt the solver must reproduce y."""
    g = _lecture_y(script)
    capsys.readouterr()
    y, dt, T = g["y"], g["dt"], g["T"]
    Nt = md.time_steps(T, dt)
    assert Nt == g["Nt"] == len(y)
    c0 = np.array([0.0, 1.0, 0.0])
    out = md.simulate(c0, 0.5, md.d_function("1.25"), dt, Nt, scheme, "fixed",
                      snap_steps=range(Nt))
    amp = np.array([out["snapshots"][i][1] for i in range(Nt)])
    np.testing.assert_allclose(amp, y, rtol=1e-12, atol=1e-300)
