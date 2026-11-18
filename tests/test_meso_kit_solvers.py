"""meso-kit: small versions of the Ising, phase-field and kinetic Monte Carlo checks."""
import importlib
import importlib.util
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

KIT_DIR = Path(__file__).resolve().parents[1]


def _main():
    name = "meso_kit_test_solvers_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, KIT_DIR / "main.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_main()
mi = importlib.import_module("meso_kit.meso_ising")
mp = importlib.import_module("meso_kit.meso_phasefield")
mk = importlib.import_module("meso_kit.meso_kmc")


# ── Ising ───────────────────────────────────────────────────────────────────

def test_onsager_reference_values():
    assert mi.T_C == pytest.approx(2.269185, abs=1e-6)
    assert mi.onsager_energy(3.0) == pytest.approx(-0.8173, abs=1e-4)
    assert mi.onsager_energy(5.0) == pytest.approx(-0.4282, abs=1e-4)
    assert mi.onsager_m(1.5) == pytest.approx(0.9865, abs=1e-4)
    assert mi.onsager_m(2.0) == pytest.approx(0.9113, abs=1e-4)
    assert mi.onsager_m(2.5) == 0.0
    # high-temperature limit u -> -2 tanh(1/T) (leading term) and ground state u -> -2
    assert mi.onsager_energy(100.0) == pytest.approx(-2 * math.tanh(0.01), rel=1e-3)
    assert mi.onsager_energy(0.5) == pytest.approx(-2.0, abs=1e-3)


def test_ising_energy_of_hand_configurations():
    """Run zero sweeps at T -> 0 from the cold start: all spins up has e = -2 per spin."""
    out = mi.simulate(8, [0.01], sweeps=40, therm=0, seed=1)
    assert np.all(out["e"] == -2.0) and np.all(out["m"] == 1.0)


def test_ising_small_against_onsager():
    temps = [1.5, 3.0, 5.0]
    out = mi.simulate(16, temps, sweeps=1500, therm=200, seed=3)
    rows, jk = mi.observables(out["m"], out["e"], 16, temps)
    by_t = {r["T"]: r for r in rows}
    assert by_t[1.5]["absM"] == pytest.approx(0.9865, abs=0.02)
    assert by_t[3.0]["e"] == pytest.approx(-0.8173, abs=0.03)
    assert by_t[5.0]["e"] == pytest.approx(-0.4282, abs=0.03)
    assert by_t[1.5]["U4"] == pytest.approx(2 / 3, abs=0.01)   # ordered phase
    assert all(r["absM_err"] > 0 for r in rows)


def test_ising_checks_apply_only_where_covered():
    rows = [{"L": 16, "T": 2.6, "absM": 0.3, "absM_err": 0.01, "e": -1.0, "e_err": 0.01}]
    assert mi.checks_for(rows, {}) == []
    rows = [{"L": 32, "T": 2.0, "absM": 0.95, "absM_err": 0.001, "e": -1.7, "e_err": 0.01}]
    (check,) = mi.checks_for(rows, {})
    assert check["value"] == pytest.approx(0.95 - 0.9113, abs=1e-4)
    assert not (check["lo"] <= check["value"] <= check["hi"])    # 0.039 > 0.02: fails


def test_binder_crossing_on_synthetic_curves():
    temps = list(np.round(np.arange(2.20, 2.341, 0.01), 6))
    rows = []
    jk = {}
    for L, slope in ((16, -1.0), (32, -2.0)):
        for T in temps:
            rows.append({"L": L, "T": T, "U4": 0.6 + slope * (T - 2.28), "U4_err": 0.001})
        jk[L] = np.array([[0.6 + slope * (T - 2.28) for T in temps]] * 5)
    t0, err, n = mi.binder_crossing(rows, jk)
    assert t0 == pytest.approx(2.28, abs=1e-6)


# ── phase field ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("model", ["ch", "ac"])
def test_phasefield_energy_and_mass(model):
    out = mp.simulate(n=64, model=model, steps=300, dt=1.0, seed=2, sample_every=5)
    assert mp.energy_increase(out["energy"]) <= 1e-9
    assert out["energy"][-1] < 0.5 * out["energy"][5]
    if model == "ch":
        drift = np.max(np.abs(np.array(out["mean"]) - out["mean"][0]))
        assert drift < 1e-10


def test_phasefield_energy_of_flat_states():
    m = mp.Model(32, "ch")
    c = np.ones((32, 32))
    assert m.energy(c, m.fft(c)) == pytest.approx(0.0, abs=1e-14)
    c = np.zeros((32, 32))
    assert m.energy(c, m.fft(c)) == pytest.approx(0.25)           # f(0) = 1/4
    # one sine mode: <f> plus kappa/2 <|grad c|^2> with c = a sin(2 pi x / n)
    a, n = 0.1, 32
    x = np.arange(n)
    c = np.tile(a * np.sin(2 * np.pi * x / n), (n, 1))
    bulk = np.mean((c ** 2 - 1) ** 2) / 4
    grad = 0.5 * a ** 2 * (2 * np.pi / n) ** 2 / 2
    assert m.energy(c, m.fft(c)) == pytest.approx(bulk + grad, rel=1e-10)


def test_interface_length_of_stripes():
    n = 64
    c = np.where((np.arange(n) // 16) % 2 == 0, 1.0, -1.0)
    c = np.tile(c, (n, 1))                     # stripes 16 wide, period 32
    # 4 interfaces x 64 pairs = 256 pairs; L = 2 * 64^2 / 256 = 32, the period
    assert mp.Model(n, "ch").length_interface(c) == pytest.approx(32.0)


def test_allen_cahn_disk_shrinks_at_the_sharp_interface_rate():
    """A disk of radius R0 in Allen-Cahn shrinks as R^2 = R0^2 - 2 kappa t (mobility 1)."""
    n, R0, t = 96, 25.0, 100.0
    y, x = np.mgrid[0:n, 0:n]
    c = -np.tanh((np.hypot(x - n / 2, y - n / 2) - R0) / math.sqrt(2))
    out = mp.simulate_from(c, model="ac", steps=int(t), dt=1.0)
    area = float((out["final"] > 0).sum())
    rate = (R0 ** 2 - area / math.pi) / t
    assert rate == pytest.approx(2.0, rel=0.1)


# ── kinetic Monte Carlo ─────────────────────────────────────────────────────

def test_kmc_rate_from_barrier():
    g = mk.rate({"nu": 1e13, "Eb": 0.5, "T": 800.0})
    assert g == pytest.approx(1e13 * math.exp(-0.5 / (8.617333262e-5 * 800)), rel=1e-12)
    assert mk.rate({"rate": 7.0}) == 7.0


def test_kmc_small_against_theory():
    gamma = 2.0
    pos, times = mk.simulate(2000, 100, gamma, seed=5)
    d, err, ts, msd = mk.d_with_error(pos, times, gamma, 100, a=1.0)
    assert d / (gamma / 4) == pytest.approx(1.0, abs=0.10)
    assert np.all(np.abs(np.diff(pos, axis=1)).sum(axis=2) == 1)     # one lattice jump each
    assert float(times[:, -1].mean()) == pytest.approx(100 / gamma, rel=0.02)


def test_ising_refuses_negative_therm():
    with pytest.raises(ValueError):
        mi.simulate(8, [2.0], 40, -10, 1)
