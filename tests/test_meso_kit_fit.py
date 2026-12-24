"""meso-kit: diffusion fit (erf, Boltzmann-Matano, layer growth, Arrhenius) on synthetic data."""
import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

KIT_DIR = Path(__file__).resolve().parents[1]


def _main():
    name = "meso_kit_test_fit_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, KIT_DIR / "main.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


_main()
mf = importlib.import_module("meso_kit.meso_fit")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_erf_synthetic_with_noise(seed):
    spec, fit = mf.check_erf_synthetic(D=1e-12, t=3600.0, noise=0.01, seed=seed)
    assert spec["value"] < 0.03                      # D within 3 %
    assert fit["x0_m"] == pytest.approx(0.5e-3, abs=2e-6)
    assert 0 < fit["D_ci95_m2_s"] < 0.05 * fit["D_m2_s"]


def test_matano_synthetic_dc():
    spec, res = mf.check_matano_synthetic(D0=1e-13, t=3600.0, nx=801)
    truth = 1e-13 * np.exp(3 * res["c_grid"])
    rel = np.abs(res["D_grid"] / truth - 1)
    assert spec["value"] == pytest.approx(float(np.nanmax(rel)))
    assert np.all(np.isfinite(res["D_grid"]))
    assert spec["value"] < 0.10                      # D(c) within 10 % for c = 0.1..0.9
    assert res["x_M"] == pytest.approx(0.5e-3, abs=20e-6)


def test_matano_plane_hand_case():
    """Linear profile c = 1 - x on [0, 1] with plateaus: x_M where the areas match.
    For c = 1 on [-1, 0], 1 - x on [0, 1], 0 on [1, 2] the profile is point-symmetric
    about (0.5, 0.5), so x_M = 0.5."""
    x = np.linspace(-1, 2, 3001)
    c = np.clip(1 - x, 0, 1)
    res = mf.matano(x, c, t=1.0, smooth=0.0)
    assert res["x_M"] == pytest.approx(0.5, abs=1e-3)
    # D(c') = -(1/2t) int_0^{c'} (x - x_M) dc / (dc/dx); on the ramp x = 1 - c, dc/dx = -1:
    # int_0^{c'} (0.5 - c) dc = 0.5 c' - c'^2/2, so D = (0.5 c' - c'^2/2)/2. At c' = 0.5: 0.0625.
    d = mf.interp_on_u(res["u_full"], res["D_full"], np.array([0.5]))[0]
    assert d == pytest.approx(0.0625, rel=0.01)


def test_wt_to_at_hand_value():
    # 1 wt% Al in Co: (1/26.982) / (1/26.982 + 99/58.933) = 0.0370617 / 1.7169356 = 2.1586 at%
    assert float(mf.wt_to_at(1.0, "Co", "Al")) == pytest.approx(2.1586, abs=2e-4)
    assert float(mf.wt_to_at(0.0, "Co", "Al")) == 0.0


def test_layer_growth_through_origin():
    t = np.array([540.0, 960.0, 2160.0, 3840.0])       # 9, 16, 36, 64 min
    k = 2.5e-15
    w = np.sqrt(k * t)
    fit = mf.fit_layer(t, w, dx_cu=0.1)
    assert fit["k_m2_s"] == pytest.approx(k, rel=1e-12)
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["D_m2_s"] == pytest.approx(k / 2.4, rel=1e-12)   # w^2/(24 dx_Cu t)


def test_arrhenius_recovers_q_and_d0():
    T = np.array([1373.15, 1473.15, 1573.15])
    Q = 324e3
    D = 1.1e-2 * np.exp(-Q / (8.314462618 * T))
    D_noisy = D * np.array([1.02, 0.98, 1.01])
    fit = mf.fit_arrhenius(T, D)
    assert fit["Q_kJ_mol"] == pytest.approx(324.0, rel=1e-9)
    assert fit["D0_m2_s"] == pytest.approx(1.1e-2, rel=1e-9)
    noisy = mf.fit_arrhenius(T, D_noisy)
    assert noisy["Q_se_kJ_mol"] > 0 and abs(noisy["Q_kJ_mol"] - 324) < 20


def test_read_csv_and_columns(tmp_path):
    pd = pytest.importorskip("pandas")
    x, c = mf.synthetic_erf(n=101)
    path = tmp_path / "profile.csv"
    pd.DataFrame({"position [m]": x, "c": c}).to_csv(path, index=False)
    tables = mf.read_tables(path)
    (name, df), = tables.items()
    assert mf.pick_column(df, None, hint="pos") == "position [m]"
    assert mf.pick_column(df, None, after="position [m]") == "c"
    with pytest.raises(ValueError):
        mf.pick_column(df, "missing")


def test_run_matano_on_xlsx(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    pytest.importorskip("matplotlib")
    import pandas as pd
    x, c, t = mf.synthetic_matano(nx=401)
    path = tmp_path / "couple.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"position": x * 1e6, "c": c}).to_excel(writer, sheet_name="A", index=False)
        pd.DataFrame({"position": x * 1e6, "c": c}).to_excel(writer, sheet_name="B", index=False)
    out = tmp_path / "out"
    out.mkdir()
    params = {"method": "matano", "sheet": ["all"], "unit_x": "um", "times_s": [t, t],
              "temperatures_K": [], "smooth": 0.05}
    values, checks, outputs = mf.run(params, str(path), str(out))
    assert [e["sheet"] for e in values["sheets"]] == ["A", "B"]
    assert values["sheets"][0]["x_M_m"] == pytest.approx(0.5e-3, abs=20e-6)
    assert all(c["value"] >= c["lo"] for c in checks if c["lo"] is not None)
    for f in outputs.values():
        assert (out / f).is_file()


def test_german_csv_gives_the_same_table_as_points(tmp_path):
    pd = pytest.importorskip("pandas")
    x, c = mf.synthetic_erf(n=51)
    frame = pd.DataFrame({"position [m]": x, "c": c, "note": ["a"] * len(x)})
    point = tmp_path / "point.csv"
    frame.to_csv(point, index=False)
    german = tmp_path / "german.csv"
    german.write_bytes(b"\xef\xbb\xbf" + frame.to_csv(index=False, sep=";", decimal=",",
                                                       lineterminator="\r\n").encode("utf-8"))
    (_, want), = mf.read_tables(point).items()
    (_, got), = mf.read_tables(german).items()
    pd.testing.assert_frame_equal(got, want, check_exact=True)


def test_shipped_german_example_fits(tmp_path):
    pytest.importorskip("pandas")
    (_, df), = mf.read_tables(KIT_DIR / "examples" / "profile_de.csv").items()
    x, c, _, x_col, c_col = mf._profile({"unit_x": "um"}, df)
    assert (x_col, c_col, len(x)) == ("Position [µm]", "c [at.-%]", 21)
    assert mf.fit_erf(x, c, 3600.0)["D_m2_s"] == pytest.approx(1.0e-12, rel=0.05)
