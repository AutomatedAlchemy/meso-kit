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
mx = importlib.import_module("meso_kit.meso_expr")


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
    t = np.array([120.0, 300.0, 720.0, 1800.0, 4200.0])       # 2, 5, 12, 30, 70 min
    k = 2.5e-15
    w = np.sqrt(k * t)
    fit = mf.fit_layer(t, w, dx_cu=0.3)
    assert fit["k_m2_s"] == pytest.approx(k, rel=1e-12)
    assert fit["r2"] == pytest.approx(1.0)
    assert fit["D_m2_s"] == pytest.approx(k / 7.2, rel=1e-12)   # w^2/(24 dx_Cu t)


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
    assert list(got.columns) == list(want.columns)
    for col in ("position [m]", "c"):
        assert all((a == b).all() for a, b in zip(mf.xy(got, col, "c"), mf.xy(want, col, "c")))


def test_missing_value_marks_in_a_german_profile_are_dropped_not_fatal(tmp_path):
    pytest.importorskip("pandas")
    text = (KIT_DIR / "examples" / "profile_de.csv").read_text(encoding="utf-8-sig").splitlines()
    parts = text[8].split(";")
    text[8] = ";".join([parts[0], "n.v."])
    path = tmp_path / "nv.csv"
    path.write_text("sep=;\n" + "\n".join(text) + "\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    x, c, _, x_col, c_col = mf._profile({"unit_x": "um"}, df)
    assert (x_col, c_col, len(x)) == ("Position [\u00b5m]", "c [at.-%]", 20)
    assert mf.fit_erf(x, c, 3600.0)["D_m2_s"] == pytest.approx(1.0e-12, rel=0.1)


def test_shipped_german_example_fits(tmp_path):
    pytest.importorskip("pandas")
    (_, df), = mf.read_tables(KIT_DIR / "examples" / "profile_de.csv").items()
    x, c, _, x_col, c_col = mf._profile({"unit_x": "um"}, df)
    assert (x_col, c_col, len(x)) == ("Position [µm]", "c [at.-%]", 21)
    assert mf.fit_erf(x, c, 3600.0)["D_m2_s"] == pytest.approx(1.0e-12, rel=0.05)


# ── layer growth: columns, units, exponent ─────────────────────────────────
# Synthetic numbers: w in um = 6 sqrt(t in min) with a scatter of up to 3 %, times 2, 5, 12, 30, 70 min.

def _frame(**cols):
    pd = pytest.importorskip("pandas")
    return pd.DataFrame(cols)


def test_layer_columns_by_whole_words_not_by_the_letter_t():
    t, w = [2, 5, 12, 30, 70], [8.7, 13.0, 21.2, 32.2, 50.7]
    swapped = _frame(thickness=w, time=t)               # "thickness" contains a t
    assert mf.pick_layer_columns(swapped) == ("time", "thickness")
    for tn, wn in [("Zeit_min", "Dicke (um)"), ("t [min]", "w [um]"), ("Time/min", "Layer thickness"),
                   ("Dauer", "Schichtdicke_um"), ("Gl\u00fchzeit [h]", "Dicke"), ("Auslagerungszeit (min)", "Dicke"),
                   ("Haltezeit", "Breite"), ("anneal_time", "LayerWidth"), ("T", "Breite")]:
        assert mf.pick_layer_columns(_frame(**{wn: w, tn: t})) == (tn, wn)


@pytest.mark.parametrize("name", ["T_C", "T_K", "T (K)", "T [\u00b0C]", "T_celsius"])
def test_layer_columns_a_temperature_is_not_a_time(name):
    df = _frame(**{name: [20, 30, 40], "hours": [1, 2, 3], "thickness_um": [4, 5, 6]})
    with pytest.raises(ValueError, match="cannot tell which column is the time"):
        mf.pick_layer_columns(df)
    assert mf.pick_layer_columns(df, "hours")[0] == "hours"
    with pytest.raises(mx.TableError, match="cannot tell which column is the time"):
        mx.check_layer_table(f"{name},hours,thickness_um\n20,1,4\n30,2,5\n40,3,6\n", ",", {})


@pytest.mark.parametrize("name, unit", [("t at 500 C", "s"), ("t (h) at 500 C", "h"), ("t_h_500C", "h"),
                                         ("Time t (min) 900C", "min"), ("time_500C", "s"),
                                         ("t [s] at 300 K", "s")])
def test_layer_columns_a_time_that_names_the_anneal_temperature_is_still_a_time(name, unit):
    assert not mx.is_temperature_name(name)
    df = _frame(**{name: [1, 2, 3], "thickness_um": [4, 5, 6]})
    assert mf.pick_layer_columns(df)[0] == name
    text = f"{name},thickness_um\n1,4\n2,5\n3,6\n"
    mx.check_layer_table(text, ",", {"unit_t": unit})


@pytest.mark.parametrize("name", ["T_anneal (\u00b0C)", "T_max_C", "T_ann_K", "T anneal [K]"])
def test_is_temperature_name_with_other_words_between_t_and_the_unit(name):
    assert mx.is_temperature_name(name)
    df = _frame(**{name: [600, 600, 600], "hours": [1, 2, 3], "thickness_um": [4, 5, 6]})
    with pytest.raises(ValueError, match="cannot tell which column is the time"):
        mf.pick_layer_columns(df)
    text = f"{name},hours,thickness_um\n600,1,4\n600,2,5\n600,3,6\n"
    with pytest.raises(mx.TableError, match="cannot tell which column is the time"):
        mx.check_layer_table(text, ",", {})


def test_layer_columns_a_temperature_column_next_to_t_leaves_t_as_the_time():
    df = _frame(T_anneal_C=[600, 600, 600], t=[1, 2, 3], width_um=[4, 5, 6])
    assert mf.pick_layer_columns(df) == ("t", "width_um")
    mx.check_layer_table("T_anneal_C,t,width_um\n600,1,4\n600,2,5\n600,3,6\n", ",", {})


@pytest.mark.parametrize("name", ["T [\u2103]", "T_\u2103", "T (\u212a)", "T_degC", "T/K", "T in K",
                                  "t_deg_C"])
def test_is_temperature_name_with_one_character_units_and_degrees(name):
    assert mx.is_temperature_name(name)


def test_layer_columns_a_text_column_with_a_temperature_name_is_not_the_time():
    df = _frame(T_C=["\u00b0C", "600", "700"], hours=[1, 2, 3], thickness_um=[4, 5, 6])
    with pytest.raises(ValueError, match="cannot tell which column is the time"):
        mf.pick_layer_columns(df)
    text = "T_C,hours,thickness_um\n\u00b0C,1,4\n600,2,5\n700,3,6\n"
    with pytest.raises(mx.TableError, match="cannot tell which column is the time"):
        mx.check_layer_table(text, ",", {})


@pytest.mark.parametrize("mark", ["NULL", "null", "None", "#N/A", "<NA>", "inf", "n.d."])
def test_layer_columns_option_naming_a_column_with_a_missing_mark_is_accepted(mark):
    text = f"time,width\n2,8.7\n5,{mark}\n12,21.2\n"
    options = {"t_col": "time", "w_col": "width"}
    mx.check_layer_table(text, ",", options)                 # the worker reads the mark as missing
    df = _frame(time=[2, 5, 12], width=[8.7, float("nan"), 21.2])
    assert mf.pick_layer_columns(df, "time", "width") == ("time", "width")


def test_layer_columns_option_naming_a_column_of_numbers_stored_as_text_is_accepted():
    df = _frame(t=["2", "5", "12"], w=[4.0, 5.0, 6.0])
    assert mf.pick_layer_columns(df, "t", "w") == ("t", "w")
    df = _frame(t=["2", "5", "12"], w=["4", "5", "NULL"])
    assert mf.pick_layer_columns(df, "t", "w") == ("t", "w")


def test_layer_columns_option_naming_a_column_with_text_after_a_missing_mark_names_the_text():
    text = "time,width\n2,8.7\n5,NULL\n12,abc\n"
    with pytest.raises(mx.TableError, match=r"column 'width' contains text \('abc' in line 4\)"):
        mx.check_layer_table(text, ",", {"t_col": "time", "w_col": "width"})
    df = _frame(time=["2", "5", "x"], width=[4, 5, 6])
    with pytest.raises(ValueError, match=r"column 'time' contains text \('x' in line 4\)"):
        mf.pick_layer_columns(df, "time", "width")


def test_layer_columns_option_naming_a_text_column_stops():
    df = _frame(time=[1, 2, 3], width=[4, 5, 6], note=["a", "b", "c"])
    for kwargs in ({"t_name": "note"}, {"w_name": "note"}):
        with pytest.raises(ValueError, match="column 'note' contains text") as err:
            mf.pick_layer_columns(df, **kwargs)
        assert "'a' in line 2" in str(err.value)


def test_layer_columns_option_overrides_and_the_other_one_is_found():
    df = _frame(a=[1, 2, 3], b=[4, 5, 6], c=[7, 8, 9])
    assert mf.pick_layer_columns(df, "c", "a") == ("c", "a")
    df = _frame(sample=["x", "y", "z"], m=[1, 2, 3], thickness=[4, 5, 6])
    assert mf.pick_layer_columns(df, "m") == ("m", "thickness")
    df = _frame(layer_um=[4, 5, 6], run=[1, 2, 3])          # one name known: the other is not guessed
    with pytest.raises(ValueError, match="cannot tell which column is the time"):
        mf.pick_layer_columns(df)
    assert mf.pick_layer_columns(df, "run") == ("run", "layer_um")


@pytest.mark.parametrize("cols, message", [
    ({"a": [1, 2, 3], "note": ["x", "y", "z"]}, "cannot tell which column is the width"),
    ({"time": [1, 2, 3], "time_min": [1, 2, 3], "w": [4, 5, 6]}, "several columns fit"),
    ({"x": [1, 2, 3], "thickness": [7, 8, 9]}, "cannot tell which column is the time"),
    ({"layer time": [1, 2, 3], "x": [4, 5, 6]}, "fits both"),
])
def test_layer_columns_unclear_stops_and_names_the_options(cols, message):
    with pytest.raises(ValueError, match=message) as err:
        mf.pick_layer_columns(_frame(**cols))
    assert "--t-col" in str(err.value) and str(list(cols)) in str(err.value)


def test_layer_columns_ignore_powers_and_roots():
    t, w = [2, 5, 12, 30], [8.7, 13.0, 21.2, 32.2]
    both = _frame(time=t, width=w, **{"w^2": [76, 169, 449, 1037], "sqrt time": [1.4, 2.2, 3.5, 5.5]})
    assert mf.pick_layer_columns(both) == ("time", "width")           # the plain columns win
    for tn, wn in [("time", "w^2"), ("sqrt time", "width"), ("t^0.5", "width"), ("Zeit", "w\u00b2"),
                   ("time", "width squared"), ("Wurzel Zeit", "Dicke"), ("time", "Dicke Quadrat")]:
        with pytest.raises(ValueError, match="(has a power or a root in its name|cannot tell which column).*--t-col NAME --w-col NAME"):
            mf.pick_layer_columns(_frame(**{tn: t, wn: w}))
    assert mf.pick_layer_columns(_frame(**{"time": t, "w^2": w}), w_name="w^2") == ("time", "w^2")


def test_layer_columns_name_the_text_in_a_column_with_a_fitting_name():
    # a row of units under the header makes both columns text
    df = _frame(time=["min", "4", "9", "16"], width=["um", "21", "29", "41"])
    with pytest.raises(ValueError, match="column 'time' contains text \\('min' in line 2\\).*units"):
        mf.pick_layer_columns(df)
    with pytest.raises(ValueError, match="column 'time' contains text"):
        mx.check_layer_table("time,width\nmin,um\n4,21\n9,29\n16,41\n", ",", {})
    with pytest.raises(ValueError, match="column 'width' contains text \\('abc' in line 4\\)"):
        mx.check_layer_table("time,width\n4,21\n9,29\n16,abc\n", ",", {})


def test_layer_columns_unknown_option_name():
    with pytest.raises(ValueError, match="not found"):
        mf.pick_layer_columns(_frame(time=[1, 2, 3], w=[1, 2, 3]), t_name="zeit")


def test_profile_position_column_by_whole_word():
    df = _frame(composition=[1, 2, 3], position=[4, 5, 6])      # "composition" contains "pos"
    assert mf.pick_x_column(df) == "position"
    df = _frame(first=[1, 2, 3], c=[4, 5, 6])
    assert mf.pick_x_column(df) == "first"                    # no name fits: first numeric column
    with pytest.raises(ValueError, match="--x-col"):
        mf.pick_x_column(_frame(x=[1, 2, 3], position=[4, 5, 6]))


def test_profile_x_is_a_position_only_alone_or_with_a_length_unit():
    for name in ("x", "X", "x_um", "x [mm]", "x in um", "x(\u00b5m)"):
        assert mf.pick_x_column(_frame(**{"c_Ni": [4, 5, 6], name: [1, 2, 3]})) == name
    # x_Al, x_Ni are mole fractions: not the position
    assert mf.pick_x_column(_frame(z_um=[1, 2, 3], x_Al=[4, 5, 6], c_Ni=[7, 8, 9])) == "z_um"
    assert mf.pick_x_column(_frame(distance_um=[1, 2, 3], x_Al=[4, 5, 6])) == "distance_um"
    assert mf.pick_x_column(_frame(depth_um=[1, 2, 3], x_Al=[4, 5, 6], x_Ni=[7, 8, 9])) == "depth_um"
    # a name that holds "pos" but is not a whole word is the second choice
    assert mf.pick_x_column(_frame(c_Al=[4, 5, 6], xpos=[1, 2, 3])) == "xpos"
    assert mf.pick_x_column(_frame(c_Al=[4, 5, 6], Messposition=[1, 2, 3])) == "Messposition"
    assert mf.pick_x_column(_frame(c_Al=[4, 5, 6], composition_Ni=[1, 2, 3])) == "c_Al"


def test_column_units_from_names():
    assert mx.column_unit("Zeit_min", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) == "min"
    assert mx.column_unit("time in h", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) == "h"
    assert mx.column_unit("Dicke (um)", mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS) == "um"
    assert mx.column_unit("Dicke [\u00b5m]", mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS) == "um"
    assert mx.column_unit("thickness", mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS) is None


@pytest.mark.parametrize("name,words,units,expected", [
    ("Zeit in Sekunden", "LAYER_T_WORDS", "TIME_UNIT_WORDS", "s"),
    ("time (seconds)", "LAYER_T_WORDS", "TIME_UNIT_WORDS", "s"),
    ("Zeit in Minuten", "LAYER_T_WORDS", "TIME_UNIT_WORDS", "min"),
    ("Dicke in Millimeter", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "mm"),
    ("thickness (millimeter)", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "mm"),
    ("thickness (millimetres)", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "mm"),
    ("thickness (nanometers)", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "nm"),
    ("Dicke in Nanometer", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "nm"),
    ("width in micrometers", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "um"),
    ("Breite in Mikrometer", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "um"),
    ("width in metres", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "m"),
    ("Dicke in Meter", "LAYER_W_WORDS", "LENGTH_UNIT_WORDS", "m"),
])
def test_written_out_units_in_column_names(name, words, units, expected):
    assert mx.column_unit(name, getattr(mx, words), getattr(mx, units)) == expected


def test_written_out_unit_that_contradicts_the_option_stops():
    with pytest.raises(ValueError, match="'Zeit in Sekunden' is in s, but --unit-t is min"):
        mx.layer_units({"unit_t": "min"}, "Zeit in Sekunden", "Dicke")
    with pytest.raises(ValueError, match="'Dicke in Millimeter' is in mm, but --unit-w is um"):
        mx.layer_units({"unit_t": "s"}, "time", "Dicke in Millimeter")


@pytest.mark.parametrize("name, unit", [
    ("thickness_cm", "cm"), ("thickness (cm)", "cm"), ("Dicke [cm]", "cm"), ("width_pm", "pm"),
    ("width [pm]", "pm"), ("thickness_km", "km"), ("thickness_dm", "dm"), ("layer_inch", "inch"),
    ("width (inches)", "inches"), ("width [in]", "in"), ("thickness (in)", "in"),
    ("thickness_mil", "mil"), ("thickness_angstrom", "angstrom"), ("thickness (\u00c5)", "\u00c5"),
    ("thickness [A\u030a]", "\u00c5"), ("thickness (\u212b)", "\u00c5"), ("Dicke_in_cm", "cm"),
    ("Schichtdicke (Zoll)", "Zoll"), ("w_cm", "cm"), ("thickness/cm", "cm"),
    ("width, in centimetres", "centimetres"), ("thickness cm", "cm"),
    ("thickness M1 (cm)", "cm"), ("width (in.)", "in"), ("thickness (PM)", "PM")])
def test_layer_width_column_with_a_length_unit_the_kit_does_not_know_stops(name, unit):
    with pytest.raises(mx.TableError) as err:
        mx.layer_units({}, "time", name)
    text = str(err.value)
    assert f"column {name!r} has the unit {unit!r}" in text and "Convert the column" in text
    assert "m, mm, um, nm" in text and "rename" in text
    with pytest.raises(mx.TableError, match="--unit-w is mm"):          # the option contradicts it
        mx.layer_units({"unit_w": "mm"}, "time", name)


@pytest.mark.parametrize("name, unit", [
    ("time (ms)", "ms"), ("time_ms", "ms"), ("t [weeks]", "weeks"), ("Zeit_Wochen", "Wochen"),
    ("time_year", "year"), ("time (years)", "years"), ("time_months", "months"),
    ("t (us)", "us"), ("t [\u00b5s]", "\u03bcs"), ("t [\u03bcs]", "\u03bcs"),
    ("t_ns", "ns"), ("t_ps", "ps"), ("t_fs", "fs"), ("Zeit [Jahre]", "Jahre"),
    ("time_microseconds", "microseconds"), ("duration_week", "week"), ("t (y)", "y"),
    ("time (mo)", "mo"), ("time in weeks", "weeks"), ("t_wk", "wk"), ("Dauer_Monate", "Monate"),
    ("time S1 (ms)", "ms"), ("time (msec)", "msec"), ("time_msec", "msec"),
    ("time (\u00b5sec)", "\u03bcsec"), ("time usec", "usec"), ("t_nsec", "nsec"),
    ("t_psecs", "psecs"), ("time_us", "us"), ("time (msec.)", "msec")])
def test_layer_time_column_with_a_time_unit_the_kit_does_not_know_stops(name, unit):
    for options in ({}, {"unit_t": "h"}):
        with pytest.raises(mx.TableError) as err:
            mx.layer_units(options, name, "thickness_um")
        text = str(err.value)
        assert f"column {name!r} has the unit {unit!r}" in text and "Convert the column" in text
        assert "s, min, h, d" in text and "rename" in text
        assert ("--unit-t is h" in text) == bool(options)


@pytest.mark.parametrize("t_name, w_name", [
    ("Zeit_min", "Dicke (um)"), ("time (h)", "thickness_nm"), ("t [s]", "w [mm]"),
    ("time_s", "thickness_m"), ("Zeit in Sekunden", "Dicke in Millimeter"),
    ("time", "thickness"), ("t [d]", "width (micron)"),
    ("time_min", "min thickness"), ("time", "thickness_min"), ("time", "thickness_minimum"),
    ("time_min", "width in um"), ("time in min", "layer in nm"), ("t_inx", "width_pmax"),
    ("time_milestone", "width_milled"), ("time", "thickness_cmd"), ("ms_time", "cm_width"),
    ("time (m)", "width"), ("time_ms_raw_s", "width_um"), ("time_weeksum", "width_in_um"),
    ("t [s]", "width (in um)"),
    ("time_S1_ms", "PM alloy"), ("time S1 (ms) [s]", "width PM"), ("time_us_raw", "width_PM_raw"),
    ("time_us_s", "thickness M1")])
def test_layer_names_without_an_unknown_unit_or_in_doubt_keep_the_old_behaviour(t_name, w_name):
    t_unit = mx.column_unit(t_name, mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) or "s"
    w_unit = mx.column_unit(w_name, mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS) or "um"
    (ut, _), (uw, _) = mx.layer_units({"unit_t": t_unit, "unit_w": w_unit}, t_name, w_name)
    assert (ut, uw) == (t_unit, w_unit)


def test_layer_only_the_used_column_counts_for_an_unknown_unit():
    df = _frame(time=[1, 2, 3], thickness_um=[4, 5, 6], other_cm=[7, 8, 9], note_ms=[1, 1, 1])
    t_col, w_col = mf.pick_layer_columns(df)
    assert mx.layer_units({}, t_col, w_col)[1][0] == "um"
    text = "time,thickness_um,other_cm,note_ms\n1,4,7,1\n2,5,8,1\n3,6,9,1\n"
    mx.check_layer_table(text, ",", {})
    with pytest.raises(mx.TableError, match="'time_ms' has the unit 'ms'"):
        mx.check_layer_table("time_ms,thickness_um\n1,4\n2,5\n3,6\n", ",", {})


def test_layer_worker_stops_for_an_unknown_unit_before_it_fits(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "layer.csv"
    path.write_text("time (weeks),thickness_um\n1,4\n2,5\n3,6\n", encoding="utf-8")
    with pytest.raises(ValueError, match="column 'time \\(weeks\\)' has the unit 'weeks'"):
        mf.run({"method": "layer"}, str(path), str(tmp_path))


def test_layer_unit_contradiction_stops():
    params = {}
    with pytest.raises(ValueError, match="is in min, but --unit-t is s \\(the default\\)"):
        mx.layer_unit(params, "unit_t", "Zeit_min", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS, "s", "unit-t")
    with pytest.raises(ValueError, match="but --unit-t is h\\."):
        mx.layer_unit({"unit_t": "h"}, "unit_t", "Zeit_min", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS,
                      "s", "unit-t")
    assert mx.layer_unit({"unit_t": "min"}, "unit_t", "Zeit_min", mx.LAYER_T_WORDS,
                         mx.TIME_UNIT_WORDS, "s", "unit-t") == ("min", "option")
    assert mx.layer_unit({"unit_w": "\u00b5m"}, "unit_w", "Dicke_um", mx.LAYER_W_WORDS,
                         mx.LENGTH_UNIT_WORDS, "um", "unit-w") == ("\u00b5m", "option")
    assert mx.layer_unit({}, "unit_w", "Dicke", mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS,
                         "um", "unit-w") == ("um", "default")


def test_layer_exponent_of_exact_laws():
    t = np.array([60.0, 240.0, 900.0, 3600.0, 14400.0])
    root = mf.layer_exponent(t, np.sqrt(2e-15 * t))
    assert root["exponent"] == pytest.approx(0.5, abs=1e-12)
    assert root["exponent_half_in_ci95"] is True and root["exponent_warning"] is None
    other = mf.layer_exponent(t, 1e-8 * t ** 0.7)
    assert other["exponent"] == pytest.approx(0.7, abs=1e-12)
    assert other["exponent_half_in_ci95"] is False and other["exponent_warning"]


def test_layer_exponent_interval_hand_case():
    """ln w = 0.5 ln t plus an offset of 0.1 at the middle time only: the slope stays 0.5, and the
    error and the interval follow the formulas of a straight-line fit with one degree of freedom."""
    lt = np.log([1.0, 10.0, 100.0])
    lw = 0.5 * lt + np.array([0.0, 0.1, 0.0])
    fit = mf.layer_exponent(np.exp(lt), np.exp(lw))
    # x = 0, L, 2L with L = ln 10: slope = 0.5 (the middle offset does not tilt the line),
    # SSR = 0.1^2 * 2/3, se = sqrt(SSR / (n - 2) / Sxx), Sxx = 2 L^2.
    L = float(np.log(10.0))
    se = float(np.sqrt(0.01 * 2 / 3 / 1 / (2 * L * L)))
    assert fit["exponent"] == pytest.approx(0.5, abs=1e-12)
    assert fit["exponent_se"] == pytest.approx(se, rel=1e-9)
    half = 12.7062047 * se                                  # t quantile 0.975, 1 degree of freedom
    assert fit["exponent_ci95"][1] - 0.5 == pytest.approx(half, rel=1e-6)


def test_layer_exponent_needs_three_different_times():
    two = mf.layer_exponent([60.0, 60.0, 120.0, 120.0], [1e-5, 1.1e-5, 1.4e-5, 1.5e-5])
    assert two["exponent"] is None and "fewer than three different times" in two["exponent_note"]
    fit = mf.fit_layer([60.0, 120.0], [1e-5, 1.4e-5], dx_cu=0.3)
    assert fit["exponent"] is None and fit["k_m2_s"] > 0


def test_layer_exponent_of_the_same_width_at_every_time_is_zero_and_finite():
    import json
    fit = mf.fit_layer([4.0, 9.0, 16.0, 25.0], [2e-6] * 4)
    assert fit["exponent"] == pytest.approx(0.0, abs=1e-12)
    assert fit["exponent_se"] == pytest.approx(0.0, abs=1e-12)
    assert all(np.isfinite(fit["exponent_ci95"]))
    assert fit["exponent_half_in_ci95"] is False and fit["exponent_warning"]
    json.dumps(fit, allow_nan=False)                 # no NaN in result.json


def test_layer_exponent_counts_the_rows_it_leaves_out():
    fit = mf.layer_exponent([0.0, 4.0, 9.0, 16.0], [5e-6, 21e-6, 29e-6, 41e-6])
    assert fit["exponent_n"] == 3 and fit["exponent_left_out"] == 1
    assert mf.layer_exponent([4.0, 9.0, 16.0], [21e-6, 29e-6, 41e-6])["exponent_left_out"] == 0


def test_layer_times_negative_or_all_zero_stop(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    for body, message in [("time,width\n-4,21\n9,29\n16,41\n", "negative time \\(-4\\)"),
                          ("time,width\n0,0\n0,0\n0,0\n", "no time above 0")]:
        path = tmp_path / "layer.csv"
        path.write_text(body)
        with pytest.raises(ValueError, match=message):
            mf.run({"method": "layer"}, str(path), str(tmp_path))
        with pytest.raises(ValueError, match=message):
            mx.check_layer_table(body, ",", {})


def test_layer_fit_k_and_d_unchanged_by_the_exponent():
    t = np.array([120.0, 300.0, 720.0, 1800.0, 4200.0])
    w = np.array([8.7e-6, 13.0e-6, 21.2e-6, 32.2e-6, 50.7e-6])    # 6 sqrt(t in min) um, scatter of 3 %
    fit = mf.fit_layer(t, w, dx_cu=0.3)
    k = float(np.sum(w ** 2 * t) / np.sum(t * t))
    assert fit["k_m2_s"] == pytest.approx(k, rel=1e-14)
    assert fit["D_m2_s"] == pytest.approx(k / 7.2, rel=1e-14)
    assert fit["D_se_m2_s"] == pytest.approx(fit["k_se_m2_s"] / 7.2, rel=1e-14)


def test_spaces_around_header_names_are_ignored_in_the_worker(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    path = tmp_path / "layer.csv"
    path.write_text(" time , width \n2,8.7\n5,13.0\n12,21.2\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    assert list(df.columns) == ["time", "width"]
    out = tmp_path / "out"
    out.mkdir()
    values, _, _ = mf.run({"method": "layer", "t_col": "time", "w_col": "width"}, str(path), str(out))
    assert (values["t_col"], values["w_col"]) == ("time", "width")


def test_two_header_names_that_are_equal_after_stripping_are_refused(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "dup.csv"
    path.write_text("time, time,width\n2,2,8.7\n5,5,13.0\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"dup.csv: the columns 'time' and ' time' have the same name"):
        mf.read_tables(path)
    with pytest.raises(mx.TableError, match="have the same name"):
        mx.read_table(path)


def test_header_names_empty_or_exactly_equal_are_not_refused():
    mx.check_header_names(["x", "c", "", ""], "t.csv")
    mx.check_header_names(["x", " ", ""], "t.csv")
    mx.check_header_names(["time", "width", "note", "note"], "t.csv")
    mx.check_header_names(["time", "width", float("nan"), float("nan")], "t.csv")
    with pytest.raises(mx.TableError, match="the columns 'note' and ' note'"):
        mx.check_header_names(["time", "note", "note", " note"], "t.csv")


def test_layer_columns_option_naming_a_name_that_occurs_twice_is_refused():
    text = "time,width,width\n2,8.7,1\n5,13.0,1\n12,21.2,1\n"
    with pytest.raises(mx.TableError, match="column 'width' occurs 2 times in the header"):
        mx.check_layer_table(text, ",", {"w_col": "width"})
    with pytest.raises(mx.TableError, match="column 'time' occurs 2 times in the header"):
        mx.check_layer_table("time,time,width\n2,2,8.7\n5,5,13\n12,12,21\n", ",", {"t_col": "time"})
    mx.check_layer_table("time,width,note,note\n2,8.7,1,1\n5,13,1,1\n", ",", {"w_col": "width"})


@pytest.mark.parametrize("cells", [["8.7", " NULL", "21.2"], ["8.7", " n.d.", "21.2"],
                                   ["8.7", " ", "21.2"], ["8.7", "n.d. ", "21.2"]])
def test_xy_reads_a_missing_mark_with_spaces_as_missing(cells):
    df = _frame(time=[2, 5, 12], width=cells)
    assert mf.pick_layer_columns(df, "time", "width") == ("time", "width")
    t, w = mf.xy(df, "time", "width")
    assert list(t) == [2, 12] and list(w) == [8.7, 21.2]


def test_xlsx_style_header_with_unnamed_columns_is_read(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "e.csv"
    path.write_text("x;c;;\n0;1;;\n1;0.5;;\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    assert list(df.columns[:2]) == ["x", "c"]


def test_run_layer_from_csv_with_units_in_the_names(tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    path = tmp_path / "layer.csv"                           # synthetic table
    path.write_text("Dicke (um),Zeit_min\n8.7,2\n13.0,5\n21.2,12\n32.2,30\n50.7,70\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    values, checks, _ = mf.run({"method": "layer", "unit_t": "min", "dx_cu": 0.3}, str(path), str(out))
    assert (values["t_col"], values["w_col"]) == ("Zeit_min", "Dicke (um)")
    assert (values["unit_t"], values["unit_t_source"], values["unit_w_source"]) == ("min", "option", "default")
    t = np.array([2, 5, 12, 30, 70]) * 60.0
    w = np.array([8.7, 13.0, 21.2, 32.2, 50.7]) * 1e-6
    assert values["k_m2_s"] == pytest.approx(float(np.sum(w ** 2 * t) / np.sum(t * t)), rel=1e-12)
    assert {c["name"] for c in checks} == {"fit_r2", "exponent"}
    with pytest.raises(ValueError, match="is in min, but --unit-t is s"):
        mf.run({"method": "layer"}, str(path), str(out))


def test_xlsx_numbers_stored_as_text_and_a_kit_mark_are_read_like_the_csv(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    frame = pd.DataFrame({"x [um]": ["0", " 10", "20", "30", "40"], "c": ["1", "n.d.", "0.5", "0,2", "NULL"]})
    path = tmp_path / "t.xlsx"
    frame.to_excel(path, index=False)
    (_, df), = mf.read_tables(path).items()
    with pytest.raises(ValueError, match="decimal comma"):          # '0,2' next to '0.5' cannot be read
        mf._profile({"unit_x": "um"}, df)
    frame.loc[3, "c"] = "0.2"
    frame.to_excel(path, index=False)
    (_, df), = mf.read_tables(path).items()
    x, c, _, x_col, c_col = mf._profile({"unit_x": "um"}, df)
    assert (x_col, c_col) == ("x [um]", "c")
    assert list(x) == pytest.approx([0.0, 20e-6, 30e-6]) and list(c) == [1.0, 0.5, 0.2]


def test_csv_missing_marks_in_a_layer_table_are_dropped_in_the_worker(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "layer.csv"
    path.write_text("time,width\n2,8.7\n5, NULL\n12,21.2\n30,#N/A\n70,50.7\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    t_s, w_m, t_col, w_col, _ = mf._layer_data({}, df)
    assert (t_col, w_col, list(t_s)) == ("time", "width", [2.0, 12.0, 70.0])


def test_a_csv_header_with_a_literal_c_dot_1_next_to_c_is_not_a_doubled_name(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "p.csv"
    path.write_text("x,c,c.1\n1,0.9,5\n2,0.8,5\n3,0.5,5\n4,0.2,5\n5,0.1,5\n", encoding="utf-8")
    mx.plan_fit("erf", mx.read_table(path), {"c_col": "c"})                      # the check before the run
    (_, df), = mf.read_tables(path).items()
    x, c, _, x_col, c_col = mf._profile({"c_col": "c"}, df)                       # the worker
    assert (x_col, c_col, list(c)) == ("x", "c", [0.9, 0.8, 0.5, 0.2, 0.1])
    path.write_text("time,d,d.1\n1,1,5\n4,2,5\n9,3,5\n16,4,5\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    assert mf._layer_data({"w_col": "d"}, df)[3] == "d"


def test_a_csv_header_with_a_name_written_twice_is_still_refused_in_the_worker(tmp_path):
    pytest.importorskip("pandas")
    path = tmp_path / "p.csv"
    path.write_text("x,c,c\n1,0.9,5\n2,0.8,5\n3,0.5,5\n4,0.2,5\n", encoding="utf-8")
    (_, df), = mf.read_tables(path).items()
    with pytest.raises(mx.TableError, match="column 'c' occurs 2 times in the header"):
        mf._profile({"c_col": "c"}, df)


def test_xlsx_header_with_a_literal_c_dot_1_is_read_and_a_doubled_name_is_refused(tmp_path):
    pytest.importorskip("pandas")
    openpyxl = pytest.importorskip("openpyxl")
    rows = [[1, 0.9, 5], [2, 0.8, 5], [3, 0.5, 5], [4, 0.2, 5]]
    for header, ok in ((["x", "c", "c.1"], True), (["x", "c", "c"], False)):
        book = openpyxl.Workbook()
        for row in [header] + rows:
            book.active.append(row)
        path = tmp_path / ("a.xlsx" if ok else "b.xlsx")
        book.save(path)
        (_, df), = mf.read_tables(path).items()
        if ok:
            assert mf._profile({"c_col": "c"}, df)[3:] == ("x", "c")
        else:
            with pytest.raises(mx.TableError, match="column 'c' occurs 2 times in the header"):
                mf._profile({"c_col": "c"}, df)
