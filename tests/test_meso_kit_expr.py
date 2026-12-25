"""meso-kit: the whitelist evaluator for D(c) and the unit parsers (standard library only)."""
import datetime
import importlib.util
import math
import sys
import time
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, KIT_DIR / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mx = _load("meso_kit_test_expr_module", "meso_expr.py")


@pytest.mark.parametrize("text, c, expected", [
    ("1e-12", 0.3, 1e-12),
    ("expr:1e-13*exp(3*c)", 0.5, 1e-13 * math.exp(1.5)),
    ("2*c**2 - c/4 + 1", 2.0, 8.5),
    ("-c + (+3)", 1.0, 2.0),
    ("sqrt(c) * log(c + 1)", 4.0, 2.0 * math.log(5.0)),
    ("expr: 1e-14 * exp(-2 * (c - 0.5) ** 2)", 0.5, 1e-14),
    ("c**-2", 2.0, 0.25),
    ("(c + 1)**2.5", 3.0, 32.0),
    ("2**100", 0.0, 2.0 ** 100),
])
def test_allowed_forms(text, c, expected):
    assert mx.compile_expr(text)(c) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("text", [
    "__import__('os').system('true')",   # call of another function
    "open('x')",
    "x * 2",                             # unknown name
    "math.exp(c)",                       # attribute access
    "c.real",
    "exp(c, 2)",                         # wrong arity
    "exp(c=1)",
    "c if c else 1",                     # conditional
    "[c]",
    "'abc'",                             # string constant
    "True",
    "c % 2",                             # operator outside the whitelist
    "c // 2",
    "lambda: 1",
    "",
    "1 +",
    "9**9**9",                           # exponent is not a number: would hang as big ints
    "c**(10**10)",
    "(10**100)**(10**100)",
    "2**1000",                           # |exponent| above 100
    "c**c",
    "1" * 400,                           # integer literal beyond float range
])
def test_rejected_forms(text):
    with pytest.raises(mx.ExprError):
        mx.parse_expr(text)


def test_depends_on_c():
    assert mx.depends_on_c("expr:1e-13*exp(3*c)")
    assert not mx.depends_on_c("1e-12")


def test_time_and_temperature_units():
    assert mx.parse_time("201h") == 201 * 3600
    assert mx.parse_time("30min") == 1800
    assert mx.parse_time("3600") == 3600
    assert mx.parse_temperature("1100C") == pytest.approx(1373.15)
    assert mx.parse_temperature("1373K") == 1373
    for bad in ("2 weeks", "-5h", "h"):
        with pytest.raises(ValueError):
            mx.parse_time(bad)
    with pytest.raises(ValueError):
        mx.parse_temperature("-300C")


def test_parse_pair():
    assert mx.parse_pair("Co,Al") == ("Co", "Al")
    with pytest.raises(ValueError):
        mx.parse_pair("Co")
    with pytest.raises(ValueError):
        mx.parse_pair("Co,Xx")


def test_constants_are_floats_so_overflow_is_fast():
    f = mx.compile_expr("1e300 * 1e300 * c")
    assert f(1.0) == float("inf")
    assert isinstance(mx.compile_expr("2**10")(0.0), float)


def test_d_range():
    assert mx.d_range("1e-12", 0.0, 1.0) == (1e-12, 1e-12)
    lo, hi = mx.d_range("expr:1e-13*exp(3*c)", 0.0, 1.0)
    assert lo == pytest.approx(1e-13) and hi == pytest.approx(1e-13 * math.exp(3))
    for bad in ("-1", "expr:log(c)", "expr:c - 0.5", "expr:1/c", "expr:exp(1000*c)"):
        with pytest.raises(ValueError):
            mx.d_range(bad, 0.0, 1.0)


def test_parse_time_refuses_infinite():
    with pytest.raises(ValueError):
        mx.parse_time("1e400")
    with pytest.raises(ValueError):
        mx.parse_time(float("inf"))


def test_parse_temperature_list():
    assert mx.parse_temperature_list(["2.0", "2.6"]) == [2.0, 2.6]
    assert mx.parse_temperature_list(["2.20:2.34:0.007"])[-1] == pytest.approx(2.34)
    assert len(mx.parse_temperature_list(["2.20:2.34:0.007"])) == 21
    for bad in (["1:2:0"], ["2:1:0.1"], ["-1"], ["x"], ["1:2"], ["0:300:1"]):
        with pytest.raises(ValueError):
            mx.parse_temperature_list(bad)


def test_read_numeric_rows(tmp_path):
    f = tmp_path / "p.csv"
    f.write_text("x;c\n0;1\n1e-3\t0\n\n# end\n")
    assert mx.read_numeric_rows(f) == [[0.0, 1.0], [1e-3, 0.0]]
    (tmp_path / "e.csv").write_text("x,c\n")
    with pytest.raises(ValueError):
        mx.read_numeric_rows(tmp_path / "e.csv")


@pytest.mark.parametrize("body, line, why", [
    ('x,c\n0,1\n"0,5","0,5"\n1,0\n', 3, "a number in quotes"),
    ("x;c\n0;1\n0,5;n.v.\n1;0\n", 3, "text or a missing value"),
    ("x,c\n0,1\n0.5,nan\n1,0\n", 3, "text or a missing value"),
])
def test_init_file_refuses_a_line_that_is_not_numbers_after_the_first_row(tmp_path, body, line, why):
    path = tmp_path / "q.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(mx.TableError, match=rf"q.csv: line {line} .*{why}"):
        mx.read_numeric_table(path)


def test_init_file_names_the_cell_with_a_thousands_separator(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("x;c\n0;1\n1'200;0,5\n1300;0,2\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"q.csv: column 1: '1'200' has a thousands separator"):
        mx.read_numeric_table(path)


def test_init_file_keeps_header_and_comment_lines_around_the_numbers(tmp_path):
    path = tmp_path / "ok.csv"
    path.write_text("# a comment; with a semicolon\nx,c\n0,1\n\n# note\n1,0\n", encoding="utf-8")
    assert mx.read_numeric_table(path)[0] == [[0.0, 1.0], [1.0, 0.0]]


def test_init_file_skips_rows_of_empty_cells(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("x;c\n0;1\n;;\n1;0\n;;\n", encoding="utf-8")
    assert mx.read_numeric_table(path)[0] == [[0.0, 1.0], [1.0, 0.0]]
    path.write_text("x,c\n0,1\n,,\n1,0\n,,\n", encoding="utf-8")
    assert mx.read_numeric_table(path)[0] == [[0.0, 1.0], [1.0, 0.0]]


def _plan(path, method="erf", **options):
    return mx.plan_fit(method, mx.read_table(path), options)


def test_decimal_comma_table_time_grows_with_the_rows_not_with_their_square(tmp_path):
    path = tmp_path / "big.csv"
    n = 40000
    path.write_text("time;width\n" + "".join(f"{i};{i * 0.5:.3f}\n".replace(".", ",") for i in range(n)),
                    encoding="utf-8")
    start = time.perf_counter()
    table = mx.read_table(path)
    plan = mx.plan_fit("layer", table, {})
    assert time.perf_counter() - start < 3.0
    assert plan.decimal == "," and len(table.columns[0]) == n and table.columns[1][1] == "0,500"


def test_text_cell_in_a_column_of_decimal_comma_numbers_is_named(tmp_path):
    path = tmp_path / "nv.csv"
    path.write_text("x [um];c\n0;1,5\n10;1,25\n20;<0,2\n30;0,1\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"column 'c' contains text \('<0,2' in line 4\)"):
        _plan(path)
    # n.v. and n.d. mark a missing value: the column stays a number column with the decimal comma
    path.write_text("x [um];c\n0;1,5\n10;n.v.\n20;N.D.\n30;0,1\n40;0,2\n", encoding="utf-8")
    plan = _plan(path)
    assert (mx.read_table(path).sep, plan.decimal) == (";", ",") and plan.names == ("x [um]", "c")


def test_first_line_sep_of_an_excel_export_is_skipped(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("sep=;\nx [um];c\n0;1,5\n10;1,25\n20;1,0\n", encoding="utf-8")
    table = mx.read_table(path)
    assert (table.sep, table.names, _plan(path).decimal) == (";", ["x [um]", "c"], ",")
    path.write_text("sep=;\nx [um];c\n0;1,5\n10;abc\n20;1,25\n30;1,0\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"'abc' in line 4"):          # the line of the file
        _plan(path)


# ── tables with a decimal comma (German Excel) ──────────────────────────────

POINT_ROWS = [["x [um]", "c"], ["0", "1.5"], ["10.25", "1.25e-3"], ["20", "-0.5"]]


def _write(path, rows, sep, decimal, bom=False, crlf=False):
    lines = [sep.join(c.replace(".", decimal) if i else c for c in r)
             for i, r in enumerate(rows)]
    data = ("\r\n" if crlf else "\n").join(lines) + ("\r\n" if crlf else "\n")
    path.write_bytes((b"\xef\xbb\xbf" if bom else b"") + data.encode("utf-8"))
    return path


@pytest.mark.parametrize("sep", [";", "\t"])
@pytest.mark.parametrize("bom, crlf", [(False, False), (True, True)])
def test_decimal_comma_table_reads_like_the_point_table(tmp_path, sep, bom, crlf):
    point = _write(tmp_path / "p.csv", POINT_ROWS, ",", ".")
    german = _write(tmp_path / "g.csv", POINT_ROWS, sep, ",", bom, crlf)
    (table_p, plan_p), (table_g, plan_g) = [(mx.read_table(f), _plan(f)) for f in (point, german)]
    assert (table_p.sep, plan_p.decimal, table_g.sep, plan_g.decimal) == (",", ".", sep, ",")
    numbers = lambda table: [[mx.read_number(c) for c in col] for col in table.columns]      # noqa: E731
    assert numbers(table_g) == numbers(table_p) == [[0.0, 10.25, 20.0], [1.5, 1.25e-3, -0.5]]
    assert mx.read_numeric_rows(german) == mx.read_numeric_rows(point) == [
        [0.0, 1.5], [10.25, 1.25e-3], [20.0, -0.5]]
    assert mx.table_format_line("g.csv", sep, plan_g.decimal).endswith("decimal sign comma")


def test_point_table_with_semicolons_is_unchanged(tmp_path):
    path = _write(tmp_path / "s.csv", POINT_ROWS, ";", ".", bom=True, crlf=True)
    assert (mx.read_table(path).sep, _plan(path).decimal) == (";", ".")
    assert mx.read_numeric_rows(path)[1] == [10.25, 1.25e-3]


@pytest.mark.parametrize("lines, message", [
    (["x,c", "1,5,2,5", "1,2", "3,4"], "more values than the header"),
    (["x;c", "1,5;2.5", "2,5;1.5", "3,5;1.5"], "decimal comma and some a decimal point"),
    (["x;c", "1.234,5;2,5", "2,0;3,5", "3,0;1,5"], "thousands separator"),
    (["x;c", "1.234.567;2,5", "2;3,5", "3;4,5"], "thousands separator"),
    (["x;c", "1 234;2,5", "5;3,5", "6;1,5"], "thousands separator"),
    (["x,c", '"0,5","1,5"', '"1,0","0,5"', '"2,0","0,5"'], "decimal comma in a comma-separated table"),
    (["x,c", '0,"0,002"', "1,1.002", "2,1.003"], "decimal comma and some a decimal point"),
    (["x;c", "800;1", "900;2", "1.000;3", "1.100;4"], "thousands number"),
    (["x;c", "800;1", "900;2", "1,000;3", "1,100;4"], "thousands number"),
])
def test_unreadable_tables_are_refused(tmp_path, lines, message):
    path = tmp_path / "t.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=message):
        _plan(path)


def test_refusal_names_the_column_and_the_cell(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("x;c [at.-%]\n800;1\n900;2\n1.000;3\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"t.csv: column 'x': '1.000'.*'800'"):
        _plan(path)


@pytest.mark.parametrize("lines", [
    ["x;c", "0,1;1", "0,2;2", "0,3;3"],                            # decimals with ';'
    ["x;c", "800;1", "900;2", "1.5;3", "1.000;4"],                 # another number of decimals
    ["x;c", "0.500;1", "1.000;2", "2.000;3"],                      # all with three decimals
    ["x;c", "1.000;1", "2.000;2", "3.000;3"],                      # no whole number of 3 digits
])
def test_whole_numbers_with_a_group_lookalike_only_refuse_the_one_case(tmp_path, lines):
    path = tmp_path / "t.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert mx.read_table(path).sep == ";"
    _plan(path)
    mx.read_numeric_rows(path)


def test_a_column_that_a_fit_does_not_use_is_not_checked(tmp_path):
    path = tmp_path / "lab.csv"
    path.write_text("x;c;sample\n0;0,5;1 200\n10;0,25;S2\n20;0,125;1.200.300\n", encoding="utf-8")
    assert (mx.read_table(path).sep, _plan(path).decimal) == (";", ",")
    path.write_text("x;c;sample\n0;0,5;1 200\n10;0,25;1,5\n20;0,125;1.200.300\n", encoding="utf-8")
    assert _plan(path).names == ("x", "c")
    with pytest.raises(mx.TableError, match="thousands separator"):          # a column named by an option is used
        _plan(path, "layer", t_col="x", w_col="sample")


def test_init_file_with_a_semicolon_in_a_comment_keeps_the_comma_separator(tmp_path):
    path = tmp_path / "init.csv"
    path.write_text("# x in m; c\n0,1\n0.5,1\n1,0\n", encoding="utf-8")
    rows, sep, decimal = mx.read_numeric_table(path)
    assert (sep, decimal) == (",", ".")
    assert rows == [[0.0, 1.0], [0.5, 1.0], [1.0, 0.0]]
    path.write_text("x [m]; c\n0,1\n0.5,1\n1,0\n0.0005,1\n", encoding="utf-8")
    assert mx.read_numeric_rows(path)[1] == [0.5, 1.0]


# ── one reading of a table: missing marks, number cells, column choice ──────

LAYER_ROWS = "time,width\n2,8.7\n5,{mark}\n12,21.2\n30,32.2\n"


@pytest.mark.parametrize("mark", ["NULL", " null ", "None", "#N/A", "<NA>", "inf", "n.d.", " N.V. ", "-", "--", ""])
def test_one_list_of_missing_marks_is_used_by_the_check_and_the_column_choice(mark):
    plan = mx.plan_fit("layer", mx._parse_table(LAYER_ROWS.format(mark=mark), ",", "t.csv"), {})
    assert plan.names == ("time", "width")
    german = LAYER_ROWS.replace(",", ";").replace(".", ",").format(mark=mark)
    plan = mx.plan_fit("layer", mx._parse_table(german, ";", "t.csv"), {})
    assert (plan.names, plan.decimal) == (("time", "width"), ",")


def test_a_text_cell_is_not_a_missing_mark():
    with pytest.raises(mx.TableError, match=r"column 'width' contains text \('abc' in line 3\)"):
        mx.plan_fit("layer", mx._parse_table(LAYER_ROWS.format(mark="abc"), ",", "t.csv"),
                    {"t_col": "time", "w_col": "width"})


def test_init_file_with_a_line_of_separators_only_reads_the_rows(tmp_path):
    path = tmp_path / "i.csv"
    path.write_text("0,1\n;;\n1,0.5\n,,\n2,0\n", encoding="utf-8")
    assert mx.read_numeric_table(path)[0] == [[0.0, 1.0], [1.0, 0.5], [2.0, 0.0]]


@pytest.mark.parametrize("name, is_temperature", [
    ("T_min (\u00b0C)", True), ("T_max [K]", True), ("T anneal (K)", True), ("T_C", True),
    ("Time t (min) 900C", False), ("t (h) at 500 C", False), ("t [s] at 300 K", False), ("t", False),
    ("T_min", False),
])
def test_a_temperature_unit_in_brackets_makes_a_name_with_t_a_temperature(name, is_temperature):
    assert mx.is_temperature_name(name) is is_temperature


def test_layer_columns_without_a_known_name_are_the_ones_the_fits_always_took():
    plan = mx.plan_fit("layer", mx._parse_table("A,layer_um\n7,5.4\n22,9.5\n29,10.9\n", ",", "t.csv"), {})
    assert plan.names == ("A", "layer_um")
    plan = mx.plan_fit("layer", mx._parse_table("T_min (\u00b0C),t_anneal,B\n600,7,5.4\n600,22,9.5\n"
                                                "600,29,10.9\n", ",", "t.csv"), {})
    assert plan.names == ("t_anneal", "B")
    with pytest.raises(mx.TableError, match="cannot tell which column is the time"):
        mx.plan_fit("layer", mx._parse_table("x,thickness\n7,5.4\n22,9.5\n29,10.9\n", ",", "t.csv"), {})


@pytest.mark.parametrize("method, header, options, message", [
    ("erf", "Position,c\nx,1\n", {}, r"column 'Position' contains text \('x' in line 2\)"),
    ("erf", "x,c,c\n0,1,1\n1,1,0\n2,0,0\n", {"c_col": "c"}, "column 'c' occurs 2 times in the header"),
    ("arrhenius", "T_K,D,D\n600,1,1\n700,2,1\n800,3,1\n", {"D_col": "D"}, "column 'D' occurs 2 times"),
    ("arrhenius", "a,b\n600,x\n700,y\n800,z\n", {}, "contains text|no numeric column"),
])
def test_a_table_where_a_fit_would_use_a_wrong_column_is_refused_before_the_run(method, header, options, message):
    with pytest.raises(mx.TableError, match=message):
        mx.plan_fit(method, mx._parse_table(header, ",", "t.csv"), options)


# ── columns that origin skipped, sample labels, temperature words, the layer fallback ──

def _table(text, sep=","):
    return mx._parse_table(text, sep, "t.csv")


PROFILE = "x,{mid},c\n1,{a},0.9\n2,{b},0.8\n3,{a},0.5\n4,{a},0.2\n5,{a},0.1\n"


@pytest.mark.parametrize("method, text, sep, names", [
    ("erf", "x,err,c\n1,0.1,0.9\n2,-,0.8\n3,0.1,0.5\n4,0.1,0.2\n5,0.1,0.1\n", ",", ("x", "c")),
    ("matano", "x,err,c\n1,0.1,0.9\n2,n.d.,0.8\n3,0.1,0.5\n4,0.1,0.2\n5,0.1,0.1\n", ",", ("x", "c")),
    ("arrhenius", "T,err_pct,D\n800,5,1e-14\n850,-,2e-14\n900,5,5e-14\n950,5,1e-13\n", ",", ("T", "D")),
    ("layer", "time,rough,d\n1,n.d.,1\n4,3,2\n9,3,3\n16,3,4\n25,3,5\n", ",", ("time", "d")),
    ("erf", "x;Nr;c\n1;1,1;0.9\n2;1,2;0.8\n3;1,3;0.5\n4;1,4;0.2\n5;1,5;0.1\n", ";", ("x", "c")),
    ("erf", 'Distance,Counts,Cu\n1,"1,200",0.9\n2,"1,300",0.8\n3,"1,400",0.5\n4,"1,500",0.2\n5,"1,600",0.1\n',
     ",", ("Distance", "Cu")),
    ("erf", "Distance;Counts;Cu\n1;1 200;0.9\n2;1 300;0.8\n3;1 400;0.5\n4;1 500;0.2\n5;1 600;0.1\n",
     ";", ("Distance", "Cu")),
])
def test_an_unclear_column_before_a_clear_one_stops_the_fit_and_the_option_chooses(method, text, sep, names):
    # it could be the data (a value is missing) or not (version 0.1.0 passed over it without a word)
    option = {"arrhenius": "D_col", "layer": "w_col"}.get(method, "c_col")
    with pytest.raises(mx.TableError) as error:
        mx.plan_fit(method, _table(text, sep), {})
    unclear = _table(text, sep).names[1]
    assert f"column '{unclear}' (" in str(error.value) and f"column '{names[1]}' is meant" in str(error.value)
    assert f"--{option.replace('_', '-')} NAME" in str(error.value)
    assert mx.plan_fit(method, _table(text, sep), {option: names[1]}).names == names


@pytest.mark.parametrize("method, text, names", [
    ("erf", "x;c;Nr\n0,0;1,0;1\n0,5;0,5;2\n1,0;0,1;3\n", ("x", "c")),
    ("matano", "tiefe;c;counts\n0;9,908;1200\n10;9,5;1180\n20;8,7;1150\n", ("tiefe", "c")),
    ("erf", "z_um;c;Nr\n0,0;1,0;1\n0,5;0,5;2\n1,0;0,1;3\n", ("z_um", "c")),
    ("arrhenius", "T;D;n\n900;1,2e-13;3\n950;2,0e-13;4\n1000;4,1e-13;3\n", ("T", "D")),
    ("layer", "t;d;Nr\n1,5;1,2;1\n4,5;2,2;2\n9,5;3,1;3\n", ("t", "d")),
])
def test_a_table_with_decimal_commas_gives_the_columns_of_the_same_table_with_points(method, text, names):
    assert mx.plan_fit(method, _table(text, ";"), {}).names == names
    assert mx.plan_fit(method, _table(text.replace(",", "."), ";"), {}).names == names


@pytest.mark.parametrize("method, text, column, option", [
    ("erf", "x,c,c2\n0,1,1\n1,<0.5,0.4\n2,0.1,0\n3,0,0\n", "c", "--c-col"),
    ("arrhenius", "T,D,err\n900,1e-13,1\n950,x,2\n1000,4e-13,3\n", "D", "--D-col"),
    ("layer", "time,d,err\n1,1,1\n4,2 um,2\n9,3,3\n", "d", "--w-col"),
    ("erf", "z,c,Nr\n<1,1,1\n1,0.5,2\n2,0,3\n", "z", "--x-col"),
    ("layer", "zeitpunkt,Nr,dicke\n1,1,1\n4 h,2,2\n9,3,3\n", "zeitpunkt", "--t-col"),
])
def test_a_bad_cell_stops_the_fit_also_when_another_number_column_follows(method, text, column, option):
    with pytest.raises(mx.TableError, match=f"column '{column}' contains text .*{option} NAME"):
        mx.plan_fit(method, _table(text), {})


@pytest.mark.parametrize("dates", [["2024-01-05", "2024-01-06", "2024-01-07 10:30"], ["5.1.24", "6.1.24", ""],
                                   [datetime.datetime(2024, 1, day) for day in (5, 6, 7)]])
def test_a_column_of_dates_is_passed_over(dates):
    numbers = [["900", "950", "1000"], ["1e-13", "2e-13", "4e-13"]]
    for method, names in (("erf", ("z", "c")), ("arrhenius", ("T", "D")), ("layer", ("a", "dicke"))):
        for table in (mx.Table(["Datum", *names], [dates, *numbers]), mx.Table([names[0], "Datum", names[1]],
                                                                             [numbers[0], dates, numbers[1]])):
            assert mx.plan_fit(method, table, {}).names == names
    with pytest.raises(mx.TableError, match="column 'time' contains text"):       # dates are no times
        mx.plan_fit("layer", mx.Table(["time", "Nr", "width"], [dates, *numbers]), {})


def test_the_message_about_an_unclear_column_quotes_the_mark_and_not_a_decimal_comma():
    with pytest.raises(mx.TableError, match=r"column 'c' \('n\.d\.' in line 3\) or column 'Nr' is meant"):
        mx.plan_fit("erf", _table("x;c;Nr\n0,0;0,9;1\n0,5;n.d.;2\n1,0;0,5;3\n1,5;0,1;4\n", ";"), {})


def test_a_file_that_starts_with_a_comment_line_is_not_told_to_choose_a_column():
    with pytest.raises(mx.TableError, match="no numeric column found"):
        mx.plan_fit("erf", _table("# measured by hand\nx;c\n0;1\n1;0.5\n2;0\n"), {})


def test_a_missing_mark_in_the_data_does_not_make_the_sample_number_the_data():
    text = "x,c,Nr\n0,1,1\n1,n.d.,2\n2,0.5,3\n3,0.2,4\n4,0,5\n"
    with pytest.raises(mx.TableError, match=r"column 'c' \('n\.d\.' in line 3\) or column 'Nr' is meant"):
        mx.plan_fit("erf", _table(text), {})
    assert mx.plan_fit("erf", _table(text), {"c_col": "c"}).names == ("x", "c")
    assert mx.plan_fit("erf", _table(text.replace("n.d.", "")), {}).names == ("x", "c")      # empty: clear


def test_a_sheet_with_numbers_and_a_text_column_with_commas_is_not_german():
    columns = [[0.0, 1.0, 2.0], ["1,1", "1,2", "1,3"], [0.9, 0.5, 0.1]]
    with pytest.raises(mx.TableError, match="column 'Nr' .* or column 'c' is meant"):
        mx.plan_fit("erf", mx.Table(["x", "Nr", "c"], columns), {})
    german = mx.Table(["x", "c", "Nr"], [["0,0", "0,5", "1,0"], ["0,9", "0,5", "0,1"], ["1", "2", "3"]])
    assert mx.plan_fit("erf", german, {}).names == ("x", "c")


def test_a_guessed_column_with_kit_marks_is_still_taken_when_no_other_one_is_left():
    plan = mx.plan_fit("erf", _table("x,c\n1,0.9\n2,n.d.\n3,0.5\n4,0.2\n5,0.1\n"), {})
    assert plan.names == ("x", "c")
    plan = mx.plan_fit("erf", _table("x;c\n1;0,9\n2;0,8\n3;0,5\n4;0,2\n5;0,1\n", ";"), {})
    assert (plan.names, plan.decimal) == (("x", "c"), ",")


def test_a_sample_label_is_not_a_unit():
    for name in ("t_S1", "time S1", "time D2", "Zeit H3"):
        assert mx.column_unit(name, mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) is None, name
    for name in ("width M1", "w_M2", "Dicke M1"):
        assert mx.column_unit(name, mx.LAYER_W_WORDS, mx.LENGTH_UNIT_WORDS) is None, name
    assert mx.column_unit("time S1 (h)", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) == "h"
    assert mx.column_unit("time (min) S1", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) == "min"
    assert mx.column_unit("time_min", mx.LAYER_T_WORDS, mx.TIME_UNIT_WORDS) == "min"


@pytest.mark.parametrize("header, options", [
    ("t_S1,w_S1", {"unit_t": "min"}), ("t_S1,w_S1", {"unit_t": "min", "t_col": "t_S1", "w_col": "w_S1"}),
    ("time S1,width", {"unit_t": "h"}), ("time D2,width", {}), ("time,width M1", {}),
    ("time S1 (h),width", {"unit_t": "h"}),
])
def test_layer_names_with_a_sample_label_are_read_like_the_public_version(header, options):
    plan = mx.plan_fit("layer", _table(header + "\n1,1\n4,2\n9,3\n16,4\n"), options)
    assert plan.names == tuple(header.split(","))


def test_layer_time_with_a_unit_in_brackets_and_a_sample_label_contradicts_the_default():
    with pytest.raises(mx.TableError, match="column 'time S1 \\(h\\)' is in h, but --unit-t is s"):
        mx.plan_fit("layer", _table("time S1 (h),width\n1,1\n4,2\n9,3\n"), {})


@pytest.mark.parametrize("name", ["Temperature", "Temperatur", "Temp", "Temperature (\u00b0C)",
                                  "Temperatur [K]", "Ofen (\u00b0C)", "Ofen [K]", "temps", "T/\u00b0C"])
def test_written_out_temperature_names_are_temperatures(name):
    assert mx.is_temperature_name(name)


@pytest.mark.parametrize("name", ["time", "Temperatur Zeit", "t (h) at 500 C", "thickness (um)",
                                  "Time t (min) 900C", "width", "Zeit [min]", "Dicke (C)"])
def test_other_names_are_not_temperatures(name):
    assert not mx.is_temperature_name(name)


@pytest.mark.parametrize("header, sep, options, names", [
    ("Temperatur;Stunden;Dicke", ";", {"unit_t": "h"}, ("Stunden", "Dicke")),
    ("t_h,Temperature,d_um", ",", {"unit_t": "h"}, ("t_h", "d_um")),
    ("Time,Temp,thickness", ",", {}, ("Time", "thickness")),
])
def test_a_written_out_temperature_column_is_neither_the_time_nor_the_width(header, sep, options, names):
    rows = [[800, 1, 1], [800, 4, 2], [800, 9, 3], [800, 16, 4]]
    if header.startswith("t_h") or header.startswith("Time"):
        rows = [[1, 800, 1], [4, 800, 2], [9, 800, 3], [16, 800, 4]]
    text = header + "\n" + "".join(sep.join(map(str, r)) + "\n" for r in rows)
    assert mx.plan_fit("layer", _table(text, sep), options).names == names


def test_a_temperature_column_with_a_written_out_name_does_not_become_the_time():
    text = "Temperature (\u00b0C),hours,thickness (um)\n800,1,1\n800,4,2\n800,9,3\n800,16,4\n"
    with pytest.raises(mx.TableError, match="cannot tell which column is the time"):
        mx.plan_fit("layer", _table(text), {})


@pytest.mark.parametrize("header", ["batch,hours,thickness", "Start,min,Dicke"])
def test_a_width_alone_does_not_make_a_column_with_a_t_in_its_name_the_time(header):
    text = header + "\n1,1,1\n2,4,2\n3,9,3\n4,16,4\n"
    with pytest.raises(mx.TableError, match="cannot tell which column is the time") as info:
        mx.plan_fit("layer", _table(text), {})
    assert "--t-col" in str(info.value)
    first = header.split(",")[0]
    assert mx.plan_fit("layer", _table(text), {"t_col": first}).names[0] == first


def test_a_width_and_one_column_with_a_t_in_its_name_is_read_as_before():
    plan = mx.plan_fit("layer", _table("batch,thickness\n1,1\n2,2\n3,3\n"), {})
    assert plan.names == ("batch", "thickness")


def test_a_time_name_that_holds_a_width_word_is_the_time_not_a_second_width():
    plan = mx.plan_fit("layer", _table("layer time,width\n1,1\n4,2\n9,3\n16,4\n"), {})
    assert plan.names == ("layer time", "width")
    plan = mx.plan_fit("layer", _table("width,layer time\n1,1\n2,4\n3,9\n4,16\n"), {})
    assert plan.names == ("layer time", "width")


def test_a_first_line_of_spaces_before_the_header_is_skipped(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("   \nx,c\n1,0.9\n2,0.8\n3,0.5\n", encoding="utf-8")
    table = mx.read_table(path)
    assert table.names == ["x", "c"] and table.line(0) == 3
    assert mx.plan_fit("erf", table, {}).names == ("x", "c")


def test_one_column_given_by_an_option_and_no_other_one_asks_for_the_other_option():
    with pytest.raises(mx.TableError, match=r"--c-col.*'c'.*--x-col") as info:
        mx.plan_fit("erf", _table("c,z\n0.9,1\n0.8,2\n0.5,3\n0.2,4\n"), {"c_col": "c"})
    assert "only one column fits" not in str(info.value)


def test_a_text_column_with_a_width_word_does_not_stop_a_fit_that_does_not_need_it():
    plan = mx.plan_fit("layer", _table("time,layer,d_um\n1,Ni3Al,1\n4,Ni3Al,2\n9,NiAl,3\n"), {})
    assert plan.names == ("time", "d_um")


@pytest.mark.parametrize("cells, first", [("um|2|3|4", "um"), ("12 um|13 um|14 um|15 um", "12 um"),
                                          ("2|3|x|4", "x"), ("<1|n.d.|NiAl|-", "<1")])
def test_a_width_column_with_numbers_and_text_is_named_and_not_replaced(cells, first):
    rows = "".join(f"{n},{cell},{n + 5}\n" for n, cell in enumerate(cells.split("|"), start=1))
    with pytest.raises(mx.TableError, match=rf"column 'layer' contains text \('{first}' in line"):
        mx.plan_fit("layer", _table("time,layer,d_um\n" + rows), {})


@pytest.mark.parametrize("method, text, column", [
    ("erf", "Nr,x,c\n1,0,1\n2,1,<0.2\n3,2,0.1\n4,3,0\n", "c"),
    ("matano", "Nr,x,c\n1,0,1\n2,1,0.8\n3,2,bad\n4,3,0\n", "c"),
    ("arrhenius", "Nr,T,D\n1,900,1e-13\n2,950,x\n3,1000,4e-13\n4,1050,8e-13\n", "D"),
    ("layer", "Nr,time,d\n1,1,1\n2,4,2 um\n3,9,3\n4,16,4\n", "d"),
    ("arrhenius", "T,D,t_h\n900 C,1e-13,1\n950,2e-13,2\n1000,4e-13,3\n1050,8e-13,4\n", "T"),
    ("arrhenius", "T,D,Start\n900 C,1e-13,1\n950 C,2e-13,2\n1000 C,4e-13,3\n", "T")])
def test_a_bad_cell_in_the_measured_column_does_not_make_another_column_take_its_place(method, text, column):
    with pytest.raises(mx.TableError, match=f"column '{column}' contains text"):
        mx.plan_fit(method, _table(text), {})


def test_a_column_of_place_names_does_not_stop_a_profile_fit():
    assert mx.plan_fit("erf", _table("z_um,c,Ort\n0,1,Lab A\n1,0.5,Lab A\n2,0,Lab A\n"), {}).names == ("z_um", "c")
    with pytest.raises(mx.TableError, match="column 'Position' contains text"):    # positions with a unit
        mx.plan_fit("erf", _table("Nr,Position,c\n1,1 mm,1\n2,2 mm,0.5\n3,3 mm,0\n"), {})


@pytest.mark.parametrize("header", ["x,c\t", "\tx,c"])
def test_a_tab_at_the_edge_of_a_header_with_commas_is_no_separator(tmp_path, header):
    path = tmp_path / "p.csv"
    path.write_text(f"{header}\n0,1\n1,0.5\n2,0\n", encoding="utf-8")
    table = mx.read_table(path)
    assert table.sep == "," and mx.plan_fit("erf", table, {}).names == ("x", "c")


@pytest.mark.parametrize("text", ["\tx\tc\n1\t0\t1\n2\t1\t0\n", "\tc\n0\t1\n1\t0\n"])
def test_a_header_with_an_empty_first_cell_is_still_tab_separated(tmp_path, text):
    path = tmp_path / "p.csv"
    path.write_text(text, encoding="utf-8")
    assert mx.read_table(path).sep == "\t"


def test_a_name_column_after_the_position_still_lets_an_earlier_number_column_count():
    plan = mx.plan_fit("erf", _table("c,x,sample\n1,0,S1\n0.8,1,S1\n0.3,2,S1\n0,3,S1\n"), {})
    assert plan.names == ("x", "c")


@pytest.mark.parametrize("name", ["time_US", "time_us"])
def test_an_unknown_unit_is_quoted_as_the_header_writes_it(name):
    with pytest.raises(mx.TableError, match=f"has the unit '{name[5:]}'"):
        mx.plan_fit("layer", _table(f"{name},width_um\n1,1\n4,2\n9,3\n"), {})


@pytest.mark.parametrize("text", ["0,1\t\n1,0\t\n", "\t0,1\n\t1,0\n"])
def test_a_tab_at_the_edge_of_a_comma_separated_line_is_no_separator(tmp_path, text):
    path = tmp_path / "i.csv"
    path.write_text(text, encoding="utf-8")
    assert mx.read_numeric_table(path) == ([[0.0, 1.0], [1.0, 0.0]], ",", ".")


def test_a_text_column_is_named_when_no_other_column_is_left():
    with pytest.raises(mx.TableError, match=r"column 'layer' contains text \('Ni3Al' in line 2\)"):
        mx.plan_fit("layer", _table("time,layer\n1,Ni3Al\n4,Ni3Al\n9,NiAl\n"), {})


def test_a_power_in_the_name_of_a_guessed_width_is_said():
    with pytest.raises(mx.TableError, match=r"column 'd\^2' has a power or a root in its name"):
        mx.plan_fit("layer", _table("time,d^2\n1,1\n4,2\n9,3\n"), {})


@pytest.mark.parametrize("text, sep", [("x,c\n0.0,1.0\n0.0005,1\n0.001,0.5\n", ","), ("0.0 1.0\n1.0 0.5\n", " "),
                                       ("# a, b\n0.0 1.0\n1.0 0.5\n", " "), ("0.0;1.0\n1.0;0.5\n", ";")])
def test_the_separator_of_an_init_file_is_named_right(tmp_path, text, sep):
    path = tmp_path / "i.csv"
    path.write_text(text, encoding="utf-8")
    assert mx.read_numeric_table(path)[1] == sep


def test_a_power_in_a_time_name_is_said_to_be_a_power_in_the_name():
    with pytest.raises(mx.TableError, match="has a power or a root in its name") as info:
        mx.plan_fit("layer", _table("time (10^3 s),w\n1,1\n4,2\n9,3\n"), {})
    assert "holds a power" not in str(info.value)
