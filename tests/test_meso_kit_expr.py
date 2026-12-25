"""meso-kit: the whitelist evaluator for D(c) and the unit parsers (standard library only)."""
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
    ("x;c\n0;1\n1'200;0,5\n1300;0,2\n", 3, "text or a missing value"),
    ("x;c\n0;1\n0,5;n.v.\n1;0\n", 3, "text or a missing value"),
    ("x,c\n0,1\n0.5,nan\n1,0\n", 3, "text or a missing value"),
])
def test_init_file_refuses_a_line_that_is_not_numbers_after_the_first_row(tmp_path, body, line, why):
    path = tmp_path / "q.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(mx.TableError, match=rf"q.csv: line {line} .*{why}"):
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


def test_decimal_comma_table_time_grows_with_the_rows_not_with_their_square(tmp_path):
    path = tmp_path / "big.csv"
    n = 40000
    path.write_text("time;width\n" + "".join(f"{i};{i * 0.5:.3f}\n".replace(".", ",") for i in range(n)),
                    encoding="utf-8")
    start = time.perf_counter()
    text, sep, decimal = mx.read_table_text(path)
    assert time.perf_counter() - start < 3.0          # 12 s when every row copied the whole output
    assert decimal == "," and len(text.splitlines()) == n + 1 and text.splitlines()[2] == "1;0.500"


def test_text_cell_in_a_column_of_decimal_comma_numbers_is_named(tmp_path):
    path = tmp_path / "nv.csv"
    path.write_text("x [um];c\n0;1,5\n10;1,25\n20;<0,2\n30;0,1\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"nv.csv: column 'c': '<0,2' \(line 4\) is text"):
        mx.read_table_text(path)
    # n.v. and n.d. mark a missing value: the column stays a number column with the decimal comma
    path.write_text("x [um];c\n0;1,5\n10;n.v.\n20;N.D.\n30;0,1\n", encoding="utf-8")
    text, sep, decimal = mx.read_table_text(path)
    assert (sep, decimal) == (";", ",") and "10;n.v." in text and "0;1.5" in text


def test_first_line_sep_of_an_excel_export_is_skipped(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("sep=;\nx [um];c\n0;1,5\n10;1,25\n", encoding="utf-8")
    text, sep, decimal = mx.read_table_text(path)
    assert (sep, decimal) == (";", ",") and text.splitlines() == ["", "x [um];c", "0;1.5", "10;1.25"]   # the sep= line stays blank: line numbers match the file
    path.write_text("sep=;\nx [um];c\n0;1,5\n10;abc\n20;1,25\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"'abc' \(line 4\)"):         # the line of the file
        mx.read_table_text(path)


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
    text_p, sep_p, dec_p = mx.read_table_text(point)
    text_g, sep_g, dec_g = mx.read_table_text(german)
    assert (sep_p, dec_p, sep_g, dec_g) == (",", ".", sep, ",")
    cells = lambda text, s: [ln.split(s) for ln in text.splitlines()]      # noqa: E731
    assert cells(text_g, sep)[1:] == cells(text_p, ",")[1:]
    assert mx.read_numeric_rows(german) == mx.read_numeric_rows(point) == [
        [0.0, 1.5], [10.25, 1.25e-3], [20.0, -0.5]]
    assert mx.table_format_line("g.csv", sep_g, dec_g).endswith("decimal sign comma")


def test_point_table_with_semicolons_is_unchanged(tmp_path):
    path = _write(tmp_path / "s.csv", POINT_ROWS, ";", ".", bom=True, crlf=True)
    assert mx.read_table_text(path)[1:] == (";", ".")
    assert mx.read_numeric_rows(path)[1] == [10.25, 1.25e-3]


@pytest.mark.parametrize("lines, message", [
    (["x,c", "1,5,2,5"], "more values than the header"),
    (["x;c", "1,5;2.5"], "decimal comma and some a decimal point"),
    (["x;c", "1.234,5;2,5"], "thousands separator"),
    (["x;c", "1.234.567;2,5"], "thousands separator"),
    (["x;c", "1 234;2,5"], "thousands separator"),
    (["x,c", '"0,5","1,5"', '"1,0","0,5"'], "decimal comma in a comma-separated table"),
    (["x,c", '0,"0,002"', "1,1.002"], "decimal comma and some a decimal point"),
    (["x;c", "800;1", "900;2", "1.000;3", "1.100;4"], "thousands number"),
    (["x;c", "800;1", "900;2", "1,000;3", "1,100;4"], "thousands number"),
])
def test_unreadable_tables_are_refused(tmp_path, lines, message):
    path = tmp_path / "t.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        mx.read_table_text(path)
    if ";" in lines[0] and "thousands number" not in message:
        with pytest.raises(ValueError, match=message):
            mx.read_numeric_rows(path)


def test_refusal_names_the_column_and_the_cell(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("x;c [at.-%]\n800;1\n900;2\n1.000;3\n", encoding="utf-8")
    with pytest.raises(mx.TableError, match=r"t.csv: column 'x': '1.000'.*'800'"):
        mx.read_table_text(path)


@pytest.mark.parametrize("lines", [
    ["x;c", "0,1;1", "0,2;2"],                                     # decimals with ';'
    ["x;c", "800;1", "900;2", "1.5;3", "1.000;4"],                 # another number of decimals
    ["x;c", "0.500;1", "1.000;2", "2.000;3"],                      # all with three decimals
    ["x;c", "1.000;1", "2.000;2", "3.000;3"],                      # no whole number of 3 digits
])
def test_whole_numbers_with_a_group_lookalike_only_refuse_the_one_case(tmp_path, lines):
    path = tmp_path / "t.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert mx.read_table_text(path)[1] == ";"
    mx.read_numeric_rows(path)


def test_a_column_that_is_not_all_numbers_is_not_checked(tmp_path):
    path = tmp_path / "lab.csv"
    path.write_text("x;c;sample\n0;0,5;1 200\n10;0,25;S2\n20;0,125;1.200.300\n", encoding="utf-8")
    text, sep, decimal = mx.read_table_text(path)
    assert (sep, decimal) == (";", ",")
    assert text.splitlines()[1:] == ["0;0.5;1 200", "10;0.25;S2", "20;0.125;1.200.300"]


def test_init_file_with_a_semicolon_in_a_comment_keeps_the_comma_separator(tmp_path):
    path = tmp_path / "init.csv"
    path.write_text("# x in m; c\n0,1\n0.5,1\n1,0\n", encoding="utf-8")
    rows, sep, decimal = mx.read_numeric_table(path)
    assert (sep, decimal) == (",", ".")
    assert rows == [[0.0, 1.0], [0.5, 1.0], [1.0, 0.0]]
    path.write_text("x [m]; c\n0,1\n0.5,1\n1,0\n0.0005,1\n", encoding="utf-8")
    assert mx.read_numeric_rows(path)[1] == [0.5, 1.0]
