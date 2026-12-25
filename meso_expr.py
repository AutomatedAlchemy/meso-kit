"""Small parsers shared by main.py and the workers. Standard library only.

- A whitelist evaluator for D(c) expressions such as "1e-13*exp(3*c)". It walks the
  syntax tree and never calls eval(): numbers, the name c, + - * / **, unary minus,
  parentheses and the functions exp, log, sqrt are allowed; everything else is refused.
- Time and temperature strings: "201h", "30min", "3600" (seconds); "1100C", "1373K".
"""
from __future__ import annotations

import ast
import csv
import io
import math
import os
import re
import unicodedata

ALLOWED_FUNCS = ("exp", "log", "sqrt")
MAX_EXPONENT = 100.0      # |exponent| of ** must be a number up to this size
MAX_CONSTANT = 1e300      # larger integer literals are refused (float overflow)
_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}


class ExprError(ValueError):
    """The expression uses something outside the whitelist or does not parse."""


def _check(node) -> None:
    if isinstance(node, ast.Expression):
        _check(node.body)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ExprError(f"only numbers are allowed as constants, not {node.value!r}")
        if isinstance(node.value, int) and abs(node.value) > MAX_CONSTANT:
            raise ExprError("integer constant too large")
    elif isinstance(node, ast.Name):
        if node.id != "c":
            raise ExprError(f"unknown name {node.id!r}; the only variable is c")
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ExprError(f"operator {type(node.op).__name__} is not allowed (use + - * / **)")
        if isinstance(node.op, ast.Pow):
            exponent = _constant_value(node.right)
            if exponent is None or abs(exponent) > MAX_EXPONENT:
                raise ExprError(f"the exponent of ** must be a number between -{MAX_EXPONENT:g} "
                                f"and {MAX_EXPONENT:g}")
        _check(node.left)
        _check(node.right)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.USub, ast.UAdd)):
            raise ExprError(f"operator {type(node.op).__name__} is not allowed")
        _check(node.operand)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
            raise ExprError("only the functions exp, log and sqrt may be called")
        if node.keywords or len(node.args) != 1:
            raise ExprError(f"{node.func.id}() takes exactly one argument")
        _check(node.args[0])
    else:
        raise ExprError(f"{type(node).__name__} is not allowed in an expression")


def _constant_value(node):
    """The value of a number, optionally with unary minus or plus; None otherwise."""
    sign = 1.0
    while isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.op, ast.USub):
            sign = -sign
        node = node.operand
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return sign * float(node.value)
    return None


def parse_expr(text: str) -> ast.Expression:
    """Parse and check an expression in c. Raises ExprError."""
    text = str(text).strip()
    if text.startswith("expr:"):
        text = text[5:].strip()
    if not text:
        raise ExprError("empty expression")
    if len(text) > 500:
        raise ExprError("expression longer than 500 characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"cannot parse {text!r}: {exc.msg}") from None
    _check(tree)
    return tree


def _eval(node, c, funcs):
    if isinstance(node, ast.Expression):
        return _eval(node.body, c, funcs)
    if isinstance(node, ast.Constant):
        return float(node.value)            # float arithmetic only, never Python big ints
    if isinstance(node, ast.Name):
        return c
    if isinstance(node, ast.UnaryOp):
        value = _eval(node.operand, c, funcs)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a = _eval(node.left, c, funcs)
        b = _eval(node.right, c, funcs)
        op = type(node.op)
        if op is ast.Add:
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Mult:
            return a * b
        if op is ast.Div:
            return a / b
        return a ** b
    if isinstance(node, ast.Call):
        return funcs[node.func.id](_eval(node.args[0], c, funcs))
    raise ExprError(f"{type(node).__name__} is not allowed")  # unreachable after _check


def compile_expr(text: str, funcs=None):
    """Return f(c) for a checked expression. funcs maps exp/log/sqrt to callables
    (default: math; pass numpy's to evaluate on arrays)."""
    tree = parse_expr(text)
    funcs = funcs or {"exp": math.exp, "log": math.log, "sqrt": math.sqrt}

    def f(c):
        return _eval(tree, c, funcs)

    return f


def depends_on_c(text: str) -> bool:
    tree = parse_expr(text)
    return any(isinstance(n, ast.Name) for n in ast.walk(tree))


def d_range(text: str, c_lo: float, c_hi: float, points: int = 101):
    """(D_min, D_max) of D(c) on [c_lo, c_hi] with float arithmetic. Raises ValueError
    when D is not finite and positive there (log(0), overflow, a negative D ...)."""
    f = compile_expr(text)
    values = []
    for i in range(points):
        c = c_lo + (c_hi - c_lo) * i / (points - 1)
        try:
            v = float(f(c))
        except (ArithmeticError, ValueError):
            v = float("nan")
        if not math.isfinite(v) or v <= 0:
            raise ValueError(f"D(c) = {text} must be finite and positive for c in "
                             f"[{c_lo:g}, {c_hi:g}]; at c = {c:.4g} it is {v:.4g}")
        values.append(v)
    return min(values), max(values)


# A number written with a decimal comma (0,5  -1,25e-3), with a decimal point (0.5), as a whole
# number, or with thousands separators (1.234,5  1,234.5  1.234.567  1 234). One group alone
# (1,234 or 1.234) is a decimal number here, not a thousands group, except in the case that
# check_columns refuses (a column of whole numbers with cells such as 1.000 in it).
_DEC_COMMA = re.compile(r"^[+-]?\d*,\d+(?:[eE][+-]?\d+)?$")
_DEC_POINT = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_PLAIN = re.compile(r"^[+-]?\d+(?:[eE][+-]?\d+)?$")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:[.,\u00a0\u202f' ]\d{3})+(?:[.,]\d+)?$")
_ONE_GROUP = re.compile(r"^[+-]?\d{1,3}[.,]\d{3}$")
_GROUP_LOOKALIKE = re.compile(r"^[+-]?[1-9]\d{0,2}[.,]\d{3}$")
_WHOLE_3 = re.compile(r"^[+-]?\d{3}$")
_MISSING = ("n.d.", "n.v.", "nd", "n/a", "na", "nan", "-", "--")


def missing_marks():
    """The cell texts that stand for a missing value, in the spellings pandas needs."""
    return sorted({m for mark in _MISSING for m in (mark, mark.upper(), mark.capitalize())})


# The cell texts that pandas reads as missing by itself (its default na_values).
_PANDAS_MISSING = frozenset(("", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
                             "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a",
                             "nan", "null"))


def is_number_cell(cell):
    """True when the worker can read the cell text as a number (also inf) or takes it as a
    missing value (empty, n.d., NULL, #N/A and the other marks pandas knows)."""
    cell = cell.strip()
    if cell in _PANDAS_MISSING or cell in missing_marks():
        return True
    if "_" in cell:                                # float() accepts 1_000, pandas does not
        return False
    try:
        float(cell)
    except ValueError:
        return False
    return True


def read_number(cell):
    """float of a cell of a text column as the worker reads it: spaces around the text are
    ignored and a missing mark (empty, n.d., NULL, #N/A, ...) is NaN. ValueError for text."""
    if isinstance(cell, str):
        cell = cell.strip()
        if cell in _PANDAS_MISSING or cell in missing_marks():
            return float("nan")
    return float(cell)


class TableError(ValueError):
    """A text table that cannot be read without guessing (main.py ends with exit code 2)."""


def _cell_kind(cell):
    """"thousands", "comma", "point", "plain" (a whole number) or None (not a number)."""
    cell = cell.strip()
    if _THOUSANDS.match(cell) and not _ONE_GROUP.match(cell):
        return "thousands"
    if _DEC_COMMA.match(cell):
        return "comma"
    if _DEC_POINT.match(cell):
        return "point"
    if _PLAIN.match(cell):
        return "plain"
    return None


def numeric_columns(rows):
    """{column index: its non-empty cells} for the columns of a table (rows without the
    header) in which every non-empty cell is a number. Empty cells and the marks n.d., n/a,
    na, nan, - and -- are skipped. A column with other text in it is not numeric."""
    out = {}
    for j in range(max((len(r) for r in rows), default=0)):
        cells = [r[j].strip() for r in rows if j < len(r)]
        cells = [c for c in cells if c and c.lower() not in _MISSING]
        if cells and all(_cell_kind(c) for c in cells):
            out[j] = cells
    return out


def check_columns(rows, names=None, one_group=False):
    """(decimal sign "," or ".", set of numeric column indices) of a table given as rows
    without the header (see numeric_columns). Raises TableError, naming the column and the
    first cell, for a table that cannot be read without guessing: a thousands separator, a
    decimal comma next to a decimal point, and (one_group) a column of whole numbers of
    three digits with cells such as 1.000 or 1,000 among them."""
    cols = numeric_columns(rows)

    def label(j):
        return f"column '{names[j]}'" if names and j < len(names) and names[j] else f"column {j + 1}"

    first = {}
    for j, cells in cols.items():
        for c in cells:
            kind = _cell_kind(c)
            if kind == "thousands":
                raise TableError(f"{label(j)}: '{c}' has a thousands separator (such as 1.234,5 "
                                 f"or 1 234); the number cannot be read without guessing. Export "
                                 f"the numbers without thousands separators")
            first.setdefault(kind, (j, c))
        if one_group:
            ones = [c for c in cells if _GROUP_LOOKALIKE.match(c)]
            others = [c for c in cells if not _GROUP_LOOKALIKE.match(c)]
            whole = [c for c in others if _WHOLE_3.match(c)]
            if ones and whole and all(_PLAIN.match(c) for c in others):
                raise TableError(f"{label(j)}: '{ones[0]}' may be a thousands number (1000) or "
                                 f"a decimal number (1.0) next to the whole number '{whole[0]}'; "
                                 f"it cannot be read without guessing. Write 1000 for a thousand")
    if "comma" in first and "point" in first:
        (jc, cc), (jp, cp) = first["comma"], first["point"]
        raise TableError(f"some numbers have a decimal comma and some a decimal point "
                         f"({label(jc)}: '{cc}', {label(jp)}: '{cp}'); use one decimal sign in "
                         f"the whole table")
    return ("," if "comma" in first else "."), set(cols)


def check_text_in_number_columns(rows, names=None, lines=None):
    """Raises a TableError for a column that is mostly numbers, with at least one decimal
    comma among them, and has another text cell: the numbers could not be read, and the
    message names the column and the first text cell. rows are the rows without the header,
    lines their line numbers in the file (default: 2, 3, ...)."""
    for j in range(max((len(r) for r in rows), default=0)):
        cells = [(i, r[j].strip()) for i, r in enumerate(rows) if j < len(r)]
        cells = [(i, c) for i, c in cells if c and c.lower() not in _MISSING]
        kinds = [_cell_kind(c) for _, c in cells]
        numbers = [k for k in kinds if k in ("comma", "point", "plain")]
        if "comma" in numbers and len(numbers) * 2 >= len(cells) and None in kinds:
            i, cell = next((i, c) for (i, c), k in zip(cells, kinds) if k is None)
            col = f"column '{names[j]}'" if names and j < len(names) and names[j] else f"column {j + 1}"
            raise TableError(f"{col}: '{cell}' (line {lines[i] if lines else i + 2}) is text, the other cells are "
                             f"numbers. Replace it by a number or leave the cell empty "
                             f"(n.d. and n.v. also mark a missing value)")


def check_header_names(names, source):
    """Raises a TableError when two header names are written differently but are the same once
    the spaces around them are removed (the fits ignore those spaces). Empty names (the empty
    cells that follow the data in an Excel export) and names that are written exactly alike
    (pandas numbers them note, note.1) are left alone. `source` is the file name for the
    message."""
    seen = {}
    for raw in names:
        key = raw.strip() if isinstance(raw, str) else raw
        if key == "" or key != key:                    # an empty cell, or a missing name (nan)
            continue
        if key in seen and seen[key] != raw:
            raise TableError(f"{source}: the columns {seen[key]!r} and {raw!r} have the same name "
                             f"without the spaces around it; rename one of them")
        seen.setdefault(key, raw)


def sep_name(sep):
    return {"\t": "tab", ",": "comma", ";": "semicolon", " ": "space"}.get(sep, repr(sep))


def table_format_line(name, sep, decimal):
    """One line that says what was detected in a text table."""
    return (f"{name}: separator {sep_name(sep)}, decimal sign "
            f"{'comma' if decimal == ',' else 'point'}")


def is_excel_file(path):
    return str(path).lower().endswith((".xlsx", ".xlsm", ".xls"))


def read_table_text(path):
    """(text, sep, decimal) of a CSV table for the pandas reader. The separator is ';' if
    the first line has one, else a tab if it has one, else ','. With ';' or a tab the
    numbers may have a decimal comma; the text then has decimal points, so the numbers are
    the same as from the table written with points. A UTF-8 byte order mark and Windows
    line ends are accepted. Raises TableError for a table that cannot be read without
    guessing."""
    with open(path, "rb") as handle:
        raw = handle.read()
    name = os.path.basename(str(path))
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise TableError(f"{name} is not UTF-8 text; save it as 'CSV UTF-8'") from None
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    sep = ";" if ";" in first else "\t" if "\t" in first else ","
    forced = re.match(r"sep=(.)[ \t]*\r?\n", text)
    if forced:                                    # a first line `sep=;` as some Excel exports write
        text = "\n" + text[forced.end():]          # a blank line keeps the line numbers of the file
        sep = forced.group(1)
    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
        rows, lines = [], []
        for r in reader:
            if r:
                rows.append(r)
                lines.append(reader.line_num)
    except csv.Error as exc:
        raise TableError(f"{name} cannot be read as a table ({exc})") from None
    width = len(rows[0]) if rows else 0
    if sep == "," and any(len(r) > width for r in rows):
        raise TableError(
            f"{name}: a row has more values than the header ({width}). If the numbers have "
            f"a decimal comma, the comma cannot also be the separator; save the table with "
            f"';' or a tab as separator")
    check_header_names(rows[0] if rows else [], name)
    try:
        check_text_in_number_columns(rows[1:], rows[0] if rows else None, lines[1:])
        decimal, numeric = check_columns(rows[1:], rows[0] if rows else None,
                                         one_group=sep != ",")
        if sep == "," and any(_cell_kind(c) == "comma" for j in numeric for c in
                              (r[j] for r in rows[1:] if j < len(r))):
            raise TableError("numbers with a decimal comma in a comma-separated table; the comma "
                             "cannot be separator and decimal sign. Save the table with ';' or "
                             "a tab as separator")
    except TableError as exc:
        raise TableError(f"{name}: {exc}") from None
    if decimal == ".":
        return text, sep, decimal
    out = io.StringIO()
    done = 0                                      # lines written so far
    for i, (r, line) in enumerate(zip(rows, lines)):
        piece = io.StringIO()
        csv.writer(piece, delimiter=sep, lineterminator="\n").writerow(
            [c.strip().replace(",", ".") if i and j in numeric and _cell_kind(c) == "comma"
             else c for j, c in enumerate(r)])
        # blank lines stay blank, so that a message can name the line of the file
        written = piece.getvalue()
        pad = max(0, line - done - written.count("\n"))
        out.write("\n" * pad + written)
        done += pad + written.count("\n")
    return out.getvalue(), sep, decimal


_DATA_TOKEN = re.compile(r"^[+-]?[\d.,]*\d[\d.,]*(?:[eE][+-]?\d+)?$")


def _is_data_line(line):
    """A line of numbers: not empty, not a comment, every token looks like a number."""
    line = line.strip()
    if not line or line.startswith("#"):
        return False
    return all(_DATA_TOKEN.match(t) for t in re.split(r"[;\t\s]+", line) if t)


def read_numeric_table(path):
    """(rows, sep, decimal) of a text file of numbers: comma, semicolon, tab or space
    separated; lines before the first row of numbers (a header, comments) are skipped, and so
    are empty lines, rows of empty cells (;; or ,,) and lines that start with #; any other
    line after the first row is refused. The separator and the decimal
    sign come from the lines of numbers only (a comment or header line with a ';' counts for
    nothing). With ';' or a tab in them the numbers may have a decimal comma (only then is a
    comma not a separator). Raises TableError when the numbers cannot be read without
    guessing, ValueError when no row is left."""
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        lines = handle.read().split("\n")
    data = [ln for ln in lines if _is_data_line(ln)]
    block = any(";" in ln or "\t" in ln for ln in data)
    name = os.path.basename(str(path))
    decimal = "."
    if block:
        grid = [[c for c in re.split(r"[;\t]" if re.search(r"[;\t]", ln) else r"\s+", ln.strip())]
                for ln in data]
        try:
            decimal, _ = check_columns(grid, one_group=True)
        except TableError as exc:
            raise TableError(f"{name}: {exc}") from None
    sep = (";" if any(";" in ln for ln in data) else "\t" if block else
           "," if any("," in ln for ln in data) else " ")
    rows = []
    for n, line in enumerate(lines, start=1):
        if decimal == ",":
            parts = [p.replace(",", ".") for p in re.split(r"[;\t\s]+", line.strip()) if p]
        else:
            parts = [p for p in line.replace(";", ",").replace("\t", ",").replace(" ", ",")
                     .strip().split(",") if p]
        if not parts:                             # an empty line or a row of empty cells (;;)
            continue
        try:
            row = [float(p) for p in parts]
        except ValueError:
            row = None
        if row and all(math.isfinite(v) for v in row):
            rows.append(row)
        elif rows and line.strip() and not line.strip().startswith("#"):
            why = ("a number in quotes; write the numbers without quotes and use ';' or a tab "
                   "as separator" if '"' in line else "text or a missing value between rows")
            raise TableError(f"{name}: line {n} ({line.strip()[:40]!r}) is not a row of numbers: "
                             f"{why}. Remove or correct the line")
    if not rows:
        raise ValueError(f"{path}: no rows of numbers")
    return rows, sep, decimal


def read_numeric_rows(path):
    """Rows of numbers from a text file; see read_numeric_table."""
    return read_numeric_table(path)[0]


def parse_temperature_list(values, max_count=200):
    """['2.0', '2.27'] or ['1.5:3.0:0.05'] (start:stop:step, stop included) -> floats > 0."""
    temps = []
    for v in values:
        if ":" in str(v):
            try:
                a, b, s = (float(p) for p in str(v).split(":"))
            except ValueError:
                raise ValueError(f"temperature range {v!r}: write start:stop:step") from None
            if not s > 0 or b < a:
                raise ValueError(f"temperature range {v!r}: write start:stop:step with step > 0")
            n = int((b - a) / s + 1e-9) + 1
            if n > max_count:
                raise ValueError(f"temperature range {v!r} has {n} values; at most {max_count}")
            temps.extend(round(a + i * s, 10) for i in range(n))
        else:
            try:
                temps.append(float(v))
            except ValueError:
                raise ValueError(f"cannot read the temperature {v!r}") from None
    if not temps or min(temps) <= 0 or not all(math.isfinite(t) for t in temps):
        raise ValueError("temperatures must be positive numbers")
    return temps


# ── units ───────────────────────────────────────────────────────────────────

_TIME_UNITS = {"s": 1.0, "sec": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0}
_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"


def parse_time(text) -> float:
    """'201h', '30min', '2d', '3600s' or a plain number of seconds -> seconds."""
    if isinstance(text, (int, float)) and math.isfinite(text) and text > 0:
        return float(text)
    m = re.fullmatch(_NUM + r"\s*([a-z]*)", str(text).strip())
    if not m or m.group(2) not in ("",) + tuple(_TIME_UNITS):
        raise ValueError(f"cannot read the time {text!r}; write e.g. 201h, 30min, 3600")
    value = float(m.group(1)) * _TIME_UNITS.get(m.group(2) or "s")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"time {text!r} must be positive")
    return value


def parse_temperature(text) -> float:
    """'1100C' (Celsius), '1373K' or a plain number (Kelvin) -> Kelvin."""
    if isinstance(text, (int, float)):
        return float(text)
    m = re.fullmatch(r"(-?" + _NUM[1:-1] + r")\s*([CcKk]?)", str(text).strip())
    if not m:
        raise ValueError(f"cannot read the temperature {text!r}; write e.g. 1100C or 1373K")
    value = float(m.group(1)) + (273.15 if m.group(2) in ("C", "c") else 0.0)
    if value <= 0:
        raise ValueError(f"temperature {text!r} is not above 0 K")
    return value


LENGTH_UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "µm": 1e-6, "nm": 1e-9}

# Standard atomic weights (g/mol) for the wt% -> at% conversion.
ATOMIC_MASS = {
    "H": 1.008, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999, "Mg": 24.305,
    "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Ti": 47.867, "V": 50.942,
    "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546,
    "Zn": 65.38, "Ga": 69.723, "Ge": 72.630, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95,
    "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Sn": 118.71, "Hf": 178.49,
    "Ta": 180.95, "W": 183.84, "Re": 186.21, "Ir": 192.22, "Pt": 195.08, "Au": 196.97,
    "Pb": 207.2,
}


def parse_pair(text):
    """'Co,Al' -> ('Co', 'Al'): base element, then the element the column holds."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(f"--to-atpct needs BASE,SOLUTE such as Co,Al, not {text!r}")
    for p in parts:
        if p not in ATOMIC_MASS:
            raise ValueError(f"unknown element {p!r} (known: {', '.join(sorted(ATOMIC_MASS))})")
    return parts[0], parts[1]


# ── columns of a layer table and of a profile ───────────────────────────────

# Names that count as a column of its kind. A name is cut into words (at every sign that is
# not a letter and between a small and a capital letter), so "Zeit_min" is zeit + min and
# "thickness" is not time although it contains a t.
LAYER_T_WORDS = ("time", "t", "zeit", "duration", "dauer", "gl\u00fchzeit", "gluehzeit",
                 "gl\u00fchdauer", "auslagerungszeit", "haltezeit")
LAYER_W_WORDS = ("width", "w", "thickness", "layer", "dicke", "breite", "schichtdicke")
PROFILE_X_WORDS = ("pos", "position", "distance", "depth", "ort", "abstand")
# "x" counts as position only alone or with a length unit (x, x_um, x [mm]). In x_Al it is the
# mole fraction of Al, a concentration.
TIME_UNIT_WORDS = {"s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s", "sek": "s",
                   "sekunde": "s", "sekunden": "s",
                   "min": "min", "mins": "min", "minute": "min", "minutes": "min", "minuten": "min",
                   "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h", "std": "h",
                   "stunde": "h", "stunden": "h", "d": "d", "day": "d", "days": "d", "tag": "d",
                   "tage": "d"}
LENGTH_UNIT_WORDS = {"m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
                     "mm": "mm", "millimeter": "mm", "millimeters": "mm", "millimetre": "mm",
                     "millimetres": "mm",
                     "um": "um", "\u00b5m": "um", "\u03bcm": "um", "micron": "um", "microns": "um",
                     "micrometer": "um", "micrometers": "um", "micrometre": "um", "micrometres": "um",
                     "mikrometer": "um",
                     "nm": "nm", "nanometer": "nm", "nanometers": "nm", "nanometre": "nm",
                     "nanometres": "nm"}


# Units that the kit does not know. A column name that carries one stops a layer fit. The
# first sets hold words that count as a unit when they stand as their own word after the quantity
# word (thickness_cm, time ms). The "in brackets only" sets hold words that are also ordinary
# words or one letter (in, us, y): they count only inside brackets, [in] or (us).
UNKNOWN_TIME_UNIT_WORDS = frozenset((
    "fs", "femtosecond", "femtoseconds", "femtosekunde", "femtosekunden",
    "ps", "picosecond", "picoseconds", "pikosekunde", "pikosekunden",
    "ns", "nanosecond", "nanoseconds", "nanosekunde", "nanosekunden",
    "\u03bcs", "microsecond", "microseconds", "mikrosekunde", "mikrosekunden",
    "ms", "millisecond", "milliseconds", "millisekunde", "millisekunden",
    "msec", "msecs", "usec", "usecs", "\u03bcsec", "\u03bcsecs", "nsec", "nsecs", "psec", "psecs",
    "wk", "wks", "week", "weeks", "woche", "wochen",
    "month", "months", "monat", "monate",
    "yr", "yrs", "year", "years", "jahr", "jahre"))
UNKNOWN_TIME_UNIT_WORDS_IN_BRACKETS = frozenset(("us", "mo", "y"))
UNKNOWN_LENGTH_UNIT_WORDS = frozenset((
    "km", "kilometer", "kilometers", "kilometre", "kilometres",
    "dm", "decimeter", "decimeters", "decimetre", "decimetres", "dezimeter",
    "cm", "centimeter", "centimeters", "centimetre", "centimetres", "zentimeter",
    "pm", "picometer", "picometers", "picometre", "picometres", "pikometer",
    "\u00e5", "angstrom", "angstroms", "angstroem", "\u00e5ngstr\u00f6m",
    "inch", "inches", "zoll", "mil", "mils"))
UNKNOWN_LENGTH_UNIT_WORDS_IN_BRACKETS = frozenset(("in",))
_BRACKET_PARTS = re.compile(r"\(([^()]*)\)|\[([^\[\]]*)\]|\{([^{}]*)\}")
_BRACKET_UNIT = re.compile(r"(?:in\s+)?([^\W\d_]+)\.?", re.IGNORECASE)
# Two-letter units that are also ordinary text (PM, "pm alloy"): outside brackets they count
# only in lower case.
_LOWER_CASE_UNITS = ("pm", "dm", "km")


def name_words(name, numbers=False, keep_case=False):
    """The lower-case words of a column name: letters only, split at other signs and at a
    small letter followed by a capital. With numbers, the numbers in the name stand between
    the words; with keep_case, the words keep their capitals."""
    text = re.sub(r"([a-z\u00e4\u00f6\u00fc\u00df])([A-Z\u00c4\u00d6\u00dc])", r"\1 \2", str(name))
    found = re.findall(r"[^\W\d_]+|\d+(?:[.,]\d+)?" if numbers else r"[^\W\d_]+", text)
    return found if keep_case else [w.lower() for w in found]


def has_word(name, words):
    return any(w in words for w in name_words(name))


TEMPERATURE_UNIT_WORDS = ("c", "k", "celsius", "kelvin")


def is_temperature_name(name):
    """True for T_C, T_K, T (K), T [\u00b0C], T_anneal (\u00b0C), T_max_C: the letter t with a
    temperature unit after it is a temperature, not a time. The lone column t stays a time. A
    name with another time word or a time unit (t (h) at 500 C, Time t (min) 900C) is a time
    that names the anneal temperature, and so is a unit that follows a number (t at 500 C)."""
    found = name_words(unicodedata.normalize("NFKC", str(name)), numbers=True)
    if any(w in LAYER_T_WORDS and w != "t" or w in TIME_UNIT_WORDS for w in found):
        return False
    return any(w == "t" and any(u in TEMPERATURE_UNIT_WORDS and not found[j - 1][0].isdigit()
                                for j, u in enumerate(found) if j > i)
               for i, w in enumerate(found))


def column_unit(name, words, unit_words):
    """The unit that a column name carries ("Zeit_min" -> "min", "Dicke (um)" -> "um"), or
    None when it carries none or more than one. The first word of `words` is left out."""
    found = name_words(name)
    for i, w in enumerate(found):
        if w in words:
            del found[i]
            break
    units = {unit_words[w] for w in found if w in unit_words}
    return units.pop() if len(units) == 1 else None


def unknown_unit(name, words, unit_words, unknown, in_brackets):
    """The unit in a column name that the kit does not know ("thickness_cm" -> "cm",
    "time (ms)" -> "ms", "t [weeks]" -> "weeks"), as written in the name, or None. A word
    counts as a unit when it is in brackets (alone, or after "in": [in cm]) or, for the words
    in `unknown`, stands as its own word after the quantity word (the first word of `words`; a
    name without one is searched whole). `in_brackets` holds the words that count inside
    brackets only; "us" also counts as the last word right after the quantity word (time_us).
    An unknown unit in brackets counts unless another bracket holds a unit the kit knows
    (unit_words). Outside brackets, a name that also carries a known unit is in doubt and
    gives None (time_S1_ms)."""
    text = unicodedata.normalize("NFKC", str(name))
    in_bracket, bracket_known = [], False
    for match in _BRACKET_PARTS.finditer(text):
        content = next(g for g in match.groups() if g is not None).strip()
        unit = _BRACKET_UNIT.fullmatch(content)
        if not unit:
            continue
        low = unit.group(1).lower()
        if low in unknown or low in in_brackets:
            in_bracket.append(unit.group(1))
        elif low in unit_words:
            bracket_known = True
    if in_bracket and not bracket_known:
        return in_bracket[0]
    written = name_words(text, keep_case=True)
    spoken = [w.lower() for w in written]
    start = next((i + 1 for i, w in enumerate(spoken) if w in words), 0)
    found = in_bracket + [w for w, low in zip(written[start:], spoken[start:])
                          if low in unknown and (low not in _LOWER_CASE_UNITS or w == low)]
    if start and spoken[start:] == ["us"] and "us" in in_brackets:
        found.append("us")
    if not found or any(w in unit_words for w in spoken[start:]):
        return None
    return found[0]


_TRANSFORMED = ("^", "**", "\u00b2", "\u221a", "sqrt", "squared", "wurzel", "quadrat")


def is_transformed(name):
    """True for a name such as w^2, sqrt time, t^0.5: a column made for a parabolic plot,
    not the time or the width."""
    low = str(name).lower()
    return any(m in low for m in _TRANSFORMED)


def choose_layer_columns(cols, numeric, t_name=None, w_name=None, text_cells=None,
                         unreadable=None):
    """(time column, width column) of a layer table with the column names `cols`, of which
    `numeric` are numbers. A name given with --t-col or --w-col counts. Else the numeric
    column whose name has a time word (or a width word) as a whole word; a name that holds a
    power or a root (w^2, sqrt time) does not count. When that does not decide, a TableError
    names the columns found and the options. text_cells maps a column name to (first text
    cell, line number) for the message about a column with fitting name that is not numeric.
    unreadable is the same for the cells that the worker cannot read as a number or a missing
    mark: a column given by option is refused only when it is in there (without it, when it is
    not numeric)."""
    for given in (t_name, w_name):
        if given and given not in cols:
            raise TableError(f"column {given!r} not found; columns: {list(cols)}")
    if t_name and t_name == w_name:
        raise TableError(f"--t-col and --w-col name the same column {t_name!r}")
    pool = [c for c in numeric if c not in (t_name, w_name)]

    def choose(given, words, label, option):
        if given:
            if given not in numeric and (unreadable is None or given in unreadable):
                cell, line = ((text_cells if unreadable is None else unreadable) or {}).get(
                    given, (None, None))
                where = f" ({cell!r} in line {line})" if cell is not None else ""
                raise TableError(f"column {given!r} contains text{where}; the fit needs numbers "
                                 f"only. Remove the row of units or other text and put the "
                                 f"unit in the column name")
            return given
        hits = [c for c in pool if has_word(c, words) and not is_temperature_name(c)]
        plain = [c for c in hits if not is_transformed(c)]
        if len(plain) > 1:
            raise TableError(f"{label}: several columns fit ({', '.join(map(repr, plain))}); "
                             f"columns found: {list(cols)}. Choose one with {option} NAME")
        if not plain and hits:
            raise TableError(f"{label}: column {hits[0]!r} holds a power or a root, not the "
                             f"measured value. Choose the columns with --t-col NAME --w-col NAME; "
                             f"columns found: {list(cols)}")
        if not plain:
            for c in cols:
                if (c not in numeric and c not in (t_name, w_name) and has_word(c, words)
                        and not is_temperature_name(c)):
                    cell, line = (text_cells or {}).get(c, (None, None))
                    where = f" ({cell!r} in line {line})" if cell is not None else ""
                    raise TableError(f"column {c!r} contains text{where}; the fit needs numbers "
                                     f"only. Remove the row of units or other text and put the "
                                     f"unit in the column name")
        return plain[0] if plain else None

    t_col = choose(t_name, LAYER_T_WORDS, "time column", "--t-col")
    w_col = choose(w_name, LAYER_W_WORDS, "width column", "--w-col")
    if t_col is not None and t_col == w_col:
        raise TableError(f"column {t_col!r} fits both time and width; columns found: {list(cols)}. "
                         f"Choose them with --t-col NAME --w-col NAME")
    if t_col is None or w_col is None:
        what = "time or width" if t_col is None and w_col is None else ("time" if t_col is None else "width")
        raise TableError(
            f"cannot tell which column is the {what}; columns found: {list(cols)}. Choose them "
            f"with --t-col NAME --w-col NAME (names that count as time: {', '.join(LAYER_T_WORDS)}; "
            f"as width: {', '.join(LAYER_W_WORDS)})")
    return t_col, w_col


def is_x_name(name):
    """True for the names x, x_um, x [mm], x in um: the letter x with nothing but a length
    unit next to it."""
    found = name_words(name)
    return "x" in found and all(w == "x" or w == "in" or w in LENGTH_UNIT_WORDS for w in found)


def choose_x_column(cols, numeric, name=None):
    """The position column of a profile: the one given, else the numeric column whose name
    has a position word as a whole word or is x (alone or with a length unit), else the one
    whose name contains "pos" (xpos, Messposition; not composition), else None (the caller takes the first
    numeric column). Several fitting names: TableError with the option --x-col."""
    if name:
        if name not in cols:
            raise TableError(f"column {name!r} not found; columns: {list(cols)}")
        return name
    for hits in ([c for c in numeric if has_word(c, PROFILE_X_WORDS) or is_x_name(c)],
                 [c for c in numeric if "pos" in str(c).lower() and "compos" not in str(c).lower()]):
        if len(hits) > 1:
            raise TableError(f"position column: several columns fit ({', '.join(map(repr, hits))}); "
                             f"columns found: {list(cols)}. Choose one with --x-col NAME")
        if hits:
            return hits[0]
    return None


def layer_unit(params, key, col, words, unit_words, default, option, unknown=None):
    """(unit, "option" or "default") of the time or width column of a layer table. Stops
    with a TableError when the column name carries another unit, or (unknown = (words,
    words in brackets only, the units the kit knows as text)) a unit that the kit does not
    know."""
    unit = params.get(key) or default
    source = "option" if params.get(key) else "default"
    if unknown:
        bad = unknown_unit(col, words, unit_words, unknown[0], unknown[1])
        if bad:
            clash = (f", and --{option} is {unit}: the two contradict each other" if params.get(key)
                     else "")
            raise TableError(f"column {col!r} has the unit {bad!r}, which the kit does not know{clash}. "
                             f"Convert the column to a unit the kit knows ({unknown[2]}) and give "
                             f"--{option}, or rename the column so that its name carries no unit")
    claimed = column_unit(col, words, unit_words)
    if claimed and claimed != {"\u00b5m": "um", "\u03bcm": "um"}.get(unit, unit):
        origin = f"--{option} is {unit}" + (" (the default)" if source == "default" else "")
        raise TableError(f"column {col!r} is in {claimed}, but {origin}. Give --{option} {claimed} "
                         f"or correct the column name")
    return unit, source


def layer_units(params, t_col, w_col):
    """((unit, source) of the time column, (unit, source) of the width column); the default
    units are s and um."""
    return (layer_unit(params, "unit_t", t_col, LAYER_T_WORDS, TIME_UNIT_WORDS, "s", "unit-t",
                       (UNKNOWN_TIME_UNIT_WORDS, UNKNOWN_TIME_UNIT_WORDS_IN_BRACKETS,
                        "s, min, h, d")),
            layer_unit(params, "unit_w", w_col, LAYER_W_WORDS, LENGTH_UNIT_WORDS, "um", "unit-w",
                       (UNKNOWN_LENGTH_UNIT_WORDS, UNKNOWN_LENGTH_UNIT_WORDS_IN_BRACKETS,
                        "m, mm, um, nm")))


def check_layer_times(times, name="time"):
    """Stops with a TableError for a negative time or a table without a time above 0. A row
    at time 0 is allowed (it counts for k, not for the exponent)."""
    finite = [v for v in times if math.isfinite(v)]
    negative = [v for v in finite if v < 0]
    if negative:
        raise TableError(f"column {name!r} has a negative time ({negative[0]:g}); an anneal time "
                         f"cannot be negative. Correct or remove the row")
    if not any(v > 0 for v in finite):
        raise TableError(f"column {name!r} has no time above 0; the fit needs at least one "
                         f"anneal time above 0")


def check_layer_table(text, sep, params):
    """Before the run: the columns, units and times of a layer table given as CSV text (see
    read_table_text). Raises TableError as the worker would, so that main.py can stop with
    exit code 2 before a run folder exists."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
    rows, lines = [], []
    for r in reader:
        if r:
            rows.append(r)
            lines.append(reader.line_num)
    if not rows:
        return
    names = [c.strip() for c in rows[0]]
    numeric_idx = numeric_columns(rows[1:])
    numeric = [names[j] for j in sorted(numeric_idx) if j < len(names)]
    text_cells, unreadable = {}, {}
    for j, name in enumerate(names):
        if j in numeric_idx:
            continue
        for r, line in zip(rows[1:], lines[1:]):
            cell = r[j].strip() if j < len(r) else ""
            if cell and cell.lower() not in _MISSING and not _cell_kind(cell):
                text_cells.setdefault(name, (cell, line))
                if not is_number_cell(cell):
                    unreadable[name] = (cell, line)
                    break
    for option, given in (("t-col", params.get("t_col")), ("w-col", params.get("w_col"))):
        if given and names.count(given) > 1:
            raise TableError(f"column {given!r} occurs {names.count(given)} times in the header, "
                             f"so --{option} cannot tell which one is meant. Rename all but one")
    t_col, w_col = choose_layer_columns(names, numeric, params.get("t_col"), params.get("w_col"),
                                        text_cells, unreadable)
    layer_units(params, t_col, w_col)
    j = names.index(t_col)
    times = []
    for r in rows[1:]:
        try:
            times.append(float(r[j]))
        except (IndexError, ValueError):
            pass
    check_layer_times(times, t_col)
