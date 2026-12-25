"""Small parsers shared by main.py and the workers. Standard library only.

- A whitelist evaluator for D(c) expressions such as "1e-13*exp(3*c)". It walks the
  syntax tree and never calls eval(): numbers, the name c, + - * / **, unary minus,
  parentheses and the functions exp, log, sqrt are allowed; everything else is refused.
- Time and temperature strings: "201h", "30min", "3600" (seconds); "1100C", "1373K".
"""
from __future__ import annotations

import ast
import collections
import csv
import datetime
import io
import math
import numbers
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


# ── cells and tables ────────────────────────────────────────────────────────

# A number cell is one of these. One group alone (1,234 or 1.234) is a decimal number, except in
# the case that check_number_cells refuses (a column of whole numbers with cells such as 1.000).
_DEC_COMMA = re.compile(r"^[+-]?\d*,\d+(?:[eE][+-]?\d+)?$")
_DEC_POINT = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_PLAIN = re.compile(r"^[+-]?\d+(?:[eE][+-]?\d+)?$")
_INF = re.compile(r"^[+-]?(?:inf|infinity)$", re.IGNORECASE)
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(?:[.,\u00a0\u202f' ]\d{3})+(?:[.,]\d+)?$")
_ONE_GROUP = re.compile(r"^[+-]?\d{1,3}[.,]\d{3}$")
_GROUP_LOOKALIKE = re.compile(r"^[+-]?[1-9]\d{0,2}[.,]\d{3}$")
_WHOLE_3 = re.compile(r"^[+-]?\d{3}$")

# The one list of missing marks, compared in lower case and without the spaces around a cell.
# The first rows are what pandas reads as missing by itself, the last row is the kit's own.
MISSING_MARKS = frozenset((
    "", "#n/a", "#n/a n/a", "#na", "-1.#ind", "-1.#qnan", "-nan", "1.#ind", "1.#qnan", "<na>",
    "n/a", "na", "nan", "null", "none",
    "n.d.", "n.v.", "nd", "-", "--"))


# What pandas reads as missing by itself, compared exactly (no case folding, no spaces). Version
# 0.1.0 of the kit let pandas decide which columns hold numbers when it guessed a column. A
# column is a number column in that sense when it holds numbers and these marks only.
PANDAS_MARKS = frozenset((
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"))


def cell_kind(cell):
    """The one test for a cell of a table. "missing" (a mark of MISSING_MARKS, an empty cell,
    nan), "inf", "plain" (a whole number, or any number that is not a text), "point" (0.5),
    "comma" (0,5), "thousands" (1.234,5  1 234) or None for text. A cell of an XLSX sheet may
    be a number already; a bool or a date is text."""
    if cell is None:
        return "missing"
    if isinstance(cell, numbers.Real) and not isinstance(cell, bool):
        return "missing" if cell != cell else "plain"
    if not isinstance(cell, str):
        return None
    cell = cell.strip()
    if cell.lower() in MISSING_MARKS:
        return "missing"
    if _INF.match(cell):
        return "inf"
    if _THOUSANDS.match(cell) and not _ONE_GROUP.match(cell):
        return "thousands"
    if _DEC_COMMA.match(cell):
        return "comma"
    if _DEC_POINT.match(cell):
        return "point"
    if _PLAIN.match(cell):
        return "plain"
    return None


def read_number(cell):
    """float of a cell as the fit reads it: a missing mark is NaN, a decimal comma is a point,
    spaces around the text are ignored. ValueError for text and for a thousands number."""
    kind = cell_kind(cell)
    if kind is None or kind == "thousands":
        raise ValueError(f"not a number: {cell!r}")
    if kind == "missing":
        return float("nan")
    return float(cell.strip().replace(",", ".")) if isinstance(cell, str) else float(cell)


class TableError(ValueError):
    """A text table that cannot be read without guessing (main.py ends with exit code 2)."""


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


def _unique_names(raw):
    """The header as pandas names it: a name written twice becomes name, name.1, name.2 and an
    empty one Unnamed: 3."""
    seen, out, used = {}, [], set(raw)
    for j, name in enumerate(raw):
        if name == "":
            name = f"Unnamed: {j}"
        if name in seen:
            base = name
            while name in used or name in seen:
                seen[base] += 1
                name = f"{base}.{seen[base]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


class Table:
    """The cells of one table, from a CSV file (read_table) or an XLSX sheet (from_frame).
    names: the column names, spaces around them removed, unique (a doubled name has .1 .2 added).
    raw: the names as written in the file (without the spaces), so that a name written twice can
    be told. columns: per column the list of cells (text as written, numbers, None).
    lines: the line of the file of every row (default: row 0 is line 2). sep: the separator of
    a CSV, else None."""

    def __init__(self, names, columns, lines=None, raw=None, sep=None, source="table"):
        self.raw = list(raw) if raw is not None else list(names)
        self.names = list(names)
        self.columns = columns
        self.lines = lines
        self.sep = sep
        self.source = source
        self._state = {}
        self._plain = {}
        self._german = None

    @classmethod
    def from_frame(cls, df, source="table"):
        """The Table of a DataFrame (a CSV file read by read_tables or an XLSX sheet).
        df.attrs["raw"] holds the header as written in the file when it is known. Without it
        the names are taken as written (a name such as c.1 is not a doubled c)."""
        names = [c.strip() if isinstance(c, str) else c for c in df.columns]
        raw = df.attrs.get("raw")
        if raw is None or len(raw) != len(names):
            raw = ["" if isinstance(n, str) and n.startswith("Unnamed: ") else n for n in names]
        return cls(names, [df[c].tolist() for c in df.columns], df.attrs.get("lines"), raw,
                   df.attrs.get("sep"), df.attrs.get("source", source))

    def line(self, i):
        return self.lines[i] if self.lines else i + 2

    def state(self, j):
        """(how many numbers column j holds, (first text cell, its line) or None). Missing marks
        count for neither."""
        if j not in self._state:
            count, text = 0, None
            for i, cell in enumerate(self.columns[j]):
                kind = cell_kind(cell)
                if kind is None:
                    text = (str(cell).strip(), self.line(i))
                    break
                count += kind != "missing"
            self._state[j] = (count, text)
        return self._state[j]

    def numeric(self, j):
        """True when every cell of column j is a number or a missing mark and one is a number."""
        count, text = self.state(j)
        return text is None and count > 0

    def german(self):
        """True when the decimal sign of the whole table is the comma: a cell such as 0,5, none
        such as 0.5, no number that is not a text (XLSX) and no comma as the separator."""
        if self._german is None:
            cells = [cell for column in self.columns for cell in column]
            kinds = {cell_kind(cell) for cell in cells if isinstance(cell, str)}
            self._german = (self.sep != "," and "comma" in kinds and "point" not in kinds and all(
                isinstance(cell, str) or cell_kind(cell) in (None, "missing") for cell in cells))
        return self._german

    def plain_cell(self, cell):
        """True for a number (one with a decimal comma only in a german table) and for a mark
        that pandas reads as missing (PANDAS_MARKS)."""
        kind = cell_kind(cell)
        if not isinstance(cell, str):
            return kind in ("plain", "missing")
        return cell in PANDAS_MARKS or kind in ("plain", "point", "inf") or (kind == "comma" and self.german())

    def plain(self, j):
        """True when column j holds nothing but plain cells (plain_cell) and one is a number. A
        column with a thousands number or a mark of the kit (n.d., -) is not plain, and one with a
        decimal comma only when the whole table is written with decimal commas (german). A guess
        takes the first column if it is plain."""
        if j not in self._plain:
            self._plain[j] = (all(map(self.plain_cell, self.columns[j])) and self.state(j)[1] is None
                              and self.state(j)[0] > 0)
        return self._plain[j]


def _parse_table(text, sep, name):
    """The Table of CSV text, see read_table."""
    try:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=sep)
        rows, lines = [], []
        for r in reader:
            if r and (rows or any(c.strip() for c in r)):    # a line of spaces before the header is empty
                rows.append(r)
                lines.append(reader.line_num)
    except csv.Error as exc:
        raise TableError(f"{name} cannot be read as a table ({exc})") from None
    if not rows:
        raise TableError(f"{name} is empty")
    width = len(rows[0])
    check_header_names(rows[0], name)
    body = []
    for r, line in zip(rows[1:], lines[1:]):
        if len(r) > width and any(c.strip() for c in r[width:]):
            hint = (" If the numbers have a decimal comma, the comma cannot also be the "
                    "separator; save the table with ';' or a tab as separator" if sep == "," else "")
            raise TableError(f"{name}: line {line} has more values than the header ({width}).{hint}")
        body.append(r[:width] + [""] * (width - len(r)))
    raw = [c.strip() for c in rows[0]]
    return Table(_unique_names(raw), [[r[j] for r in body] for j in range(width)], lines[1:], raw,
                 sep, name)


def check_number_cells(columns, one_group=True, sep=None):
    """The decimal sign ("," or ".") of the number cells in `columns`, a list of (label, cells).
    Raises TableError, naming the column and the first cell, for what cannot be read without
    guessing: a thousands separator, a decimal comma next to a decimal point, a decimal comma in
    a comma-separated table, and (one_group) a column of whole numbers of three digits with
    cells such as 1.000 or 1,000 among them."""
    first = {}
    for label, cells in columns:
        cells = [c.strip() for c in cells if isinstance(c, str)]
        kinds = [(c, cell_kind(c)) for c in cells]
        for c, kind in kinds:
            if kind == "thousands":
                raise TableError(f"{label}: '{c}' has a thousands separator (such as 1.234,5 "
                                 f"or 1 234); the number cannot be read without guessing. Export "
                                 f"the numbers without thousands separators")
            if kind in ("comma", "point"):
                first.setdefault(kind, (label, c))
        if one_group:
            numbers_ = [c for c, kind in kinds if kind in ("comma", "point", "plain")]
            ones = [c for c in numbers_ if _GROUP_LOOKALIKE.match(c)]
            others = [c for c in numbers_ if not _GROUP_LOOKALIKE.match(c)]
            whole = [c for c in others if _WHOLE_3.match(c)]
            if ones and whole and all(_PLAIN.match(c) for c in others):
                raise TableError(f"{label}: '{ones[0]}' may be a thousands number (1000) or "
                                 f"a decimal number (1.0) next to the whole number '{whole[0]}'; "
                                 f"it cannot be read without guessing. Write 1000 for a thousand")
    if "comma" in first and "point" in first:
        (lc, cc), (lp, cp) = first["comma"], first["point"]
        raise TableError(f"some numbers have a decimal comma and some a decimal point "
                         f"({lc}: '{cc}', {lp}: '{cp}'); use one decimal sign in "
                         f"the whole table")
    if sep == "," and "comma" in first:
        label, cell = first["comma"]
        raise TableError(f"{label}: '{cell}' has a decimal comma in a comma-separated table; the "
                         f"comma cannot be separator and decimal sign. Save the table with ';' or "
                         f"a tab as separator")
    return "," if "comma" in first else "."


def sep_name(sep):
    return {"\t": "tab", ",": "comma", ";": "semicolon", " ": "space"}.get(sep, repr(sep))


def table_format_line(name, sep, decimal):
    """One line that says what was detected in a text table."""
    return (f"{name}: separator {sep_name(sep)}, decimal sign "
            f"{'comma' if decimal == ',' else 'point'}")


def is_excel_file(path):
    return str(path).lower().endswith((".xlsx", ".xlsm", ".xls"))


def read_table(path):
    """The Table of a CSV file. The separator is ';' if the first line has one, else a tab if
    it has one (one at the edge of a line with commas does not count), else ','. With ';' or a
    tab the numbers may have a decimal comma. A UTF-8 byte order mark, Windows line ends and a
    first line `sep=;` as some Excel exports write it are accepted. Raises TableError for a file that is not UTF-8, empty or ragged. Which numbers
    can be read is decided for the columns that a fit uses (plan_fit), not here."""
    with open(path, "rb") as handle:
        raw = handle.read()
    name = os.path.basename(str(path))
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise TableError(f"{name} is not UTF-8 text; save it as 'CSV UTF-8'") from None
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    tab = "\t" in first and ("\t" in first.strip() or "," not in first)   # `x,c<TAB>` has commas
    sep = ";" if ";" in first else "\t" if tab else ","
    forced = re.match(r"sep=(.)[ \t]*\r?\n", text)
    if forced:                                    # a first line `sep=;` as some Excel exports write
        text = "\n" + text[forced.end():]          # a blank line keeps the line numbers of the file
        sep = forced.group(1)
    return _parse_table(text, sep, name)


_DATA_LINE_CELLS = ("comma", "point", "plain", "thousands")


def _is_data_line(line):
    """A line of numbers: not empty, not a comment, at least one cell, every cell a number
    (a row of separators only, ;; or ,,, is no data line)."""
    line = line.strip()
    if not line or line.startswith("#"):
        return False
    tokens = [t for t in re.split(r"[;\t\s]+", line) if t]
    return bool(tokens) and all(cell_kind(t) in _DATA_LINE_CELLS for t in tokens)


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
    block = any(";" in ln.strip() or "\t" in ln.strip() for ln in data)
    name = os.path.basename(str(path))
    decimal = "."
    if block:
        grid = [re.split(r"[;\t]" if re.search(r"[;\t]", ln.strip()) else r"\s+", ln.strip()) for ln in data]
        try:
            decimal = check_number_cells(
                [(f"column {j + 1}", [r[j] for r in grid if j < len(r)])
                 for j in range(max(len(r) for r in grid))])
        except TableError as exc:
            raise TableError(f"{name}: {exc}") from None
    sep = (";" if any(";" in ln for ln in data) else "\t" if block else
           "," if any("," in ln and _is_data_line(ln.replace(",", " ")) for ln in lines) else " ")
    rows = []
    for n, line in enumerate(lines, start=1):
        if re.fullmatch(r"[;,\t ]*", line.strip()):   # an empty line or a row of empty cells (;;)
            continue
        if decimal == ",":
            parts = [p.replace(",", ".") for p in re.split(r"[;\t\s]+", line.strip()) if p]
        else:
            parts = [p for p in line.replace(";", ",").replace("\t", ",").replace(" ", ",")
                     .strip().split(",") if p]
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


def name_words(name, numbers=False, keep_case=False, labels=True):
    """The lower-case words of a column name: letters only, split at other signs and at a
    small letter followed by a capital. With numbers, the numbers in the name stand between
    the words; with keep_case, the words keep their capitals. Without labels, a word that a
    digit follows right away (S1, D2, M1: a sample label) is left out."""
    text = re.sub(r"([a-z\u00e4\u00f6\u00fc\u00df])([A-Z\u00c4\u00d6\u00dc])", r"\1 \2", str(name))
    found = [m.group() for m in re.finditer(
        r"[^\W\d_]+|\d+(?:[.,]\d+)?" if numbers else r"[^\W\d_]+", text)
        if labels or not (m.group()[0].isalpha() and text[m.end():m.end() + 1].isdigit())]
    return found if keep_case else [w.lower() for w in found]


def has_word(name, words):
    return any(w in words for w in name_words(name))


TEMPERATURE_UNIT_WORDS = ("c", "k", "celsius", "kelvin")
TEMPERATURE_WORDS = ("temperature", "temperatur", "temp", "temps")
_DEGREE_UNIT = re.compile(r"[\u00b0\u00ba]\s*[CK]\b", re.IGNORECASE)


_FILLER_WORDS = ("in", "deg", "degree", "degrees", "grad")


def _bracket_unit(name):
    """The words inside the brackets of a name, one list per bracket, without filler words
    such as deg and in: T_max [K] gives [["k"]], T (deg C) gives [["c"]]."""
    return [[w for w in name_words(next(g for g in m.groups() if g is not None))
             if w not in _FILLER_WORDS] for m in _BRACKET_PARTS.finditer(name)]


def is_temperature_name(name):
    """True for T_C, T_K, T (K), T [\u00b0C], T_anneal (\u00b0C), T_min (\u00b0C), T_max_C: the
    letter t with a temperature unit after it, or in brackets, is a temperature, not a time. So are
    the words Temperature, Temperatur, Temp and a name whose only unit is a temperature unit
    (Ofen [\u00b0C]). The lone column t stays a time. A name with another time word or a time unit (t (h) at 500 C, Time
    t (min) 900C) is a time that names the anneal temperature, and so is a unit that follows a
    number (t at 500 C). A temperature unit in brackets wins over a word such as min or max in the
    name, unless another bracket holds a time unit."""
    text = unicodedata.normalize("NFKC", str(name))
    found = name_words(text, numbers=True)
    brackets = _bracket_unit(text)
    a_time = any(w in LAYER_T_WORDS and w != "t" or w in TIME_UNIT_WORDS for w in found)
    if any(w in TEMPERATURE_WORDS for w in found):      # Temperature, Temperatur, Temp
        return not a_time
    if not a_time and not any(w in LAYER_T_WORDS or w in LAYER_W_WORDS for w in found) and (
            _DEGREE_UNIT.search(text)
            or any(len(b) == 1 and b[0] in TEMPERATURE_UNIT_WORDS for b in brackets)):
        return True                                      # Ofen (\u00b0C), Probe [K]: only a temperature unit
    if "t" in found and not any(w in LAYER_T_WORDS and w != "t" for w in found):
        if any(len(b) == 1 and b[0] in TEMPERATURE_UNIT_WORDS for b in brackets):
            return not any(len(b) == 1 and b[0] in TIME_UNIT_WORDS for b in brackets)
    if a_time:
        return False
    return any(w == "t" and any(u in TEMPERATURE_UNIT_WORDS and not found[j - 1][0].isdigit()
                                for j, u in enumerate(found) if j > i)
               for i, w in enumerate(found))


def column_unit(name, words, unit_words):
    """The unit that a column name carries ("Zeit_min" -> "min", "Dicke (um)" -> "um"), or
    None when it carries none or more than one. A known unit alone in brackets wins over loose
    words. The first word of `words` is left out, and so is a sample label (S1, D2, M1)."""
    inside = {unit_words[b[0]] for b in _bracket_unit(unicodedata.normalize("NFKC", str(name)))
              if len(b) == 1 and b[0] in unit_words}
    if len(inside) == 1:                         # a unit in brackets wins over loose words
        return inside.pop()
    found = name_words(name, labels=False)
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
        found.append(written[start])
    if not found or any(w in unit_words for w in spoken[start:]):
        return None
    return found[0]


_TRANSFORMED = ("^", "**", "\u00b2", "\u221a", "sqrt", "squared", "wurzel", "quadrat")


def is_transformed(name):
    """True for a name such as w^2, sqrt time, t^0.5: a column made for a parabolic plot,
    not the time or the width."""
    low = str(name).lower()
    return any(m in low for m in _TRANSFORMED)


_TEXT_ADVICE = ("the fit needs numbers only. Remove the row of units or other text and put the "
                "unit in the column name")


class TextCellError(TableError):
    """A column of measured values holds a cell that is no number."""


def _text_error(name, text, option=None):
    cell, line = text
    choose = f", or choose the column with {option} NAME" if option else ""
    return TextCellError(f"column {name!r} contains text ({cell!r} in line {line}); {_TEXT_ADVICE}{choose}")


def _unclear_error(table, j, other, option):
    """The TextCellError for a column j that is numeric but not plain, with another one behind it."""
    i, cell = next((i, cell) for i, cell in enumerate(table.columns[j]) if not table.plain_cell(cell))
    choose = f"Choose one with {option} NAME" if option else "Choose one by its name"
    return TextCellError(f"cannot tell whether column {table.names[j]!r} ({str(cell).strip()!r} in line "
                         f"{table.line(i)}) or column {table.names[other]!r} is meant. {choose}")


def _holds_numbers_and_text(table, j):
    """True when column j has a text cell and also a number, or a cell that starts with one
    ('900 C', '<0.2'): a column of measured values with a bad cell, not one of names."""
    return bool(table.state(j)[1]) and any(cell_kind(cell) not in (None, "missing")
                                           or re.match(r"\W*\d", str(cell)) for cell in table.columns[j])


_DATE = re.compile(r"(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{2,4})(?:[T ].*)?")


def _only_dates(table, j):
    """True when every cell of column j is a date (2024-01-05, 5.1.24, an XLSX date) or missing."""
    cells = [cell for cell in table.columns[j] if cell_kind(cell) != "missing"]
    return bool(cells) and all(isinstance(cell, datetime.date) or (
        isinstance(cell, str) and _DATE.fullmatch(cell.strip()) is not None) for cell in cells)


def lookup_column(table, name):
    """Index of the column that an option such as --t-col names. Spaces around the name are
    ignored. TableError when there is no such column, when the name is written twice in the
    header (the option cannot tell which one is meant) or when the column holds text."""
    name = name.strip()
    if name not in table.names:
        raise TableError(f"column {name!r} not found; columns: {table.names}")
    if table.raw.count(name) > 1:
        raise TableError(f"column {name!r} occurs {table.raw.count(name)} times in the header, so "
                         f"the option cannot tell which one is meant. Rename all but one")
    j = table.names.index(name)
    text = table.state(j)[1]
    if text:
        raise _text_error(name, text)
    return j


def pick_column(table, name=None, after=None, hint=None, skip=(), before_another=False, option=None):
    """Index of the column called `name`; else of the first column whose name contains `hint`
    (a numeric one; a column with text in it that fits the hint is a TableError); else of the
    first column with more than two numbers after column `after`, else before it.
    The first column counts. It is not passed over for a later one when it is unclear, the fit
    stops then: a column with numbers and text is a TextCellError, and so is a column that is
    numeric but not plain (Table.plain: a mark such as n.d., a decimal comma among decimal
    points) with a plain column behind it. With before_another (the first column of a pair, no
    `after`) one plain column behind it is the second of the pair, and only two are unclear.
    A column of dates is passed over: it is no measured column. So is one of names (S1, Lab A).
    The columns in `skip` do not count. `option` is the option that chooses the column, for the
    message. TableError when there is none."""
    if name:
        return lookup_column(table, name)
    columns = [j for j in range(len(table.names)) if j not in skip]

    def bad_cell(j):
        return _holds_numbers_and_text(table, j) and not _only_dates(table, j)

    if hint:
        hits = [j for j in columns if hint in str(table.names[j]).lower()]
        for j in hits:
            if table.numeric(j):
                return j
            if bad_cell(j):                           # the next hit is another quantity
                raise _text_error(table.names[j], table.state(j)[1], option)
        for j in hits:
            if table.state(j)[1]:
                raise _text_error(table.names[j], table.state(j)[1], option)
    start = after + 1 if after is not None else 0
    allowed = 1 if before_another and after is None else 0
    for part in ([j for j in columns if j >= start], [j for j in columns if j < start - 1]):
        for i, j in enumerate(part):
            if len(table.names) > 1 and bad_cell(j):
                raise _text_error(table.names[j], table.state(j)[1], option)
            if not table.numeric(j) or table.state(j)[0] <= 2:
                continue
            behind = [k for k in part[i + 1:] if table.plain(k) and table.state(k)[0] > 2]
            if not table.plain(j) and len(behind) > allowed:
                raise _unclear_error(table, j, behind[0], option)
            return j
    raise TableError(f"no numeric column found; columns: {table.names}")


def choose_layer_columns(table, t_name=None, w_name=None):
    """(time column, width column), as indices, of a layer table. A name given with --t-col or
    --w-col counts. Else the numeric column whose name has a time word (or a width word) as a
    whole word; a name with a power or a root in it (w^2, sqrt time) does not count and neither
    does a temperature (T_C). When that does not decide, a TableError names the columns found
    and the options."""
    names = table.names
    given = [lookup_column(table, n) if n else None for n in (t_name, w_name)]
    if given[0] is not None and given[0] == given[1]:
        raise TableError(f"--t-col and --w-col name the same column {t_name.strip()!r}")
    pool = [j for j in range(len(names)) if table.numeric(j) and j not in given]
    all_hits = {}
    for key, words in (("t", LAYER_T_WORDS), ("w", LAYER_W_WORDS)):
        all_hits[key] = [j for j in pool if has_word(names[j], words) and not is_temperature_name(names[j])]
    for one, other in (("t", "w"), ("w", "t")):         # 'layer time' is the time, not a second width
        if len(all_hits[other]) > 1 and len(all_hits[one]) == 1 and all_hits[one][0] in all_hits[other]:
            all_hits[other] = [j for j in all_hits[other] if j != all_hits[one][0]]

    def text_column(words):
        """The first column with text cells and one of the words in its name, or None."""
        return next((j for j, name in enumerate(names) if table.state(j)[1] and j not in given
                     and has_word(name, words) and not is_temperature_name(name)), None)

    def choose(j_given, key, words, label, option):
        if j_given is not None:
            return j_given
        hits = all_hits[key]
        plain = [j for j in hits if not is_transformed(names[j])]
        if len(plain) > 1:
            raise TableError(f"{label}: several columns fit ({', '.join(repr(names[j]) for j in plain)}); "
                             f"columns found: {names}. Choose one with {option} NAME")
        if not plain and hits:
            raise TableError(f"{label}: column {names[hits[0]]!r} has a power or a root in its name, "
                             f"not the measured value. Choose the columns with --t-col NAME --w-col NAME; "
                             f"columns found: {names}")
        if not plain:
            unusable = text_column(words)
            if unusable is not None and _holds_numbers_and_text(table, unusable):
                raise _text_error(names[unusable], table.state(unusable)[1], option)
        return plain[0] if plain else None

    t_col = choose(given[0], "t", LAYER_T_WORDS, "time column", "--t-col")
    w_col = choose(given[1], "w", LAYER_W_WORDS, "width column", "--w-col")
    if t_col is not None and t_col == w_col:
        raise TableError(f"column {names[t_col]!r} fits both time and width; columns found: {names}. "
                         f"Choose them with --t-col NAME --w-col NAME")
    # A column that a name or an option names is believed. The other one is guessed only as the
    # fits did before the names were read: the first column with a t in its name for the time,
    # the first number column after the time for the width. A temperature column does not count,
    # and a width alone does not tell which column is the time.
    temps = {j for j in range(len(names)) if is_temperature_name(names[j])}
    texts = {j for j in range(len(names)) if table.state(j)[1]}
    names_only = {j for j in texts if not _holds_numbers_and_text(table, j) or _only_dates(table, j)}
    what = "time"
    try:
        if t_col is None:
            t_col = pick_column(table, hint="t", skip=temps | names_only, option="--t-col",
                                before_another=w_col is None)
            if t_col == w_col:                # the width alone does not tell which one is the time
                raise TableError("no time")
            others = [j for j in range(len(names)) if j not in temps | texts | {t_col, w_col}
                      and table.numeric(j)]
            if w_col is not None and others and "t" in str(names[t_col]).lower():
                raise TableError("no time")   # a t in a name (batch, Start) does not make it the time
        what = "width"
        if w_col is None:
            w_col = pick_column(table, after=t_col, skip=temps | {t_col}, option="--w-col")
    except TextCellError:
        raise
    except TableError:
        unusable = text_column(LAYER_T_WORDS if what == "time" else LAYER_W_WORDS)
        if unusable is not None:
            raise _text_error(names[unusable], table.state(unusable)[1]) from None
        if what == "time" and w_col is None:
            what = "time or width"
        raise TableError(
            f"cannot tell which column is the {what}; columns found: {names}. Choose them "
            f"with --t-col NAME --w-col NAME (names that count as time: {', '.join(LAYER_T_WORDS)}; "
            f"as width: {', '.join(LAYER_W_WORDS)})") from None
    for j in (t_col, w_col):
        if is_transformed(names[j]) and j not in given:
            raise TableError(f"column {names[j]!r} has a power or a root in its name, not the "
                             f"measured value. Choose the columns with --t-col NAME --w-col NAME; "
                             f"columns found: {names}")
    return t_col, w_col


def is_x_name(name):
    """True for the names x, x_um, x [mm], x in um: the letter x with nothing but a length
    unit next to it."""
    found = name_words(name)
    return "x" in found and all(w == "x" or w == "in" or w in LENGTH_UNIT_WORDS for w in found)


def choose_x_column(table, name=None):
    """Index of the position column of a profile: the one given, else the numeric column whose
    name has a position word as a whole word or is x (alone or with a length unit), else the one
    whose name contains "pos" (xpos, Messposition; not composition), else None (the caller takes
    the first numeric column). Several fitting names: TableError with the option --x-col."""
    names = table.names
    if name:
        return lookup_column(table, name)
    numeric = [j for j in range(len(names)) if table.numeric(j)]
    for hits in ([j for j in numeric if has_word(names[j], PROFILE_X_WORDS) or is_x_name(names[j])],
                 [j for j in numeric if "pos" in str(names[j]).lower()
                  and "compos" not in str(names[j]).lower()]):
        if len(hits) > 1:
            raise TableError(f"position column: several columns fit "
                             f"({', '.join(repr(names[j]) for j in hits)}); columns found: {names}. "
                             f"Choose one with --x-col NAME")
        if hits:
            return hits[0]
    for j, label in enumerate(names):                # a position column with text in it, not a
        text = table.state(j)[1]                     # column of names (Ort: Lab A) next to the data
        if (text and (has_word(label, PROFILE_X_WORDS) or is_x_name(label))
                and (len(numeric) < 2 or _holds_numbers_and_text(table, j))):
            raise _text_error(label, text, "--x-col")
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


Plan = collections.namedtuple("Plan", "names index decimal units")


def plan_fit(method, table, params):
    """Which columns a fit of `method` takes from the Table, and what it needs to read them.
    One function for the check before the run (main.py, CSV) and for the worker (CSV and XLSX).
    params holds the options (x_col, c_col, t_col, w_col, T_col, D_col, unit_t, unit_w, as
    given or None). Returns a Plan: the two column names, their indices, the decimal sign of
    their numbers and, for a layer fit, the units ((unit, source) of time and width). Raises
    TableError for a table that cannot be read without guessing."""
    units = None
    if method in ("erf", "matano"):
        a = choose_x_column(table, params.get("x_col"))
        if a is None:
            a = pick_column(table, before_another=not params.get("c_col"), option="--x-col")
        b = pick_column(table, params.get("c_col"), after=a, option="--c-col")
    elif method == "layer":
        a, b = choose_layer_columns(table, params.get("t_col"), params.get("w_col"))
        units = layer_units(params, table.names[a], table.names[b])
    else:
        a = pick_column(table, params.get("T_col"), hint="t", option="--T-col",
                        before_another=not params.get("D_col"))
        b = pick_column(table, params.get("D_col"), after=a, option="--D-col")
    if a == b:
        options = {"erf": ("x_col", "c_col"), "matano": ("x_col", "c_col"), "layer": ("t_col", "w_col"),
                   "arrhenius": ("T_col", "D_col")}[method]
        flag = lambda key: "--" + key.replace("_", "-")                       # noqa: E731
        given = [k for k in options if params.get(k)]
        if len(given) == 1:                      # the option names one column; the other is missing
            missing = options[1 - options.index(given[0])]
            raise TableError(f"{table.source}: {flag(given[0])} names {table.names[a]!r}, and the other "
                             f"column cannot be told from the table. Give it with {flag(missing)} NAME. "
                             f"Columns found: {table.names}")
        raise TableError(f"{table.source}: only one column fits, {table.names[a]!r}; the fit needs "
                         f"two. Columns found: {table.names}")
    try:
        decimal = check_number_cells([(f"column '{table.names[j]}'", table.columns[j]) for j in (a, b)],
                                     one_group=table.sep != ",", sep=table.sep)
        if method == "layer":                      # the rows that the fit uses: both cells numbers
            pairs = [(read_number(t), read_number(w)) for t, w in zip(table.columns[a], table.columns[b])]
            check_layer_times([t for t, w in pairs if math.isfinite(t) and math.isfinite(w)],
                              table.names[a])
    except TableError as exc:
        raise TableError(f"{table.source}: {exc}") from None
    return Plan((table.names[a], table.names[b]), (a, b), decimal, units)


def check_layer_table(text, sep, params):
    """The check of plan_fit for a layer table given as CSV text with the separator `sep`."""
    plan_fit("layer", _parse_table(text, sep, "table"), params)
