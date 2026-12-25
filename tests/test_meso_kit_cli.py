"""meso-kit: command line, run folders, result.json checks and the film/ contract of common.md."""
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"


def _main():
    name = "meso_kit_test_cli_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MAIN)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def env(tmp_path, monkeypatch):
    e = dict(os.environ)
    e.update({"MESO_KIT_RUNS": str(tmp_path / "runs"), "MESO_KIT_MIN_FREE_GB": "0",
              "MESO_KIT_PYTHON": sys.executable, "OMP_NUM_THREADS": "1"})
    monkeypatch.setenv("MESO_KIT_RUNS", e["MESO_KIT_RUNS"])
    monkeypatch.setenv("MESO_KIT_MIN_FREE_GB", "0")
    return e


def cli(env, *args, check=None):
    proc = subprocess.run([sys.executable, str(MAIN), *args], env=env, capture_output=True,
                          text=True, timeout=120)
    if check is not None:
        assert proc.returncode == check, proc.stdout + proc.stderr
    return proc


def run_json(env, *args, code=0):
    proc = cli(env, *args, "--json", check=code)
    return json.loads(proc.stdout[proc.stdout.index("{"):])


# ── no engine needed ────────────────────────────────────────────────────────

def test_advertise_is_fast_and_complete():
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(MAIN), "--advertise"], capture_output=True,
                          text=True, timeout=10)
    assert time.time() - t0 < 5
    (entry,) = json.loads(proc.stdout)
    assert entry["name"] == entry["alias"] == entry["skill_name"] == "meso-kit"
    assert entry["capability"] == "simulation" and entry["tags"] == ["CLI"]
    assert entry["skill_status"] in ("absent", "current", "stale")


def test_print_skill_shows_the_alias_and_installs_nothing(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path))
    proc = subprocess.run([sys.executable, str(MAIN), "--print-skill"], capture_output=True,
                          text=True, timeout=30, env=env)
    assert proc.returncode == 0
    text = proc.stdout
    assert text.startswith("---\nname: meso-kit\n")
    assert "meso-kit setup-venv" in text
    assert "/home/" not in text and str(MAIN) not in text and "bin/python" not in text
    assert "Diffusionsprofil auswerten" in text            # German triggers
    assert not (tmp_path / ".claude").exists()


@pytest.mark.parametrize("command, part", [
    ("diffusion", "Euler"), ("diffusion-fit", "Boltzmann-Matano"), ("phasefield", "phase field"),
    ("ising", "Metropolis"), ("kmc", "residence-time")])
def test_help_names_the_topic(command, part):
    proc = subprocess.run([sys.executable, str(MAIN), *command.split(), "--help"],
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0
    assert part in proc.stdout


def test_diffusion_fit_alias_parses():
    main = _main()
    args = main.build_parser().parse_args(["diffusion-fit", "x.csv", "--method", "erf"])
    assert args.method == "erf"


@pytest.mark.parametrize("args, message", [
    (["diffusion", "--D", "expr:__import__('os')"], "only the functions"),
    (["diffusion", "--dt", "1", "--r", "0.4"], "not both"),
    (["diffusion", "--D", "expr:9**9**9"], "exponent"),
    (["diffusion", "--D", "-1"], "finite and positive"),
    (["diffusion", "--D", "expr:log(c)"], "finite and positive"),
    (["diffusion", "--time", "1e400"], "time"),
    (["diffusion", "--dt", "1e-30", "--nx", "11"], "time steps"),
    (["diffusion", "--frames", "0"], "--frames"),
    (["diffusion", "--init", "MISSING_EMPTY_CSV"], "no rows of numbers"),
    (["phasefield", "--frames", "0"], "--frames"),
    (["phasefield", "--steps", "-5"], "--steps"),
    (["phasefield", "--model", "ac", "--n", "4096", "--replicas", "1"], "GB"),
    (["ising", "--L", "15"], "even"),
    (["ising", "--therm", "-10"], "--therm"),
    (["ising", "--frames", "0"], "--frames"),
    (["ising", "--T", "2.0", "--film-T", "9"], "not one of the --T"),
    (["ising", "--L", "100000", "--sweeps", "40"], "GB"),
    (["ising", "--sweeps", "100000000000"], "GB"),
    (["kmc", "--frames", "0"], "--frames"),
    (["kmc", "--T", "0"], "positive"),
    (["kmc", "--Eb", "1000", "--T", "1"], "Gamma"),
    (["kmc", "--rate", "0"], "--rate"),
    (["kmc", "--rate", "-5"], "--rate"),
    (["accept", "potts"], "unknown case"),
])
def test_usage_errors(env, args, message, tmp_path, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("x,c\n")
    args = [str(empty) if a == "MISSING_EMPTY_CSV" else a for a in args]
    # in-process for speed: the checks run in main.py before any run folder or worker
    code = _main().main(args)
    out = capsys.readouterr()
    assert code != 0
    assert message in out.out + out.err
    assert not (Path(env["MESO_KIT_RUNS"])).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


# ── engine runs (small) ─────────────────────────────────────────────────────

def film_contract(folder: Path):
    """Check a film/ folder against common.md and return (meta, frame rows)."""
    np = pytest.importorskip("numpy")
    meta = json.loads((folder / "meta.json").read_text())
    for key in ("version", "kit", "run", "title", "kind", "unit_t", "sync_default", "columns",
                "field_label", "cmap", "vmin", "vmax", "extent", "unit_xy", "x_label", "y_label"):
        assert key in meta, key
    assert meta["version"] == 1 and meta["kit"] == "meso-kit"
    assert meta["run"] == folder.parent.name
    with open(folder / "frames.csv", newline="") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    assert header[:2] == ["frame", "t"]
    assert [int(r[0]) for r in body] == list(range(len(body)))
    times = [float(r[1]) for r in body]
    assert times == sorted(times)
    assert meta["sync_default"] in ["t"] + header[2:]
    curve_header = []
    if (folder / "curves.csv").exists():
        with open(folder / "curves.csv", newline="") as handle:
            curve_header = next(csv.reader(handle))
    for col in meta["columns"]:
        assert col in header or col in curve_header or col == "msd", col
    k = len(body)
    if meta["kind"] == "field":
        field = np.load(folder / "field.npy")
        assert field.dtype == np.float32 and field.ndim == 3 and field.shape[0] == k
    elif meta["kind"] == "profile":
        prof = np.load(folder / "profile.npy")
        x = np.load(folder / "x.npy")
        assert prof.dtype == np.float32 and prof.shape == (k, len(x))
        if (folder / "reference.npy").exists():
            assert np.load(folder / "reference.npy").shape == prof.shape
    else:
        pytest.fail(f"unexpected kind {meta['kind']}")
    if (folder / "curves.csv").exists():
        with open(folder / "curves.csv", newline="") as handle:
            header = next(csv.reader(handle))
        assert header[0] == "t"                                   # common.md, every kind
        assert meta["sync_default"] in header                   
        assert meta.get("curve_default") in header[1:]
    return meta, body


def checks_by_name(result):
    return {c["name"]: c for c in result["checks"]}


def test_diffusion_run_and_film(env):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    res = run_json(env, "diffusion", "--nx", "201", "--time", "1200", "--frames", "15",
                   "--name", "dcn")
    run = Path(res["run_dir"])
    assert res["outputs"]["film_dir"] == "film"
    meta, rows = film_contract(run / "film")
    assert meta["kind"] == "profile" and len(rows) == 15
    chk = checks_by_name(res)
    assert chk["erf_max_error"]["status"] == "pass" and chk["erf_max_error"]["value"] < 1e-3
    assert res["checks_summary"] == "pass"


def test_explicit_unstable_runs_and_reports_the_step(env):
    pytest.importorskip("scipy")
    res = run_json(env, "diffusion", "--scheme", "explicit", "--r", "0.6", "--nx", "101",
                   "--time", "36000", "--frames", "10")
    assert (Path(res["run_dir"]) / "STATUS").read_text().strip() == "done"
    stable = checks_by_name(res)["stable"]
    assert stable["status"] == "warn" and stable["value"] == pytest.approx(0.6)
    step = res["values"]["blow_up_step"]
    assert 1 <= step <= 200 and f"step {step}" in stable["note"]
    over = res["values"]["first_overshoot_step"]
    assert 1 <= over < step and f"step {over}" in stable["note"]
    film_contract(Path(res["run_dir"]) / "film")


def test_explicit_unstable_film_covers_the_blow_up(env):
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    res = run_json(env, "diffusion", "--scheme", "explicit", "--r", "0.6", "--nx", "101",
                   "--time", "36000", "--frames", "200")
    v = res["values"]
    step = v["blow_up_step"]
    assert v["film_end_step"] == min(v["Nt"] - 1, 2 * step) < v["Nt"] - 1
    folder = Path(res["run_dir"]) / "film"
    with open(folder / "frames.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert int(rows[-1]["step"]) == v["film_end_step"]
    peak = np.abs(np.load(folder / "profile.npy")).max(axis=1)
    # the growth shows: frames before the blow-up are bounded, the last ones exceed 2
    assert (peak <= 2).sum() >= len(peak) // 3 and peak[-1] > 2


def test_long_noflux_run_passes_against_the_finite_bar(env):
    """Diffusion length 2 sqrt(D t) = 0.63 mm on a 1 mm bar: the free erf solution is off by
    0.1, the mirror-image reference must still hold to 1e-3."""
    pytest.importorskip("scipy")
    res = run_json(env, "diffusion", "--init", "slab", "--bc", "noflux", "--time", "1e5",
                   "--nx", "101", "--r", "2", "--frames", "4")
    chk = checks_by_name(res)["erf_max_error"]
    assert chk["status"] == "pass" and chk["value"] < 1e-3
    assert "mirror images" in chk["note"]


def test_input_file_with_space_and_umlaut_is_staged(env, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from math import erfc, sqrt
    folder = tmp_path / "in dir"
    folder.mkdir()
    data = folder / "Profil Glühung 1.CSV"
    x = np.linspace(0, 1000, 101)
    data.write_text("position_um,c\n" + "".join(
        f"{a},{0.5 * erfc((a - 500) * 1e-6 / (2 * sqrt(1e-12 * 7200)))}\n" for a in x),
        encoding="utf-8")
    res = run_json(env, "diffusion", "fit", str(data), "--method", "erf", "--unit-x", "um",
                   "--time", "2h")
    run = Path(res["run_dir"])
    assert (run / "inputs" / "data.csv").is_file()
    job = json.loads((run / "job.json").read_text())
    assert job["params"]["source_path"] == str(data.resolve())
    assert res["values"]["D_m2_s"] == pytest.approx(1e-12, rel=1e-3)


@pytest.mark.parametrize("header,rows", [
    ("z_um,x_Al,c_Ni", lambda x, c: f"{x},{c},{1 - c}"),
    ("z_um,x_Al", lambda x, c: f"{x},{c}"),
    ("distance_um,x_Al", lambda x, c: f"{x},{c}"),
    ("depth_um,x_Al,x_Ni", lambda x, c: f"{x},{c},{1 - c}"),
    ("c_Al,xpos", lambda x, c: f"{c},{x}"),
])
def test_erf_fit_does_not_take_a_mole_fraction_x_Al_for_the_position(env, tmp_path, header, rows):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from math import erfc, sqrt
    x = np.linspace(0, 20, 201)                       # um
    c = [0.5 * erfc((xi - 10) * 1e-6 / (2 * sqrt(1e-14 * 3600))) for xi in x]
    data = tmp_path / "profile.csv"
    data.write_text(header + "\n" + "".join(rows(a, b) + "\n" for a, b in zip(x, c)))
    res = run_json(env, "diffusion", "fit", str(data), "--method", "erf", "--unit-x", "um",
                   "--time", "1h")
    assert res["values"]["D_m2_s"] == pytest.approx(1e-14, rel=1e-3)
    assert res["values"]["x_col"] == header.split(",")[-1 if header.endswith("xpos") else 0]
    text = cli(env, "diffusion", "fit", str(data), "--method", "erf", "--unit-x", "um",
               "--time", "1h", check=0).stdout
    assert f"position = '{res['values']['x_col']}' in um, concentration = '{res['values']['c_col']}'" in text


@pytest.mark.parametrize("body, where", [('x,c\n0,1\n"0,5","0,5"\n1,0\n', "q.csv: line 3"),
                                         ("x;c\n0;1\n1'200;0,5\n1300;0,2\n", "q.csv: column 1: '1'200'")])
def test_init_file_with_a_line_that_is_not_numbers_is_refused_with_exit_2(env, tmp_path, body, where):
    q = tmp_path / "q.csv"
    q.write_text(body, encoding="utf-8")
    proc = cli(env, "diffusion", "--init", str(q), "--nx", "41", "--length", "1", "--time", "1",
               "--D", "1e-3", "--frames", "3", check=2)
    assert where in proc.stderr and Path(env["MESO_KIT_RUNS"]).name not in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_text_cell_among_decimal_comma_numbers_is_named_and_stops_with_exit_2(env, tmp_path):
    data = tmp_path / "lt.csv"
    data.write_text("Position [um];c\n0;1,0\n10;<0,2\n20;0,5\n30;0,1\n", encoding="utf-8")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "erf", "--time", "1h", "--unit-x", "um",
               check=2)
    assert "column 'c' contains text ('<0,2' in line 3)" in proc.stderr
    assert "decimal sign point" not in proc.stderr and "Traceback" not in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_bad_column_gives_one_error_line(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "p.csv"
    data.write_text("position_um,c\n0,1\n1,0.5\n2,0\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "erf", "--time", "2h",
               "--x-col", "nope")
    assert proc.returncode == 2
    out = proc.stdout + proc.stderr
    assert "column 'nope' not found" in out and "Traceback" not in out
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_collect_summary_missing_or_damaged(tmp_path):
    main = _main()
    with pytest.raises(main.simrun.SimrunError, match="missing"):
        main.collect_summary(tmp_path, {})
    (tmp_path / "summary.json").write_text("{not json")
    with pytest.raises(main.simrun.SimrunError, match="cannot be read"):
        main.collect_summary(tmp_path, {})


def test_failing_check_exits_3(env):
    """Crank-Nicolson on 21 points (dx = 50 um against 2 sqrt(D t) = 120 um) misses the
    exact solution by 4.7e-3, above the 1e-3 limit."""
    pytest.importorskip("scipy")
    res = run_json(env, "diffusion", "--nx", "21", "--time", "3600", "--frames", "4", code=3)
    assert checks_by_name(res)["erf_max_error"]["status"] == "fail"


def test_diffusion_dc_noflux_from_file(env, tmp_path):
    pytest.importorskip("scipy")
    profile = tmp_path / "init.csv"
    profile.write_text("x,c\n0,1\n0.0005,1\n0.00050001,0\n0.001,0\n")
    res = run_json(env, "diffusion", "--init", str(profile), "--D", "expr:1e-13*exp(3*c)",
                   "--bc", "noflux", "--nx", "101", "--time", "1800", "--frames", "5")
    assert checks_by_name(res)["mass_conservation"]["status"] == "pass"
    assert any(i["role"] == "init_profile" for i in res["provenance"]["inputs"])


def test_german_csv_fit_and_init_match_the_point_files(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    example = KIT_DIR / "examples" / "profile_de.csv"
    point = tmp_path / "point.csv"
    point.write_text(example.read_text(encoding="utf-8-sig").replace(",", ".").replace(";", ",")
                     .replace("\r\n", "\n"), encoding="utf-8")
    args = ("diffusion", "fit", "--method", "erf", "--time", "1h", "--unit-x", "um")
    proc = cli(env, *args[:2], str(example), *args[2:], "--json", check=0)
    german = json.loads(proc.stdout[proc.stdout.index("{"):])
    plain = run_json(env, *args[:2], str(point), *args[2:])
    assert german["values"] == plain["values"]
    assert "profile_de.csv: separator semicolon, decimal sign comma" in proc.stderr
    init = tmp_path / "init_de.csv"
    init.write_text("x;c\r\n0;1\r\n0,0005;1\r\n0,00050001;0\r\n0,001;0\r\n", encoding="utf-8")
    init_point = tmp_path / "init.csv"
    init_point.write_text("x,c\n0,1\n0.0005,1\n0.00050001,0\n0.001,0\n")
    common = ("diffusion", "--bc", "noflux", "--nx", "51", "--time", "600", "--frames", "3")
    a = run_json(env, *common, "--init", str(init))
    b = run_json(env, *common, "--init", str(init_point))
    assert a["values"] == b["values"]


@pytest.mark.parametrize("text", [
    "x,c\n1,5,2,5\n", "x;c\n1,5;2.5\n", "x;c\n1.234,5;2\n", 'x,c\n"1,5","2,5"\n',
    "x;c\n800;1\n900;2\n1.000;3\n1.100;4\n"])
def test_unreadable_fit_table_exits_2(env, tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    proc = cli(env, "diffusion", "fit", str(path), "--method", "erf", "--time", "1h", check=2)
    assert "error" in proc.stderr.lower() and "Traceback" not in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_phasefield_run_and_film(env):
    pytest.importorskip("scipy")
    res = run_json(env, "phasefield", "--model", "ch", "--n", "32", "--steps", "100",
                   "--frames", "8")
    meta, rows = film_contract(Path(res["run_dir"]) / "film")
    assert meta["kind"] == "field"
    chk = checks_by_name(res)
    assert chk["mass_conservation"]["status"] == "pass"
    assert chk["energy_never_increases"]["status"] == "pass"
    assert chk["growth_exponent"]["status"] == "skip"           # run too short for the fit


def test_ising_run_two_film_temperatures(env):
    pytest.importorskip("scipy")
    res = run_json(env, "ising", "--L", "8", "--T", "2.0", "2.6", "--sweeps", "200",
                   "--therm", "40", "--frames", "10", "--film-T", "2.0", "2.6")
    run = Path(res["run_dir"])
    assert res["outputs"]["film_dir"] == "film"
    assert res["outputs"]["film_dir_T2.60"] == "film_T2.60"
    for folder in ("film", "film_T2.60"):
        meta, rows = film_contract(run / folder)
        assert meta["kind"] == "field" and meta["vmin"] == -1
    assert (run / "observables.csv").is_file()


def test_kmc_run_and_film(env):
    pytest.importorskip("numpy")
    res = run_json(env, "kmc", "--walkers", "400", "--jumps", "30", "--rate", "4",
                   "--frames", "6")
    meta, rows = film_contract(Path(res["run_dir"]) / "film")
    assert meta["kind"] == "field" and len(rows) == 6
    assert res["values"]["D_theory_A2_s"] == pytest.approx(1.0)


def test_fit_erf_from_csv(env, tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    from math import erfc, sqrt
    x = np.linspace(0, 1000, 201)                     # um
    c = [0.5 * erfc((xi - 500) * 1e-6 / (2 * sqrt(1e-12 * 7200))) for xi in x]
    data = tmp_path / "profile.csv"
    data.write_text("position_um,c\n" + "".join(f"{a},{b}\n" for a, b in zip(x, c)))
    res = run_json(env, "diffusion", "fit", str(data), "--method", "erf", "--unit-x", "um",
                   "--time", "2h")
    assert res["values"]["D_m2_s"] == pytest.approx(1e-12, rel=1e-3)
    assert (Path(res["run_dir"]) / "fit.png").is_file()


# ── diffusion fit --method layer (synthetic tables) ─────────────────────────

LAYER_TABLE = "thickness_um,time_min\n8.7,2\n13.0,5\n21.2,12\n32.2,30\n50.7,70\n"      # synthetic: 6 sqrt(t) um with scatter; width first


def test_layer_fit_prints_columns_units_errors_and_exponent(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "layer.csv"
    data.write_text(LAYER_TABLE)
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--unit-t", "min",
               "--dx-cu", "0.3", "--json", check=0)
    res = json.loads(proc.stdout[proc.stdout.index("{"):])
    v = res["values"]
    assert (v["t_col"], v["w_col"], v["unit_t"], v["unit_w"]) == ("time_min", "thickness_um", "min", "um")
    assert v["k_se_m2_s"] > 0 and v["D_se_m2_s"] == pytest.approx(v["k_se_m2_s"] / 7.2)
    assert v["exponent_se"] > 0 and v["exponent_ci95"][0] < v["exponent"] < v["exponent_ci95"][1]
    assert checks_by_name(res)["exponent"]["status"] == "pass"
    text = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--unit-t", "min",
               "--dx-cu", "0.3", check=0).stdout
    assert "columns: time = 'time_min' in min (--unit-t), width = 'thickness_um' in um (default)" in text
    assert " +- " in text and "exponent n of w ~ t^n" in text and "95 % interval" in text


def test_layer_fit_warns_when_half_is_outside_the_interval(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "layer.csv"                                  # w = 10 t^0.8 + small scatter
    data.write_text("time,width\n" + "".join(f"{t},{10 * t ** 0.8 * f}\n" for t, f in
                                             zip([1, 4, 16, 64, 256], [1.01, 0.99, 1.0, 1.01, 0.99])))
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--json", check=0)
    res = json.loads(proc.stdout[proc.stdout.index("{"):])
    assert checks_by_name(res)["exponent"]["status"] == "warn"
    assert "does not grow with the square root of time" in res["values"]["exponent_warning"]
    assert "warning: 0.5 is outside the 95 % interval" in cli(
        env, "diffusion", "fit", str(data), "--method", "layer", check=0).stdout


def test_layer_fit_with_the_same_width_at_every_time_writes_no_nan(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "layer.csv"
    data.write_text("time,width\n4,2\n9,2\n16,2\n25,2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--json", check=0)

    def no_constant(name):
        raise AssertionError(f"{name} in the JSON output")

    res = json.loads(proc.stdout[proc.stdout.index("{"):], parse_constant=no_constant)
    run_dir = Path(res["run_dir"])
    json.loads((run_dir / "result.json").read_text(), parse_constant=no_constant)
    assert checks_by_name(res)["exponent"]["status"] == "warn"
    text = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=0).stdout
    assert "nan" not in text.lower()


def test_layer_fit_refuses_negative_times_and_a_table_without_a_time_above_zero(env, tmp_path):
    pytest.importorskip("pandas")
    for body, message in [("time,width\n-4,21\n9,29\n16,41\n25,49\n", "negative time (-4)"),
                          ("time,width\n0,0\n0,0\n0,0\n", "no time above 0")]:
        data = tmp_path / "layer.csv"
        data.write_text(body)
        proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
        assert message in proc.stdout + proc.stderr
        assert "Traceback" not in proc.stdout + proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_layer_fit_says_how_many_rows_the_exponent_leaves_out(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "layer.csv"
    data.write_text("time,width\n0,5\n4,21\n9,29\n16,41\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=0)
    assert "(log-log fit, 3 points)" in proc.stdout
    assert "1 row(s) with time 0 or width 0 are left out of the exponent" in proc.stdout


def test_layer_fit_with_two_times_gives_no_exponent(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "layer.csv"
    data.write_text("time,width\n60,10\n60,11\n120,15\n120,14\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=0)
    assert "exponent: no exponent can be given: fewer than three different times" in proc.stdout
    assert "R2 = " in proc.stdout


def test_layer_fit_unit_in_the_column_name_contradicting_the_default_stops(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("Zeit_min,Dicke (um)\n2,8.7\n5,13.0\n12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    assert "is in min, but --unit-t is s (the default)" in proc.stdout + proc.stderr
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--unit-t", "min", check=0)
    assert "'Zeit_min' in min (--unit-t)" in ok.stdout


@pytest.mark.parametrize("header, unit, extra", [
    ("time,thickness_cm", "cm", []), ("time,width_pm", "pm", []), ("time (ms),thickness_um", "ms", []),
    ("t [weeks],thickness_um", "weeks", ["--unit-t", "h"]),
    ("time,thickness_cm", "cm", ["--unit-w", "mm"]),
    ("time,thickness [in]", "in", [])])
def test_layer_fit_unit_the_kit_does_not_know_stops_before_a_run(env, tmp_path, header, unit, extra):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text(f"{header}\n2,8.7\n5,13.0\n12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", *extra, check=2)
    out = proc.stderr
    name = next(c for c in header.split(",") if unit in c)
    assert f"column '{name}' has the unit '{unit}'" in out and "Convert the column" in out
    assert "Traceback" not in out
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


@pytest.mark.parametrize("extra, message", [
    (["--t-col", " "], "--t-col is empty"), (["--w-col", ""], "--w-col is empty"),
    (["--unit-w", "cm"], "length units: "), (["--smooth", "2"], "--smooth is a fraction")])
def test_layer_fit_wrong_option_is_named_before_the_table_is_read(env, tmp_path, extra, message):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("time,thickness_um\n2,8.7\n5,13.0\n12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", *extra, check=1)
    assert message in proc.stderr and "separator" not in proc.stderr and "Traceback" not in proc.stderr


def test_layer_fit_temperature_column_with_a_longer_name_is_not_the_time(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("T_anneal (\u00b0C),hours,width_um\n600,2,8.7\n600,5,13.0\n600,12,21.2\n",
                    encoding="utf-8")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    assert "cannot tell which column is the time" in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())
    data.write_text("T_anneal_C,t,width_um\n600,2,8.7\n600,5,13.0\n600,12,21.2\n")
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=0)
    assert "time = 't'" in ok.stdout


@pytest.mark.parametrize("header, option", [("time,width,width", "--w-col"),
                                            ("time,time,width", "--t-col")])
def test_layer_fit_option_naming_a_header_name_that_occurs_twice_stops(env, tmp_path, header, option):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text(f"{header}\n2,8.7,1\n5,13.0,1\n12,21.2,1\n")
    name = header.split(",")[1 if option == "--w-col" else 0]
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", option, name, check=2)
    assert f"column '{name}' occurs 2 times in the header" in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


@pytest.mark.parametrize("cell", [" NULL", " n.d.", " "])
def test_layer_fit_option_naming_a_column_with_a_missing_mark_and_a_space_fits(env, tmp_path, cell):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text(f"time,width\n2,8.7\n3,{cell}\n5,13.0\n12,21.2\n")
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--t-col", "time",
             "--w-col", "width", check=0)
    assert "width = 'width'" in ok.stdout


def test_layer_fit_does_not_take_a_temperature_column_as_the_time(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("T_C,hours,thickness_um\n600,2,8.7\n600,5,13.0\n600,12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    assert "--t-col" in proc.stdout + proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--t-col", "hours",
             "--unit-t", "h", check=0)
    assert "time = 'hours'" in ok.stdout


@pytest.mark.parametrize("option", ["--t-col", "--w-col"])
def test_layer_fit_option_naming_a_text_column_stops_before_a_run(env, tmp_path, option):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("time,width,note\n2,8.7,ok\n5,13.0,fine\n12,21.2,ok\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", option, "note", check=2)
    out = proc.stdout + proc.stderr
    assert "column 'note' contains text ('ok' in line 2)" in out and "Traceback" not in out
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_layer_fit_header_with_spaces_and_options_with_or_without_them(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("time, width\n2,8.7\n5,13.0\n12,21.2\n")
    for t_name, w_name in (("time", "width"), ("time", " width")):
        ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--t-col", t_name,
                 "--w-col", w_name, check=0)
        assert "time = 'time'" in ok.stdout and "width = 'width'" in ok.stdout


def test_profile_fit_header_with_spaces_and_options_with_or_without_them(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    data = tmp_path / "profile.csv"
    from math import erfc, sqrt
    rows = "".join(f"{x},{0.5 * erfc(x * 1e-6 / (2 * sqrt(1e-14 * 3600)))}\n" for x in range(0, 40, 2))
    data.write_text("pos, conc\n" + rows)
    for c_name in ("conc", " conc"):
        ok = cli(env, "diffusion", "fit", str(data), "--method", "erf", "--unit-x", "um", "--time", "1h",
                 "--x-col", "pos ", "--c-col", c_name, check=0)
        assert "position = 'pos'" in ok.stdout and "concentration = 'conc'" in ok.stdout


def test_layer_fit_two_header_names_equal_after_stripping_stop_with_exit_2(env, tmp_path):
    data = tmp_path / "layer.csv"
    data.write_text("time, time,width\n2,2,8.7\n5,5,13.0\n12,12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    assert "have the same name" in proc.stderr and "Traceback" not in proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


@pytest.mark.parametrize("sep", [";", ","])
def test_fit_header_and_rows_ending_in_empty_cells_are_fitted(env, tmp_path, sep):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from math import erfc, sqrt
    tail = sep * 2
    rows = "".join(f"{x}{sep}{0.5 * erfc(x * 1e-6 / (2 * sqrt(1e-14 * 3600)))}{tail}\n"
                   for x in range(0, 40, 2))
    profile = tmp_path / "profile.csv"
    profile.write_text(f"x{sep}c{tail}\n" + rows)
    ok = cli(env, "diffusion", "fit", str(profile), "--method", "erf", "--unit-x", "um",
             "--time", "1h", check=0)
    assert "have the same name" not in ok.stderr
    layer = tmp_path / "layer.csv"
    layer.write_text(f"time{sep}width{tail}\n2{sep}8.7{tail}\n5{sep}13.0{tail}\n12{sep}21.2{tail}\n")
    ok = cli(env, "diffusion", "fit", str(layer), "--method", "layer", check=0)
    assert "time = 'time'" in ok.stdout


@pytest.mark.parametrize("extra", ["note,note", "err,err"])
def test_layer_fit_columns_with_the_same_name_that_the_fit_does_not_use_still_fit(env, tmp_path, extra):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text(f"time,width,{extra}\n2,8.7,1,2\n5,13.0,1,2\n12,21.2,1,2\n")
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=0)
    assert "time = 'time'" in ok.stdout


def test_layer_fit_option_naming_a_column_with_a_missing_mark_still_fits(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("time,width\n2,8.7\n3,NULL\n5,13.0\n12,21.2\n20,inf\n")
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--t-col", "time",
             "--w-col", "width", check=0)
    assert "width = 'width'" in ok.stdout


@pytest.mark.parametrize("body, line", [
    ("sep=;\ntime;width\nmin;um\n2;8.7\n5;13.0\n12;21.2\n", 3),
    ("time;width\n\n2;8,7\n\nmin;9,0\n5;13,0\n12;21,2\n", 5),
    ("sep=;\r\ntime;width\r\n\r\n2;8,7\r\nmin;9,0\r\n5;13,0\r\n12;21,2\r\n", 5),
])
def test_layer_fit_names_the_line_of_the_file_for_a_text_cell(env, tmp_path, body, line):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_bytes(body.encode())
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    assert f"'min' in line {line})" in proc.stderr


def test_format_layer_prints_a_diffusivity_of_zero():
    text = _main().format_layer({"k_m2_s": 0.0, "r2": 1.0, "D_m2_s": 0.0, "exponent": None})
    assert "D = 0 m2/s" in text
    assert "D = " not in _main().format_layer({"k_m2_s": 1e-15, "r2": 1.0, "exponent": None})


def test_layer_fit_unclear_columns_stop_with_the_options(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("x,thickness\n2,8.7\n5,13.0\n12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    out = proc.stdout + proc.stderr
    assert "columns found: ['x', 'thickness']" in out and "--t-col NAME --w-col NAME" in out
    ok = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--t-col", "x", "--w-col",
             "thickness", check=0)
    assert "time = 'x'" in ok.stdout


def test_layer_fit_does_not_take_columns_made_for_a_parabolic_plot(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("t^0.5,w^2\n1.4,76\n2.2,169\n3.5,449\n5.5,1037\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    out = proc.stdout + proc.stderr
    assert "has a power or a root in its name" in out and "--t-col NAME --w-col NAME" in out


def test_layer_fit_names_the_text_in_a_row_of_units(env, tmp_path):
    pytest.importorskip("pandas")
    data = tmp_path / "layer.csv"
    data.write_text("time,width\nmin,um\n2,8.7\n5,13.0\n12,21.2\n")
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", check=2)
    out = proc.stdout + proc.stderr
    assert "column 'time' contains text ('min' in line 2)" in out and "remove the row of units".lower() in out.lower()


@pytest.mark.parametrize("value", ["20", "0", "-0.1", "1.5", "nan"])
def test_dx_cu_outside_zero_to_one_is_refused_before_a_run(env, tmp_path, value):
    data = tmp_path / "layer.csv"
    data.write_text(LAYER_TABLE)
    proc = cli(env, "diffusion", "fit", str(data), "--method", "layer", "--unit-t", "min",
               "--dx-cu", value)
    assert proc.returncode != 0
    assert "outside 0 to 1" in proc.stdout + proc.stderr and "not percent" in proc.stdout + proc.stderr
    assert not Path(env["MESO_KIT_RUNS"]).exists() or not any(Path(env["MESO_KIT_RUNS"]).iterdir())


def test_arrhenius_fit_prints_the_columns_it_used(env, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    pytest.importorskip("matplotlib")
    data = tmp_path / "arr.csv"                  # the kit mark in err_pct leaves open which one is D
    data.write_text("T,err_pct,D\n800,5,1.2e-14\n850,-,4.1e-14\n900,5,1.1e-13\n950,5,2.9e-13\n"
                    "1000,5,6.5e-13\n")
    fit = ("diffusion", "fit", str(data), "--method", "arrhenius", "--unit-T", "C")
    stopped = cli(env, *fit, check=2)
    assert "column 'err_pct' ('-' in line 3) or column 'D' is meant" in stopped.stderr
    assert "--D-col NAME" in stopped.stderr
    text = cli(env, *fit, "--D-col", "D", check=0).stdout
    assert "columns: temperature = 'T' in C, D = 'D'" in text
