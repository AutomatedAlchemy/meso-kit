"""meso-kit: film folders for teaching videos (polish round of 2026-11-14, items M1 to M12)."""
import csv
import importlib
import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"


def _main():
    name = "meso_kit_test_films_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MAIN)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _mod(name):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    _main()
    return importlib.import_module(f"meso_kit.{name}")


def _csv(path):
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    return rows[0], rows[1:]


def _recipes():
    """The bash lines of the skill text's recipe part, as argument lists."""
    main = _main()
    text = main.SKILL_MD_CONTENT
    part = text[text.index("## Recipes"):text.index("## Films")]
    lines = []
    for block in re.findall(r"```bash\n(.*?)```", part, re.S):
        for line in block.splitlines():
            if line.startswith(main.CMD):
                lines.append(shlex.split(line[len(main.CMD):]))
    return lines


DIFF = {"length": 6e-5, "nx": 61, "time": 40.0, "D": "1e-12", "bc": "fixed", "init": "step",
        "c_left": 1.0, "c_right": 0.0, "dt": None, "r": 0.6, "frames": 200}


# ── M1: overshoot and blow-up are two values ────────────────────────────────

def test_overshoot_and_blow_up_steps_against_a_hand_loop():
    np = pytest.importorskip("numpy")
    md = _mod("meso_diffusion")
    # explicit update written out by hand: c_i += r (c_i+1 - 2 c_i + c_i-1), ends fixed
    c = np.zeros(61)
    c[:30], c[30] = 1.0, 0.5
    over = blow = None
    for n in range(1, 60):
        c[1:-1] = c[1:-1] + 0.6 * (c[2:] - 2 * c[1:-1] + c[:-2])
        if over is None and (c.min() < -1e-3 or c.max() > 1 + 1e-3):
            over = n
        if blow is None and np.abs(c).max() > 2:
            blow = n
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme="explicit"))
    out = md.simulate(c0, dx, D, dt, 60, "explicit", "fixed")
    assert (out["first_overshoot_step"], out["blow_up_step"]) == (over, blow) == (7, 17)


def test_implicit_and_cn_do_not_overshoot_a_step():
    md = _mod("meso_diffusion")
    for scheme, r in (("implicit", 0.6), ("cn", 0.6), ("cn", 10.0)):
        x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme=scheme, r=r))
        out = md.simulate(c0, dx, D, dt, Nt, scheme, "fixed")
        assert out["first_overshoot_step"] is None and out["blow_up_step"] is None


def test_summary_names_both_steps(tmp_path):
    md = _mod("meso_diffusion")
    values, checks, _ = md.run(dict(DIFF, scheme="explicit", film_until=40.0), str(tmp_path))
    assert values["first_overshoot_step"] == 7 and values["first_overshoot_t"] == pytest.approx(4.2)
    assert values["blow_up_step"] == 17 and values["blow_up_t"] == pytest.approx(10.2)
    assert "first_unstable_step" not in values
    note = [c for c in checks if c["name"] == "stable"][0]["note"]
    assert "overshoot" in note and "step 7" in note and "blow-up (max|c| > 2)" in note and "step 17" in note
    text = _main().format_diffusion({"values": values})
    assert "overshoot" in text and "step 7" in text and "blow-up" in text and "step 17" in text


# ── M2, M3: no cap value, curves.csv starts with t ──────────────────────────

def test_frozen_run_writes_no_cap_value(tmp_path):
    np = pytest.importorskip("numpy")
    md = _mod("meso_diffusion")
    values, checks, _ = md.run(dict(DIFF, scheme="explicit", time=300.0), str(tmp_path))
    frozen = values["frozen_step"]
    assert frozen is not None and 100 < frozen < 500
    assert values["max_abs_c"] is None and values["erf_max_error"] is None
    erf = [c for c in checks if c["name"] == "erf_max_error"][0]
    assert erf["value"] is None and f"step {frozen}" in erf["note"]
    header, rows = _csv(tmp_path / "film" / "curves.csv")
    assert header == ["t", "step", "max_abs_c", "mass"]
    for row in rows:
        step = int(row[1])
        if step >= frozen:
            assert row[2] == "" and row[3] == ""
        else:
            assert float(row[2]) < 1e30
    meta = json.loads((tmp_path / "film" / "meta.json").read_text())
    assert f"Schritt {frozen}" in meta["note"] and "keine Werte" in meta["note"]
    assert meta["title"] == "Diffusion 1D, explizit, r = 0,6" and meta["curve_default"] == "max_abs_c"
    for path in (tmp_path / "film").iterdir():
        if path.suffix in (".csv", ".json"):
            assert "1e+30" not in path.read_text() and "1e30\"" not in path.read_text()
    prof = np.load(tmp_path / "film" / "profile.npy")
    assert np.all(np.isfinite(prof)) and np.abs(prof).max() < 1e30


# ── M7: --film-until ────────────────────────────────────────────────────────

def test_film_until_gives_the_same_frame_times_for_every_scheme(tmp_path):
    md = _mod("meso_diffusion")
    times = {}
    for scheme in ("explicit", "implicit", "cn"):
        out = tmp_path / scheme
        values, _, _ = md.run(dict(DIFF, scheme=scheme, time=300.0, film_until=40.0, frames=30),
                              str(out))
        header, rows = _csv(out / "film" / "frames.csv")
        times[scheme] = [float(r[1]) for r in rows]
    assert times["explicit"] == times["implicit"] == times["cn"]
    t = times["implicit"]
    assert len(t) == 30 and t[0] == 0 and 39 < t[-1] <= 40
    gaps = [b - a for a, b in zip(t, t[1:])]
    assert max(gaps) - min(gaps) <= 0.6 + 1e-9           # equal spacing up to one step dt = 0.6 s


def test_film_until_ends_where_the_run_froze(tmp_path):
    md = _mod("meso_diffusion")
    values, _, _ = md.run(dict(DIFF, scheme="explicit", time=300.0, film_until=300.0, frames=100),
                          str(tmp_path))
    header, rows = _csv(tmp_path / "film" / "frames.csv")
    steps = [int(r[2]) for r in rows]
    assert steps[-1] < values["frozen_step"] and steps[-1] > 0.9 * values["frozen_step"]
    meta = json.loads((tmp_path / "film" / "meta.json").read_text())
    assert "der Film endet davor" in meta["note"]
    assert values["film_end_t"] == pytest.approx(steps[-1] * 0.6)


def test_film_until_must_lie_within_the_run(capsys):
    code = _main().main(["diffusion", "--time", "40", "--film-until", "50"])
    assert code != 0 and "--film-until" in capsys.readouterr().err


# ── M4, M5, M10, M11: phasefield film ───────────────────────────────────────

def _interface_length(c):
    """2 n^2 / (opposite-sign neighbour pairs), periodic, written out by hand."""
    s = c > 0
    n = s.shape[0]
    pairs = 0
    for i in range(n):
        for j in range(n):
            pairs += s[i, j] != s[(i + 1) % n, j]
            pairs += s[i, j] != s[i, (j + 1) % n]
    return 2.0 * n * n / pairs


def test_phasefield_curves_carry_log10_t_and_the_filmed_replica(tmp_path):
    np = pytest.importorskip("numpy")
    mp = _mod("meso_phasefield")
    params = {"model": "ac", "n": 32, "replicas": 3, "steps": 40, "dt": 1.0, "c0": 0.0,
              "noise": 0.05, "kappa": 1.0, "seed": 7, "frames": 12, "sample_every": 1}
    mp.run(params, str(tmp_path))
    film = tmp_path / "film"
    meta = json.loads((film / "meta.json").read_text())
    header, rows = _csv(film / "curves.csv")
    assert header[:3] == ["t", "log10_t", "L_film"] and "L" in header
    assert meta["curve_default"] == "L_film" and meta["sync_default"] == "log10_t"
    assert meta["unit_t"] == "Zeiteinheiten"
    assert "Replikat 1 von 3" in meta["note"] and "Seed 7" in meta["note"]
    curves = {float(r[0]): r for r in rows}
    fh, frows = _csv(film / "frames.csv")
    field = np.load(film / "field.npy")
    checked = 0
    for k, fr in enumerate(frows):
        t = float(fr[1])
        if t in curves and t > 0 and curves[t][2]:
            row = curves[t]
            assert float(row[1]) == pytest.approx(float(fr[fh.index("log10_t")]))
            assert float(row[2]) == pytest.approx(_interface_length(field[k]))
            checked += 1
    assert checked >= 3
    # L is the mean over 3 replicas and differs from the filmed one
    assert any(abs(float(r[2]) - float(r[3])) > 1e-6 for r in rows[1:] if r[2] and r[3])


# ── M8, M9, M11: Ising film ─────────────────────────────────────────────────

def test_ising_film_every_and_dense_curve(tmp_path):
    np = pytest.importorskip("numpy")
    mi = _mod("meso_ising")
    params = {"L": [8], "T": [2.0, 2.27], "sweeps": 60, "therm": 20, "seed": 1, "frames": 200,
              "film_every": 7, "film_T": [2.0, 2.27], "start": "hot"}
    values, checks, outputs = mi.run(params, str(tmp_path))
    assert outputs["film_dir_T2.27"] == "film_T2.27"
    for folder in ("film", "film_T2.27"):
        film = tmp_path / folder
        meta = json.loads((film / "meta.json").read_text())
        assert meta["field_values"] == [-1, 1]
        assert meta["curve_default"] == "absM" and meta["title"].startswith("Ising-Modell")
        assert meta["title"].endswith("T = 2,0" if folder == "film" else "T = 2,27")
        assert "alle 7 Sweeps" in meta["note"] and "jedem Sweep" in meta["note"]
        header, rows = _csv(film / "curves.csv")
        assert header == ["t", "absM"] and [int(r[0]) for r in rows] == list(range(81))
        fh, frows = _csv(film / "frames.csv")
        sweeps = [int(r[1]) for r in frows]
        assert sweeps == list(range(0, 78, 7)) + [80]
        field = np.load(film / "field.npy")
        # the curve at a snapshot's sweep equals |M| of that snapshot
        for k, sw in enumerate(sweeps):
            assert float(rows[sw][1]) == pytest.approx(abs(field[k].sum()) / 64, abs=1e-9)


def test_ising_dense_series_matches_measured_part():
    np = pytest.importorskip("numpy")
    mi = _mod("meso_ising")
    out = mi.simulate(8, [2.0, 3.0], sweeps=50, therm=10, seed=2)
    assert out["m_all"].shape == (61, 2)
    np.testing.assert_array_equal(out["m_all"][11:], out["m"])


# ── M6: the recipe uses one --n for both models ─────────────────────────────

def test_video2_recipe_uses_the_same_n():
    pf = [a for a in _recipes() if a[0] == "phasefield"]
    models = {a[a.index("--model") + 1]: a for a in pf}
    assert set(models) == {"ch", "ac"}
    ns = {m: a[a.index("--n") + 1] for m, a in models.items()}
    assert ns["ch"] == ns["ac"]


def test_video1_recipe_uses_film_until_and_a_short_bar():
    diff = [a for a in _recipes() if a[0] == "diffusion"]
    assert {a[a.index("--scheme") + 1] for a in diff} == {"explicit", "implicit"}
    for a in diff:
        until = float(a[a.index("--film-until") + 1])
        length = float(a[a.index("--length") + 1])
        diff_len = 2 * (1e-12 * until) ** 0.5            # D default 1e-12 m2/s
        assert 3 <= length / diff_len <= 8


def test_recipe_lines_parse():
    main = _main()
    lines = _recipes()
    assert len(lines) >= 5
    for args in lines:
        main.build_parser().parse_args(args)


# ── M12: --detach help names the command as the skill does ──────────────────

def test_detach_help_names_the_skill_command(capsys):
    main = _main()
    with pytest.raises(SystemExit):
        main.build_parser().parse_args(["diffusion", "--help"])
    # argparse wraps the long path at any character, so compare without white space
    out = "".join(capsys.readouterr().out.split())
    assert "".join(f"{main.CMD} collect RUN".split()) in out
    assert "meso-kit collect" not in out
    assert f"{main.CMD} collect RUN" in main.SKILL_MD_CONTENT
