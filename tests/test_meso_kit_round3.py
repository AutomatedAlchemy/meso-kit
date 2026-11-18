"""meso-kit: film and check details, set 3."""
import csv
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"

DIFF = {"length": 6e-5, "nx": 61, "time": 40.0, "D": "1e-12", "bc": "fixed", "init": "step",
        "c_left": 1.0, "c_right": 0.0, "dt": None, "r": 0.6, "frames": 200, "lang": "de"}


def _main():
    name = "meso_kit_test_round3_main"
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


def _skill():
    return " ".join(_main().SKILL_MD_CONTENT.split())


# ── R3-M1: the step where the profile stops being monotone ──────────────────

def test_first_nonmonotone_step_against_a_hand_loop():
    np = pytest.importorskip("numpy")
    md = _mod("meso_diffusion")
    # explicit update by hand; the start falls from 1 to 0, so any rise is a zigzag
    c = np.zeros(61)
    c[:30], c[30] = 1.0, 0.5
    zig = None
    for n in range(1, 30):
        c[1:-1] = c[1:-1] + 0.6 * (c[2:] - 2 * c[1:-1] + c[:-2])
        if zig is None and np.any(np.diff(c) > 1e-9):
            zig = n
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme="explicit"))
    out = md.simulate(c0, dx, D, dt, 30, "explicit", "fixed")
    assert out["first_nonmonotone_step"] == zig == 4
    assert out["first_nonmonotone_step"] < out["first_overshoot_step"] < out["blow_up_step"]


def test_nonmonotone_is_null_for_a_slab_and_for_implicit():
    md = _mod("meso_diffusion")
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme="explicit", init="slab"))
    assert md.simulate(c0, dx, D, dt, 30, "explicit", "fixed")["first_nonmonotone_step"] is None
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme="implicit"))
    assert md.simulate(c0, dx, D, dt, Nt, "implicit", "fixed")["first_nonmonotone_step"] is None
    # Crank-Nicolson at r = 10 zigzags but stays inside [0, 1]
    x, dx, c0, D, d_max, dt, Nt = md.setup(dict(DIFF, scheme="cn", r=10.0))
    out = md.simulate(c0, dx, D, dt, Nt, "cn", "fixed")
    assert out["first_nonmonotone_step"] == 1 and out["first_overshoot_step"] is None


def test_three_steps_in_values_note_and_summary_in_order(tmp_path):
    md = _mod("meso_diffusion")
    values, checks, _ = md.run(dict(DIFF, scheme="explicit", film_until=40.0), str(tmp_path))
    assert values["first_nonmonotone_step"] == 4
    assert values["first_nonmonotone_t"] == pytest.approx(2.4)
    note = [c for c in checks if c["name"] == "stable"][0]["note"]
    assert note.index("step 4") < note.index("step 7") < note.index("step 17")
    text = _main().format_diffusion({"values": values})
    assert text.index("zigzag") < text.index("overshoot") < text.index("blow-up")
    assert "step 4" in text
    meta = json.loads((tmp_path / "film" / "meta.json").read_text())
    assert meta["first_nonmonotone_step"] == 4


def test_skill_names_the_three_steps_in_order():
    s = _skill()
    assert "visible start" not in s
    i = s.index("`first_nonmonotone_step`")
    assert i < s.index("`first_overshoot_step`/`_t`", i) < s.index("`blow_up_step`/`blow_up_t`", i)
    assert "4, 7 and 17" in s


# ── R3-M3: the time of the last frame ───────────────────────────────────────

def test_film_end_t_in_result_and_note(tmp_path):
    md = _mod("meso_diffusion")
    values, _, _ = md.run(dict(DIFF, scheme="implicit", film_until=40.0), str(tmp_path))
    assert values["film_end_t"] == pytest.approx(39.6)
    header, rows = _csv(tmp_path / "film" / "frames.csv")
    assert float(rows[-1][1]) == pytest.approx(values["film_end_t"])
    meta = json.loads((tmp_path / "film" / "meta.json").read_text())
    assert "letztes Bild bei t = 39,6 s" in meta["note"]
    assert "bis 40 s" not in meta["note"].replace("angefordert bis 40 s", "")
    assert meta["film_end_t"] == pytest.approx(39.6)
    assert "t = 39.6 s" in _main().format_diffusion({"values": values})


# ── R3-M2, R3-M4, R3-M5: phasefield ─────────────────────────────────────────

def test_phasefield_mean_abs_c_units_and_box_ratio(tmp_path):
    np = pytest.importorskip("numpy")
    mp = _mod("meso_phasefield")
    params = {"model": "ch", "n": 32, "replicas": 2, "steps": 60, "dt": 1.0, "c0": 0.0,
              "noise": 0.05, "kappa": 1.0, "seed": 3, "frames": 10, "sample_every": 1, "lang": "de"}
    values, checks, _ = mp.run(params, str(tmp_path))
    film = tmp_path / "film"
    meta = json.loads((film / "meta.json").read_text())
    assert meta["unit_xy"] == "Gitterabständen"
    header, rows = _csv(film / "curves.csv")
    col = header.index("mean_abs_c")
    assert "mean_abs_c" in meta["columns"]
    curves = {float(r[0]): r for r in rows}
    fh, frows = _csv(film / "frames.csv")
    field = np.load(film / "field.npy")
    for k, fr in enumerate(frows):
        # mean |c| of the filmed replica, computed from the filmed snapshot
        assert float(curves[float(fr[1])][col]) == pytest.approx(float(np.abs(field[k]).mean()), rel=1e-5)
    assert float(rows[0][col]) < 0.05                    # the noisy start is not separated
    assert values["L_end_over_n"] == pytest.approx(values["L_final"] / 32)
    assert not any("L_end_over_n" in c["name"] for c in checks)
    assert "L_end/n" in _main().format_phasefield({"values": values})


def test_ising_unit_reads_after_x_in(tmp_path):
    mi = _mod("meso_ising")
    params = {"L": [8], "T": [2.0], "sweeps": 60, "therm": 20, "seed": 1, "frames": 5,
              "film_T": [2.0], "start": "hot", "lang": "de"}
    mi.run(params, str(tmp_path))
    assert json.loads((tmp_path / "film" / "meta.json").read_text())["unit_xy"] == "Gitterplätzen"


def test_skill_explains_L_and_the_box_limit():
    s = _skill()
    assert "period of the pattern, about twice the width of one domain" in s
    assert "mean |c| below 0.5" in s and "`mean_abs_c`" in s
    assert "small amplitude" in s
    assert "a quarter of the box" in s and "`L_end_over_n`" in s
    assert "`--steps`" in s and "larger `--n`" in s
