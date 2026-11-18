"""meso-kit: film and check details, set 4."""
import csv
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"

# German units that read correctly after "<label> in": dative plural or a symbol.
READS_AFTER_IN = {"", "s", "µm", "m", "Å", "Å²", "Zeiteinheiten", "Sweeps",
                  "Gitterabständen", "Gitterplätzen"}

PF = {"model": "ac", "n": 32, "replicas": 3, "steps": 30, "dt": 1.0, "c0": 0.0,
      "noise": 0.05, "kappa": 1.0, "seed": 5, "frames": 8, "sample_every": 1, "lang": "de"}


def _main():
    name = "meso_kit_test_round4_main"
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


# ── R4-M1: no made-up log10_t at t = 0 ─────────────────────────────────────

def test_log10_t_is_empty_at_t0_and_exact_elsewhere(tmp_path):
    mp = _mod("meso_phasefield")
    mp.run(dict(PF), str(tmp_path))
    film = tmp_path / "film"
    for name in ("frames.csv", "curves.csv"):
        header, rows = _csv(film / name)
        col = header.index("log10_t")
        tcol = header.index("t")
        assert float(rows[0][tcol]) == 0.0 and rows[0][col] == ""
        for row in rows[1:]:
            t = float(row[tcol])
            assert t > 0 and float(row[col]) == pytest.approx(math.log10(t), abs=1e-8)
    # hand values: t = 1 -> 0, t = 10 -> 1
    header, rows = _csv(film / "curves.csv")
    by_t = {float(r[0]): r[1] for r in rows}
    assert float(by_t[1.0]) == 0.0 and float(by_t[10.0]) == pytest.approx(1.0)


def test_skill_says_where_a_log10_t_film_starts():
    assert "starts at the first frame with t above 0" in _skill()
    assert "empty `log10_t` cell" in _skill()


# ── R4-M2: every unit reads after "in" ──────────────────────────────────────

def _films(tmp_path):
    md, mp, mi, mk = (_mod(n) for n in ("meso_diffusion", "meso_phasefield", "meso_ising", "meso_kmc"))
    out = {}
    diff = {"length": 6e-5, "nx": 41, "time": 10.0, "D": "1e-12", "bc": "fixed", "init": "step",
            "c_left": 1.0, "c_right": 0.0, "dt": None, "r": 0.4, "frames": 10}
    for scheme in ("explicit", "implicit"):
        md.run(dict(diff, scheme=scheme), str(tmp_path / f"d_{scheme}"))
        out[f"diffusion {scheme}"] = tmp_path / f"d_{scheme}" / "film"
    md.run(dict(diff, length=0.05, scheme="implicit"), str(tmp_path / "d_long"))
    out["diffusion m"] = tmp_path / "d_long" / "film"
    for model, reps in (("ac", 3), ("ch", 1)):
        mp.run(dict(PF, model=model, replicas=reps), str(tmp_path / f"pf_{model}"))
        out[f"phasefield {model}"] = tmp_path / f"pf_{model}" / "film"
    mi.run({"L": [8], "T": [2.0, 2.5], "sweeps": 40, "therm": 10, "seed": 1, "frames": 5,
            "film_T": [2.0, 2.5], "start": "hot", "lang": "de"}, str(tmp_path / "is"))
    for folder in sorted((tmp_path / "is").glob("film*")):
        out[f"ising {folder.name}"] = folder
    mk.run({"walkers": 200, "jumps": 50, "a": 2.86, "rate": 1e6, "seed": 1, "frames": 6, "lang": "de"},
           str(tmp_path / "kmc"))
    out["kmc"] = tmp_path / "kmc" / "film"
    return out


def test_every_unit_of_every_film_reads_after_in(tmp_path):
    films = _films(tmp_path)
    assert len(films) == 8
    seen = set()
    for what, folder in films.items():
        meta = json.loads((folder / "meta.json").read_text())
        units = {"unit_t": meta["unit_t"], "unit_xy": meta["unit_xy"]}
        units.update({f"columns.{k}": v["unit"] for k, v in meta["columns"].items()})
        for key, unit in units.items():
            assert unit in READS_AFTER_IN, f"{what} {key}: '{unit}' does not read after 'in'"
            seen.add(unit)
    assert {"Gitterabständen", "Gitterplätzen", "Å²", "µm", "m"} <= seen


# ── R4-M3: the label of mean_c names the replica mean ───────────────────────

def test_mean_c_label_names_the_replica_mean(tmp_path):
    np = pytest.importorskip("numpy")
    mp = _mod("meso_phasefield")
    mp.run(dict(PF), str(tmp_path / "a"))
    meta = json.loads((tmp_path / "a" / "film" / "meta.json").read_text())
    assert meta["columns"]["mean_c"]["label"] == "mittleres c (Mittel über 3 Replikate)"
    # the column is the replica mean, which differs from the filmed field's mean
    header, rows = _csv(tmp_path / "a" / "film" / "curves.csv")
    field = np.load(tmp_path / "a" / "film" / "field.npy")
    last = float(rows[-1][header.index("mean_c")])
    assert abs(last - float(field[-1].mean())) > 1e-6
    mp.run(dict(PF, replicas=1), str(tmp_path / "b"))
    meta = json.loads((tmp_path / "b" / "film" / "meta.json").read_text())
    assert meta["columns"]["mean_c"]["label"] == "mittleres c"


# ── R4-M4: the measured threshold of the single-replica slowdown ───────────

def test_skill_states_the_measured_threshold():
    s = _skill()
    assert "a fifth" not in s
    assert "slows after L reaches about a quarter of the box, L/n about 0.27" in s
    assert "slope 0.46 over t = 400..1000, L/n 0.18 to 0.27, and 0.36 over t = 1000..2000" in s
