"""meso-kit: --lang en|de for the film/ text (titles, notes, column labels, unit names)."""
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"

GERMAN = re.compile(r"Gitter|Zeit|Bild|Läufer|Leerstelle|Masse|Konzentration|Ordnungs|Replikat|"
                    r"freie Energie|mittleres|gemessen|Aufenthalt|Schritt|explizit|implizit|"
                    r"erhalten|Strukturfaktor|gefilmt|Ising-Modell|angefordert|zerfallen")

DIFF = {"length": 6e-5, "nx": 41, "time": 10.0, "D": "1e-12", "bc": "fixed", "init": "step",
        "c_left": 1.0, "c_right": 0.0, "dt": None, "r": 0.6, "frames": 8, "scheme": "explicit",
        "film_until": 10.0}
PF = {"model": "ac", "n": 32, "replicas": 2, "steps": 30, "dt": 1.0, "c0": 0.0,
      "noise": 0.05, "kappa": 1.0, "seed": 5, "frames": 8, "sample_every": 1}
IS = {"L": [8], "T": [2.0, 2.5], "sweeps": 40, "therm": 10, "seed": 1, "frames": 5,
      "film_T": [2.0, 2.5], "start": "hot"}
KMC = {"walkers": 200, "jumps": 50, "a": 2.86, "rate": 1e6, "seed": 1, "frames": 6}


def _mod(name):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    spec = importlib.util.spec_from_file_location("meso_kit_test_lang_main", MAIN)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("meso_kit_test_lang_main", module)
    spec.loader.exec_module(module)
    return importlib.import_module(f"meso_kit.{name}")


def _all_runs(tmp_path, lang):
    """Every film folder of the four solvers, run with params + lang (None: no lang key)."""
    extra = {} if lang is None else {"lang": lang}
    md, mp, mi, mk = (_mod(n) for n in ("meso_diffusion", "meso_phasefield", "meso_ising", "meso_kmc"))
    md.run(dict(DIFF, **extra), str(tmp_path / "d"))
    mp.run(dict(PF, **extra), str(tmp_path / "p"))
    mi.run(dict(IS, **extra), str(tmp_path / "i"))
    mk.run(dict(KMC, **extra), str(tmp_path / "k"))
    return [tmp_path / "d" / "film", tmp_path / "p" / "film", tmp_path / "i" / "film",
            tmp_path / "i" / "film_T2.50", tmp_path / "k" / "film"]


def _texts(meta):
    out = [meta["title"], meta["note"] if "note" in meta else "", meta["field_label"],
           meta["unit_t"], meta["unit_xy"]]
    for col in meta["columns"].values():
        out += [col["label"], col["unit"]]
    return out


@pytest.mark.parametrize("lang", [None, "en"])
def test_english_is_the_default_and_has_no_german_text(tmp_path, lang):
    for folder in _all_runs(tmp_path, lang):
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["lang"] == "en"
        for text in _texts(meta):
            assert not GERMAN.search(text), f"{folder.parent.name}: German text in {text!r}"


def test_german_stays_available(tmp_path):
    seen = {}
    for folder in _all_runs(tmp_path, "de"):
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["lang"] == "de"
        seen[folder.parent.name] = meta
    assert seen["d"]["title"] == "Diffusion 1D, explizit, r = 0,6"
    assert seen["p"]["unit_xy"] == "Gitterabständen" and seen["p"]["unit_t"] == "Zeiteinheiten"
    assert seen["i"]["unit_xy"] == "Gitterplätzen" and seen["i"]["title"].startswith("Ising-Modell")
    assert seen["k"]["field_label"] == "Aufenthaltsdichte"


def test_english_names_and_numbers(tmp_path):
    films = {f.parent.name: json.loads((f / "meta.json").read_text())
             for f in _all_runs(tmp_path, "en")}
    assert films["d"]["title"] == "Diffusion 1D, explicit, r = 0.6"
    assert films["p"]["unit_xy"] == "lattice spacings" and films["p"]["unit_t"] == "time units"
    assert films["i"]["unit_xy"] == "lattice sites" and films["i"]["unit_t"] == "sweeps"
    assert films["i"]["title"] in ("Ising model 8x8, T = 2.0", "Ising model 8x8, T = 2.5")
    assert films["k"]["title"].startswith("kMC vacancies, 200 walkers") and "1e+06" in films["k"]["title"]


def test_bad_language_is_an_error(tmp_path):
    md = _mod("meso_diffusion")
    with pytest.raises(ValueError, match="lang"):
        md.run(dict(DIFF, lang="fr"), str(tmp_path))


@pytest.mark.parametrize("command", ["diffusion", "phasefield", "ising", "kmc"])
def test_every_film_command_takes_lang(command):
    proc = subprocess.run([sys.executable, str(MAIN), command, "--help"], capture_output=True,
                          text=True, timeout=60)
    assert proc.returncode == 0 and "--lang {en,de}" in proc.stdout
    bad = subprocess.run([sys.executable, str(MAIN), command, "--lang", "fr"], capture_output=True,
                         text=True, timeout=60)
    assert bad.returncode == 2 and "invalid choice" in bad.stderr


def test_cli_passes_lang_to_the_film(tmp_path):
    env = dict(os.environ, MESO_KIT_RUNS=str(tmp_path / "runs"), MESO_KIT_MIN_FREE_GB="0",
               MESO_KIT_PYTHON=sys.executable, OMP_NUM_THREADS="1")
    pytest.importorskip("numpy")
    titles = {}
    for lang in ("en", "de"):
        proc = subprocess.run([sys.executable, str(MAIN), "kmc", "--walkers", "50", "--jumps", "20",
                               "--frames", "4", "--lang", lang, "--name", f"k-{lang}", "--json"],
                              env=env, capture_output=True, text=True, timeout=120)
        assert proc.returncode in (0, 3), proc.stdout + proc.stderr   # 3: a statistical check missed
        run = json.loads(proc.stdout[proc.stdout.index("{"):])["run_dir"]
        titles[lang] = json.loads((Path(run) / "film" / "meta.json").read_text())["title"]
    assert "walkers" in titles["en"] and "Läufer" in titles["de"]
