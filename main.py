#!/usr/bin/env python3
"""meso-kit: small solvers for a materials simulation lecture and for diffusion lab
experiments: 1D diffusion with explicit/implicit/Crank-Nicolson steps
and fits of measured profiles, Cahn-Hilliard and Allen-Cahn phase field, the 2D Ising
model and kinetic Monte Carlo of vacancies.

Standard library only (Python 3.9+). Each command writes a run folder through simrun
(~/meso-kit/runs, env MESO_KIT_RUNS) and runs worker.py with the engine python
meso-python: the variable MESO_KIT_PYTHON, else the tool-owned venv that `setup-venv`
creates at ~/.local/share/meso-kit/venv. Every run checks itself against a known
result and writes a film/ folder for simfilm.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR = SCRIPT_PATH.parent
PACKAGE = "meso_kit"
KIT_VERSION = "0.2.0"
SKILL_NAME = "meso-kit"
SKILL_DIR = Path.home() / ".claude" / "skills" / SKILL_NAME
SKILL_FILE = SKILL_DIR / "SKILL.md"
ENGINE_REQUIREMENTS = SCRIPT_DIR / "requirements-engine.txt"

METADATA = {
    "name": "meso-kit",
    "capability": "simulation",
    "domain": "mesoscale",
    "desktop_file": "meso-kit.desktop",
    "icon": "applications-science",
    "desc": "Small solvers for a materials simulation lecture: 1D diffusion (explicit, implicit, "
            "Crank-Nicolson, D(c)) and fits of measured profiles (erf, Boltzmann-Matano, layer "
            "growth, Arrhenius), Cahn-Hilliard and Allen-Cahn phase field, 2D Ising, vacancy kMC; "
            "each run checks itself and writes a film/ folder for simfilm.",
    "terminal": True,
    "args": [],
    "tags": ["CLI"],
    "alias": "meso-kit",
    "skill_name": SKILL_NAME,
}

CMD = "meso-kit"

SKILL_MD_CONTENT = f'''---
name: {SKILL_NAME}
description: Small teaching solvers for a materials simulation lecture (diffusion, phase field, Monte Carlo) and for diffusion lab experiments — 1D diffusion with explicit, implicit and Crank-Nicolson steps (stability limit r = D dt/dx^2 <= 0.5, the step where the explicit scheme blows up, erf solution, concentration-dependent D(c)), evaluation of measured concentration profiles from CSV/XLSX (erf fit, Boltzmann-Matano with Matano plane and wt% to at% conversion, parabolic layer growth w^2 = k t, Arrhenius Q and D0), Cahn-Hilliard versus Allen-Cahn phase field (coarsening exponents 1/3 and 1/2), 2D Ising model with Metropolis (magnetisation, energy, Binder cumulant against Onsager), kinetic Monte Carlo of vacancies (D = Gamma a^2/4); every run checks itself and writes a film/ folder that simfilm turns into a video. Use when the user asks "explicit vs implicit Euler for diffusion", "diffusion scheme going unstable", "fit D from this diffusion couple profile", "activation energy from D at three temperatures", "layer growth constant", "Allen-Cahn vs Cahn-Hilliard", "Ising model at Tc", "kinetic Monte Carlo random walk"; German "Diffusionsprofil auswerten", "Matano-Ebene", "Aktivierungsenergie aus Arrhenius", "Schichtwachstum", "explizit gegen implizit", "Stabilitätsgrenze", "Phasenfeld", "Ising-Modell", "Binder-Kumulante", "kinetisches Monte Carlo", "Leerstellendiffusion simulieren". NOT for atomistic MD (lammps-kit), electron diffraction (em-kit), building crystal structures (atoms-kit) or making the video (simfilm).
---

# meso-kit — teaching solvers for materials simulation

## What it cannot do

The solvers are small and made for teaching. They do not replace a research code.

- Diffusion runs in one dimension only, along a flat bar at constant temperature. There is no
  2D or 3D diffusion, for example around a precipitate or into a sphere. FiPy can do that.
  `diffusion fit` evaluates measured profiles along one direction only.
- The phase field has two phases in a 2D periodic box, with a fixed model energy and model
  units. There is no grain growth with many grains (MOOSE has a module for it) and there are no
  dendrites.
- No real alloys in the phase field and no phase diagrams. pycalphad calculates phase diagrams
  from a thermodynamic database.
- No sorption: the kit does not evaluate mass gain against time, for example the water uptake of
  a polymer film.
- The Ising model has a square lattice and no outer field. Kinetic Monte Carlo moves single
  vacancies on a 2D square lattice; they do not interact.
- `diffusion fit --method layer` gives a valid D only for a couple that reacts as A2B, AB and AB2. For
  any other layer, such as an oxide, use only its growth constant k.

Commands are shown as the alias `meso-kit`. In a shell without the alias, run
`python3 main.py` from the kit's folder instead. The solvers run in an engine python with
numpy and scipy: `MESO_KIT_PYTHON`, else the venv that `{CMD} setup-venv` creates. Every command writes a run folder in `~/meso-kit/runs/<name>-N/`
(env `MESO_KIT_RUNS`), prints its checks and exits 3 when a check fails. Each run
folder holds `result.json`, `summary.json` and a `film/` folder (simfilm input).

## Commands

```bash
{CMD} setup-venv                               # once: create the engine venv (numpy, scipy, pandas, openpyxl, matplotlib)
{CMD} doctor [--lecture-dir DIR] [--data-file FILE]   # engine python, free disk, optional input paths
{CMD} diffusion [--length 1e-3 --nx 401 --time 3600 --D 1e-12 --scheme cn --r 0.4 --bc fixed --init step --frames 200 --film-until T]
{CMD} diffusion fit DATA --method erf|matano|layer|arrhenius [...]
{CMD} phasefield --model ch|ac [--n N --replicas R --steps N --dt 1 --c0 0 --noise 0.05 --kappa 1 --seed 1]
{CMD} ising [--L 50] [--T 2.0 2.27 2.6 | --T 1.5:3.0:0.05] [--sweeps 4000 --therm 500 --film-T 2.27 --film-every N]
{CMD} kmc [--walkers 10000 --jumps 100] [--Eb 0.5 --T 800 --nu 1e13 | --rate G] [--a 1.0]
{CMD} accept [--all | diffusion fit phasefield ising kmc]   # full-size checks, about 2-4 min
{CMD} runs | status [RUN] | collect RUN | resume RUN | cancel RUN | wait RUN
```

Every solver command takes `--name NAME`, `--json` (print result.json), `--detach`
(start in the background; finish later with `{CMD} wait RUN` and
`{CMD} collect RUN`) and `--np N` (FFT threads for phasefield and accept).

## Examples

```bash
# stability of the explicit scheme: r = 0.4 stable, r = 0.6 blows up, CN with D(c)
{CMD} diffusion --scheme explicit --r 0.4 --name expl04
{CMD} diffusion --scheme explicit --r 0.6 --name expl06
{CMD} diffusion --scheme cn --D "expr:1e-13*exp(3*c)" --bc noflux
# diffusion couple measured at three temperatures (one sheet each): D(c) per temperature and Q
{CMD} diffusion fit couple.xlsx --method matano --sheet all --time 201h 151h 76h --temperature 1100C 1200C 1300C --to-atpct Co,Al --avg-range 0.5 2.5
{CMD} kmc --walkers 10000 --jumps 100 --Eb 0.5 --T 800
```

## Recipes for lecture videos (runs for simfilm)

Video 1, explicit against implicit Euler at r = 0.6. The bar (60 µm) is about five
diffusion lengths 2 sqrt(D t) = 12.6 µm of the filmed 40 s, so the profile visibly
spreads. `--film-until 40` gives both runs the same frame times (here one frame per
step: dt = 0.6 s, 67 frames, t = 0 to 39.6 s; the last frame time is `film_end_t` in
result.json and in the film note). The explicit profile zigzags from step 4 (t = 2.4 s),
leaves the range [0, 1] at step 7 (t = 4.2 s, by 0.005 at first) and passes max|c| = 2 at
step 17 (t = 10.2 s). Both runs end with `checks: warn`: the
explicit one because r > 0.5, the implicit one because implicit Euler is first order in
time and misses the exact solution by 1.1e-3 at this dt (the 1e-3 limit is enforced for
cn only). A curve panel next to the films shows `max_abs_c` (the `curve_default`).

```bash
{CMD} diffusion --scheme explicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name expl-video
{CMD} diffusion --scheme implicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name impl-video
```

Video 2, Cahn-Hilliard against Allen-Cahn on the same box size, so that both fields show
the same length per pixel. At n = 512 both exponent checks pass (ch 0.361, ac 0.485);
ch takes about 2 min, ac about 1 to 1.5 min with `--np 4`. At n = 256 the ac exponent
missed its band for one of three seeds (0.437).

```bash
{CMD} phasefield --model ch --n 512 --np 4 --name ch-video
{CMD} phasefield --model ac --n 512 --np 4 --name ac-video
```

Video 3, Ising at three temperatures, one snapshot every 5 sweeps:

```bash
{CMD} ising --L 50 --T 2.0 2.27 2.6 --film-T 2.0 2.27 2.6 --start hot --film-every 5 --name ising-video
```

## Films (what simfilm reads)

- Each film folder has `meta.json` (title, labels and unit names in the language of `--lang`, `en` by default, `de` for German; `lang`, `unit_t`, `sync_default`,
  `note` on how the film was sampled), `frames.csv` and `curves.csv` (first column `t`,
  same unit as the film). `curve_default` in `meta.json` names the `curves.csv` column a
  first curve panel should show: `max_abs_c` (diffusion), `L_film` (phasefield), `absM`
  (ising), `MSD_A2` (kmc). Another kit refers to a film as `meso-kit:RUN` (the folder
  `film/`) or `meso-kit:RUN/SUBFOLDER`.
- diffusion: `curves.csv` columns `t, step, max_abs_c, mass`, sampled every
  max(1, steps/2000) steps.
- phasefield: snapshots are log-spaced in t, `sync_default` is `log10_t`, which is in
  `frames.csv` and `curves.csv`. The row for t = 0 has an empty `log10_t` cell, so a film
  synchronised on `log10_t` starts at the first frame with t above 0. `unit_t` is `time units` (`Zeiteinheiten` with `--lang de`, model time). The film shows
  one replica (replica 1, the seed `--seed`). A curve next to the film uses `L_film`, the
  length scale of that replica; `L` is the mean over all replicas, which the exponent is
  fitted to (ac default: 4 replicas; ch: 1, then `L_film` = `L`).
- ising: one film folder per `--film-T`: the first temperature in `film/`, each further one
  in `film_T<T with two decimals>/`, e.g. `--film-T 2.0 2.27 2.6` gives `film/`,
  `film_T2.27/`, `film_T2.60/`, referred to as `meso-kit:RUN` (T = 2.0),
  `meso-kit:RUN/film_T2.27` and `meso-kit:RUN/film_T2.60`. A snapshot every `--film-every N`
  sweeps (default: `--frames` 200 evenly spaced), plus the last sweep. `curves.csv` holds
  |M| after every sweep from sweep 0, thermalisation included (`--therm`, not averaged).
  `meta.json` has `"field_values": [-1, 1]`: the spin field is never blended.

## Notes

- `diffusion`: grid x_i = i dx on [0, length], dt from `--dt` or `--r` (r = D_max dt/dx^2),
  Nt = int(T/dt + 1e-9) + 1 time points as in plain Euler lecture scripts
  (the 1e-9 guards against round-down, 0.3/0.1 gives 4 points).
  `--D` is a number or `expr:` with c, numbers, + - * / **, exp, log, sqrt.
  `--init step|slab|FILE` (FILE: CSV with x in m and c, or one c per grid point).
  A CSV (`--init` file or `diffusion fit` table) may use `;` or a tab with decimal commas; the
  line on stderr names the separator and decimal sign found. A table that mixes decimal signs,
  has thousands separators (also `1.000` next to whole numbers such as 800) or uses the comma
  as separator and decimal sign is refused, exit 2, when it happens in a column the fit uses.
- `diffusion` reports three steps, each with its time in s (result.json `values`, the
  printed summary and the note of the check `stable`), in the order they happen:
  `first_nonmonotone_step`/`_t`, the first step at which a start that was monotone is no
  longer monotone (the profile zigzags from here; null when the start is not monotone,
  e.g. a slab); `first_overshoot_step`/`_t`, the first step where c leaves the range of
  the start by more than 1e-3 of that range (the excursion is tiny at first);
  `blow_up_step`/`blow_up_t`, the first step with max|c| > 2. At r = 0.6 they are steps
  4, 7 and 17. The explicit scheme never aborts.
  Above max|c| = 1e30 the profile is no longer computed (`frozen_step`): from that step on
  the `curves.csv` cells are empty, `max_abs_c` and `erf_max_error` are null, and the film
  ends there.
- Crank-Nicolson is stable for any r, but above r of about 1 it oscillates at a step: the
  profile is no longer monotone near the step and the wiggles decay without blowing up. At
  a step from 1 to 0 they stayed inside [0, 1] (r 0.6 to 40, measured), so
  `first_overshoot_step` stays empty while `first_nonmonotone_step` is set. Implicit Euler has no such wiggles.
- `--film-until T` films t = 0..T with `--frames` equally spaced frame times, rounded to
  whole steps (at most one frame per step), for every scheme. The last frame can lie
  before T (T not a multiple of dt); `film_end_t` and the film note give its time. Without it, the film covers
  the whole run, except for an unstable explicit run (r > 0.5): steps 0 to 2 x the blow-up
  step.
- `diffusion fit`: `--time`/`--temperature` take units (201h, 30min, 1100C, 1373K).
  `matano` with several sheets and temperatures also fits Arrhenius on the mean D
  (`--avg-range LO HI` in the units of the c column, default 10-90 % of the step).
  `erf` and `matano` take the position column by a whole word in its name (`pos`, `position`,
  `distance`, `depth`, `ort`, `abstand`), by the name `x` alone or with a length unit (`x_um`,
  `x [mm]`; not `x_Al`, that is a mole fraction), or by `pos` inside the name (`xpos`), else the
  first number column. The concentration is the first number column after it. The output names
  both columns. `--x-col --c-col` choose (`--T-col --D-col` for `arrhenius`). When the first
  number column is unclear (text such as `<0.5` in it, or a mark such as `n.d.` while another
  number column follows), every fit stops with exit 2: ask the user which column is meant.
- `diffusion fit --method layer` fits w^2 = k t to a table of anneal time t and layer width w:
  - Columns are found by a whole word in the name (`time`, `t`, `zeit`, `dauer`; `width`, `w`,
    `thickness`, `dicke`, `breite` and a few more), with a unit allowed (`Zeit_min`, `Dicke (um)`).
    A `t` with a temperature unit after it (`T_C`, `T (K)`, `T_anneal (°C)`) is a temperature, not
    the time (`t at 500 C` is a time).
    Temperature, Temperatur, Temp and a name whose only unit is °C or K are temperatures. A letter
    with a digit after it (`t_S1`, `width M1`) is a sample label, not a unit. When a width has a
    name but no column has a time word, the first column with a `t` in its name is the time only if
    no other number column is left (`batch,hours,thickness` stops); read the printed `columns:`
    line and check it against the table.
    If that does not decide, the fit stops and names the columns (exit 2 for a CSV; an XLSX table
    fails in the run with the same message, exit 1 and a failed run folder). Then give
    `--t-col NAME --w-col NAME`. Spaces around header names are ignored. Two names that differ
    only in those spaces stop the fit with exit 2. A column given with `--t-col` or `--w-col` that
    holds text (other than a missing mark such as n.d. or NULL) stops it too, and so does a
    name written twice in the header (`time,width,width`; every fit, also `--x-col`): ask the
    user to rename one.
  - `--unit-t s|min|h|d` (default s, seconds) and `--unit-w um|nm|mm|m` (default um). Ask the user
    for the units when the table does not name them: minutes read as seconds give a k 60 times too
    large. A unit in the column name that contradicts the option or the default stops the fit.
    So does a unit that the kit does not know (`thickness_cm`, `time (ms)`, `width_pm`,
    `t [weeks]`, also with `--unit-t` or `--unit-w`): tell the user to convert the column to
    s, min, h, d or m, mm, um, nm, or to rename it.
    The output names the columns and units used.
  - `--dx-cu` is the mole-fraction difference, a fraction above 0 and up to 1 (0.25, not 25). With
    it the fit also gives D = k/(24 dx_Cu), valid only for an A2B/AB/AB2 couple with a linear
    gradient in the layer. Without it the fit gives k alone. The factor 24 is the mass
    balance of an AB layer between A2B and AB2: composition steps of 1/6 at both boundaries give
    dw/dt = 12 D dx_Cu/w.
  - It prints the exponent n of w ~ t^n with a 95 % interval. This tests the square-root law, R^2
    does not. The check `exponent` warns when 0.5 is outside the interval: then k depends on the
    times used, and D is doubtful. It needs at least three different times.
- `diffusion fit --method arrhenius` reads T and D
  (`--T-col --D-col --unit-T K|C`).
- `phasefield`: L(t) = 2 n^2 / (interface pairs) is the period of the pattern, about twice
  the width of one domain. Before the field has separated (mean |c| below 0.5; column
  `mean_abs_c` of `curves.csv`, filmed replica; ch at n 512: t below 50 to 60; ac: below 10) L is the
  wavelength of a modulation of small amplitude, which the film's ±1 colour scale shows
  as nearly uniform. The growth of a single replica slows after L reaches about a quarter
  of the box, L/n about 0.27 in the ac recipe run (`L_end_over_n` in result.json, final
  L / n, no check; that run ends at 0.41, its filmed replica grows with slope 0.46 over
  t = 400..1000, L/n 0.18 to 0.27, and 0.36 over t = 1000..2000). For a film without
  this slowdown run shorter (`--steps`) or use a larger `--n`. Defaults:
  ch n = 256, one run to t = 10^4, exponent band 0.28-0.38 over t = 500..10^4;
  ac n = 512, 4 replicas (seeds S..S+3) to t = 2000, exponent of the replica mean of L
  over t = 50..2000, band 0.45-0.55. ac uses a split step (exact reaction, exact
  diffusion) so that t is the model time; ch the stabilised semi-implicit step.
- `ising`: `--start cold` (default, all spins up, right for the checks) or `hot` (random,
  better for videos). |M| is the absolute value: an all-down lattice also gives |M| = 1.
'''


def _load_simrun():
    import importlib.util

    name = f"{PACKAGE}.simrun"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / "simrun.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _skill_text() -> str:
    return SKILL_MD_CONTENT


def _skill_status() -> str:
    if not SKILL_FILE.is_file():
        return "absent"
    return "current" if SKILL_FILE.read_text(encoding="utf-8") == _skill_text() else "stale"


if "--advertise" in sys.argv:
    print(json.dumps([{**METADATA, "skill_status": _skill_status()}]))
    sys.exit(0)

import argparse  # noqa: E402
import importlib  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402

simrun = _load_simrun()


def venv_dir() -> Path:
    """The tool-owned engine venv, outside the kit folder."""
    return Path.home() / ".local" / "share" / "meso-kit" / "venv"


def venv_python() -> Path:
    return venv_dir() / "bin" / "python"


def _engine_python():
    """Engine order: MESO_KIT_PYTHON, else the tool-owned venv, else None (simrun then raises
    an error that names `meso-kit setup-venv`)."""
    env = os.environ.get("MESO_KIT_PYTHON")
    if env:
        return env
    venv = venv_python()
    return str(venv) if venv.is_file() else None


def engine_source() -> str:
    """Where the engine comes from: 'MESO_KIT_PYTHON', 'venv' or 'none'."""
    if os.environ.get("MESO_KIT_PYTHON"):
        return "MESO_KIT_PYTHON"
    return "venv" if venv_python().is_file() else "none"


KIT = simrun.Kit(
    "meso-kit", PACKAGE, KIT_VERSION, SCRIPT_DIR,
    reset_files=("summary.json",),
    engines=[simrun.Engine("meso-python", _engine_python,
                           check_argv=["-c", "import numpy, scipy"],
                           hint=f"{CMD} setup-venv (or set MESO_KIT_PYTHON to a python with numpy, "
                                "scipy, pandas, openpyxl, matplotlib)")],
    setup_hint=f"{CMD} setup-venv",
    cmd=CMD,
)
simrun.load_package(KIT)
mx = importlib.import_module(f"{PACKAGE}.meso_expr")

WORKER_FILES = ("worker.py", "meso_common.py", "meso_expr.py", "meso_diffusion.py", "meso_fit.py",
                "meso_phasefield.py", "meso_ising.py", "meso_kmc.py", "meso_accept.py")

LECTURE = {
    "diffusion": "Topic: numerics of differential equations: explicit and implicit Euler, stability "
                 "limit r = D dt/dx^2 <= 0.5.",
    "fit": "Diffusion lab: Boltzmann-Matano analysis, Arrhenius law, parabolic layer growth "
           "D = w^2 / (24 dx_Cu t).",
    "phasefield": "Topic: mesoscale phase field, Allen-Cahn and Cahn-Hilliard equations.",
    "ising": "Topic: Monte Carlo, Metropolis algorithm, Ising model on 50 x 50 with 1E7 Metropolis "
             "steps (= 4000 sweeps).",
    "kmc": "Topic: Monte Carlo, kinetic Monte Carlo (residence-time algorithm, vacancy diffusion).",
}


# ── calculations ────────────────────────────────────────────────────────────

def prepare_worker(run_dir, params, host, np):
    for name in WORKER_FILES:
        shutil.copy2(SCRIPT_DIR / name, Path(run_dir) / name)
    return [simrun.Step("meso-python", ["worker.py", "job.json"])]


def _staged_name(stem, path):
    """A fixed name below inputs/ (simrun allows only A-Za-z0-9._-); the original path
    stays in job.json as params["source_path"]."""
    suffix = Path(path).suffix.lower()
    if not (1 < len(suffix) <= 6 and suffix[1:].isascii() and suffix[1:].isalnum()):
        suffix = ""
    return stem + suffix


def prepare_diffusion(run_dir, params, host, np):
    if params.get("init_path"):
        src = params.pop("init_path")
        params["source_path"] = src
        rec = simrun.stage_input(run_dir, src, "init_profile",
                                 dest=_staged_name("init_profile", src))
        params["init_file"] = rec["path"]
    return prepare_worker(run_dir, params, host, np)


def prepare_fit(run_dir, params, host, np):
    src = params.pop("data_path")
    params["source_path"] = src
    rec = simrun.stage_input(run_dir, src, "data", dest=_staged_name("data", src))
    params["data"] = rec["path"]
    return prepare_worker(run_dir, params, host, np)


def collect_summary(run_dir, job):
    path = Path(run_dir) / "summary.json"
    try:
        summary = simrun.read_json(path)
    except FileNotFoundError:
        raise simrun.SimrunError(f"{Path(run_dir).name}: summary.json is missing; the worker did not "
                                 f"finish (see run.out)") from None
    except (ValueError, OSError) as exc:
        raise simrun.SimrunError(f"{Path(run_dir).name}: summary.json cannot be read: {exc}") from None
    if not isinstance(summary, dict):
        raise simrun.SimrunError(f"{Path(run_dir).name}: summary.json is not a JSON object")
    checks = [simrun.check(**c) for c in summary.get("checks", [])]
    return {"values": summary.get("values", {}), "outputs": summary.get("outputs", {}),
            "checks": checks}


def _g(v, fmt=".4g"):
    return "-" if v is None else format(v, fmt)


def format_diffusion(result):
    v = result.get("values", {})
    line = (f"diffusion {v.get('scheme')}, bc {v.get('bc')}: nx {v.get('nx')}, dt {_g(v.get('dt_s'))} s, "
            f"Nt {v.get('Nt')}, r {_g(v.get('r'))}")
    if v.get("first_nonmonotone_step") is not None:
        line += (f"\nzigzag: the profile is first not monotone at step {v['first_nonmonotone_step']} "
                 f"(t = {_g(v.get('first_nonmonotone_t'))} s)")
    if v.get("first_overshoot_step") is not None:
        line += (f"\novershoot: c first leaves the range of the start at step {v['first_overshoot_step']} "
                 f"(t = {_g(v.get('first_overshoot_t'))} s)")
    if v.get("blow_up_step") is not None:
        line += f"\nblow-up: max|c| > 2 first at step {v['blow_up_step']} (t = {_g(v.get('blow_up_t'))} s)"
    if v.get("frozen_step") is not None:
        line += (f"\nfrozen: max|c| > 1e30 at step {v['frozen_step']} (t = {_g(v.get('frozen_t'))} s); "
                 f"no values after that step (curves.csv cells empty, max_abs_c and erf_max_error null)")
    if v.get("erf_max_error") is not None:
        line += f"\nmax |c - reference| at the end: {_g(v['erf_max_error'], '.3g')}"
    line += f"\nfilm: steps 0..{v.get('film_end_step')}, last frame at t = {_g(v.get('film_end_t'))} s"
    return line


def _pm(value, se):
    return _g(value) + (f" +- {_g(se, '.2g')}" if se is not None else "")


def format_layer(v):
    """The layer fit: k and D with their errors, the columns and units used, the exponent."""
    lines = [f"layer growth: k = {_pm(v.get('k_m2_s'), v.get('k_se_m2_s'))} m2/s, R2 = {_g(v.get('r2'))}"
             + (f", D = {_pm(v['D_m2_s'], v.get('D_se_m2_s'))} m2/s" if v.get("D_m2_s") is not None else "")]
    if v.get("t_col") is not None:
        src = {"option": "--unit-t", "default": "default"}
        srw = {"option": "--unit-w", "default": "default"}
        lines.append(f"columns: time = '{v['t_col']}' in {v.get('unit_t')} ({src.get(v.get('unit_t_source'))}), "
                     f"width = '{v['w_col']}' in {v.get('unit_w')} ({srw.get(v.get('unit_w_source'))})")
    if v.get("exponent") is None:
        lines.append(f"exponent: {v.get('exponent_note') or 'not computed'}")
    else:
        lo, hi = v["exponent_ci95"]
        lines.append(f"exponent n of w ~ t^n (log-log fit, {v['exponent_n']} points): "
                     f"{_g(v['exponent'], '.3f')} +- {_g(v['exponent_se'], '.2f')}, 95 % interval "
                     f"{_g(lo, '.2f')} to {_g(hi, '.2f')} (the square-root law has n = 0.5)")
    if v.get("exponent_left_out"):
        lines.append(f"{v['exponent_left_out']} row(s) with time 0 or width 0 are left out of the exponent "
                     f"(k uses them)")
    if v.get("exponent_warning"):
        lines.append(f"warning: 0.5 is outside the 95 % interval: {v['exponent_warning']}")
    return "\n".join(lines)


def format_fit(result):
    v = result.get("values", {})
    method = result.get("params", {}).get("method")
    unit_x = result.get("params", {}).get("unit_x") or "m"
    if method == "erf":
        return (f"erf fit: D = {_g(v.get('D_m2_s'))} +- {_g(v.get('D_ci95_m2_s'), '.2g')} m2/s (95 %), "
                f"x0 = {_g(v.get('x0_m'))} m, R2 = {_g(v.get('r2'))}\n"
                f"columns: position = '{v.get('x_col')}' in {unit_x}, concentration = '{v.get('c_col')}'")
    if method == "matano":
        lines = [f"{e['sheet']}: x_M = {e['x_M_m'] * 1e6:.1f} um, mean D = {_g(e['D_mean_m2_s'])} m2/s"
                 + (f" at {e['T_K']:.1f} K" if e.get("T_K") else "")
                 + f" (columns: position '{e.get('x_col')}' in {unit_x}, concentration '{e.get('c_col')}')"
                 for e in v.get("sheets", [])]
        arr = v.get("arrhenius")
        if arr:
            lines.append(f"Arrhenius: Q = {arr['Q_kJ_mol']:.1f} +- {_g(arr.get('Q_se_kJ_mol'), '.2g')} kJ/mol, "
                         f"D0 = {_g(arr['D0_m2_s'])} m2/s")
        return "\n".join(lines)
    if method == "layer":
        return format_layer(v)
    unit_T = result.get("params", {}).get("unit_T") or "K"
    return (f"Arrhenius: Q = {_g(v.get('Q_kJ_mol'), '.1f')} +- {_g(v.get('Q_se_kJ_mol'), '.2g')} kJ/mol, "
            f"D0 = {_g(v.get('D0_m2_s'))} m2/s, R2 = {_g(v.get('r2'))}\n"
            f"columns: temperature = '{v.get('T_col')}' in {unit_T}, D = '{v.get('D_col')}'")


def format_phasefield(result):
    v = result.get("values", {})
    return (f"phasefield {v.get('model')}: n {v.get('n')}, t_end {v.get('t_end')}, L_end {_g(v.get('L_final'))}, "
            f"growth exponent {_g(v.get('growth_exponent'), '.3f')}, L_end/n {_g(v.get('L_end_over_n'), '.3f')}")


def format_ising(result):
    v = result.get("values", {})
    lines = ["   L      T     |M|        e      U4    tau_int"]
    for r in v.get("observables", []):
        lines.append(f"{r['L']:4d} {r['T']:6.3f} {r['absM']:7.4f} {r['e']:8.4f} {r['U4']:7.4f} "
                     f"{r['tau_int_absM']:8.1f}")
    return "\n".join(lines)


def format_kmc(result):
    v = result.get("values", {})
    return (f"kmc: Gamma = {_g(v.get('Gamma_per_s'))} 1/s, D_msd = {_g(v.get('D_msd_A2_s'))} A2/s, "
            f"Gamma a2/4 = {_g(v.get('D_theory_A2_s'))} A2/s, ratio {_g(v.get('ratio'), '.4f')}")


def format_accept(result):
    v = result.get("values", {})
    return f"accept: {len(result.get('checks', []))} checks, {_g(v.get('total_seconds'), '.0f')} s"


for _name, _prep, _fmt in (("diffusion", prepare_diffusion, format_diffusion),
                           ("diffusion-fit", prepare_fit, format_fit),
                           ("phasefield", prepare_worker, format_phasefield),
                           ("ising", prepare_worker, format_ising),
                           ("kmc", prepare_worker, format_kmc),
                           ("accept", prepare_worker, format_accept)):
    KIT.register(simrun.Calculation(_name, _prep, collect_summary, format=_fmt))


# ── command handlers ────────────────────────────────────────────────────────

class UsageError(simrun.SimrunError):
    pass


def _run(name, params, args):
    return simrun.result_exit_code(simrun.run_calculation(KIT, name, params, args))


def cmd_diffusion(args):
    try:
        mx.parse_expr(args.D)
        T = mx.parse_time(args.time)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    if args.nx < 3:
        raise UsageError("--nx must be at least 3")
    if args.length <= 0:
        raise UsageError("--length must be positive")
    if args.dt is not None and args.r is not None:
        raise UsageError("give --dt or --r, not both")
    if (args.dt is not None and not args.dt > 0) or (args.r is not None and not args.r > 0):
        raise UsageError("--dt and --r must be positive")
    if args.frames < 1:
        raise UsageError("--frames must be at least 1")
    film_until = None
    if args.film_until is not None:
        try:
            film_until = mx.parse_time(args.film_until)
        except ValueError as exc:
            raise UsageError(f"--film-until: {exc}") from None
        if not 0 < film_until <= T:
            raise UsageError(f"--film-until must be above 0 and at most --time ({T:g} s)")
    if not (math.isfinite(args.c_left) and math.isfinite(args.c_right)):
        raise UsageError("--c-left and --c-right must be finite numbers")
    if args.slab_width is not None and not 0 < args.slab_width < args.length:
        raise UsageError("--slab-width must be between 0 and --length")
    c_values = [args.c_left, args.c_right]
    if args.init not in ("step", "slab"):
        path = Path(args.init).expanduser()
        if not path.is_file():
            raise UsageError(f"--init: {args.init} is neither step, slab nor a file")
        try:
            rows, sep, decimal = mx.read_numeric_table(path)
        except mx.TableError as exc:
            print(f"error: --init: {exc}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as exc:
            raise UsageError(f"--init: {exc}") from None
        print(mx.table_format_line(path.name, sep, decimal), file=sys.stderr)
        width = min(len(r) for r in rows)
        if width == 1 and len(rows) != args.nx:
            raise UsageError(f"--init: {path.name} has one column with {len(rows)} values; "
                             f"it needs one c per grid point (--nx {args.nx}) or two columns x, c")
        if width >= 2 and len(rows) < 2:
            raise UsageError(f"--init: {path.name} needs at least two rows x, c")
        c_values = [r[0 if width == 1 else 1] for r in rows]
    try:
        d_min, d_max = mx.d_range(args.D, min(c_values), max(c_values))
    except ValueError as exc:
        raise UsageError(f"--D: {exc}") from None
    dx = args.length / (args.nx - 1)
    dt = args.dt if args.dt is not None else (args.r or 0.4) * dx * dx / d_max
    n_steps = T / dt
    if not math.isfinite(n_steps) or n_steps > MAX_DIFFUSION_STEPS:
        raise UsageError(f"T/dt = {n_steps:.3g} time steps; at most {MAX_DIFFUSION_STEPS:.0e}. "
                         f"Use a larger --dt or --r, or a shorter --time")
    params = {"length": args.length, "nx": args.nx, "time": T, "D": args.D, "scheme": args.scheme,
              "dt": args.dt, "r": args.r, "bc": args.bc, "c_left": args.c_left,
              "c_right": args.c_right, "frames": args.frames, "slab_width": args.slab_width,
              "film_until": film_until, "lang": args.lang}
    if args.init in ("step", "slab"):
        params["init"] = args.init
    else:
        params["init"] = "file"
        params["init_path"] = str(path.resolve())
    return _run("diffusion", params, args)


def cmd_fit(args):
    data = Path(args.data).expanduser()
    if not data.is_file():
        raise UsageError(f"{args.data}: no such file")
    try:
        with open(data, "rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise UsageError(f"{args.data}: cannot be read ({exc.strerror})") from None
    for opt in ("x_col", "c_col", "t_col", "w_col", "T_col", "D_col"):
        if getattr(args, opt) is not None:           # the worker ignores spaces around header names
            setattr(args, opt, getattr(args, opt).strip())
            if not getattr(args, opt):
                raise UsageError(f"--{opt.replace('_', '-')} is empty; give the name of a column")
    try:
        times = [mx.parse_time(t) for t in (args.time or [])]
        temps = [mx.parse_temperature(t) for t in (args.temperature or [])]
        if args.to_atpct:
            mx.parse_pair(args.to_atpct)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    if args.method in ("erf", "matano") and not times:
        raise UsageError(f"--method {args.method} needs --time (the anneal time, e.g. 201h)")
    if args.method == "erf" and len(times) != 1:
        raise UsageError("--method erf takes one --time")
    if args.dx_cu is not None and not (math.isfinite(args.dx_cu) and 0 < args.dx_cu <= 1):
        raise UsageError(f"--dx-cu {args.dx_cu:g} is outside 0 to 1. It is a fraction (the mole-fraction "
                         f"difference), not percent: write 0.2 for 20 %")
    if args.unit_x not in mx.LENGTH_UNITS or (args.unit_w or "um") not in mx.LENGTH_UNITS:
        raise UsageError(f"length units: {', '.join(mx.LENGTH_UNITS)}")
    if not 0 <= args.smooth < 0.5:
        raise UsageError("--smooth is a fraction of the points, 0 to 0.5")
    if not mx.is_excel_file(data):                   # an XLSX sheet is read in the worker
        try:
            table = mx.read_table(data)
            plan = mx.plan_fit(args.method, table, {
                opt: getattr(args, opt) for opt in ("x_col", "c_col", "t_col", "w_col", "T_col",
                                                    "D_col", "unit_t", "unit_w")})
        except mx.TableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(mx.table_format_line(data.name, table.sep, plan.decimal), file=sys.stderr)
    params = {"method": args.method, "data_path": str(data.resolve()), "sheet": args.sheet,
              "x_col": args.x_col, "c_col": args.c_col, "unit_x": args.unit_x, "times_s": times,
              "temperatures_K": temps, "to_atpct": args.to_atpct, "smooth": args.smooth,
              "avg_range": args.avg_range, "dx_cu": args.dx_cu, "t_col": args.t_col,
              "w_col": args.w_col, "unit_t": args.unit_t, "unit_w": args.unit_w,
              "T_col": args.T_col, "D_col": args.D_col, "unit_T": args.unit_T}
    return _run("diffusion-fit", params, args)


def cmd_phasefield(args):
    if (args.n is not None and args.n < 8) or args.dt <= 0 or args.kappa <= 0:
        raise UsageError("--n must be at least 8; --dt and --kappa must be positive")
    if args.replicas is not None and not 1 <= args.replicas <= 16:
        raise UsageError("--replicas must be 1 to 16")
    if args.steps is not None and args.steps < 1:
        raise UsageError("--steps must be at least 1")
    if args.frames < 1:
        raise UsageError("--frames must be at least 1")
    if not (math.isfinite(args.c0) and math.isfinite(args.noise) and args.noise >= 0):
        raise UsageError("--c0 must be a finite number and --noise finite and >= 0")
    n = args.n or (256 if args.model == "ch" else 512)
    reps = args.replicas or (1 if args.model == "ch" else 4)
    need = phasefield_bytes(n, reps, args.frames)
    if need > MAX_RUN_BYTES:
        raise UsageError(f"n = {n}, {reps} replica(s), {args.frames} frames needs about "
                         f"{need / 1e9:.1f} GB; the limit is {MAX_RUN_BYTES / 1e9:.0f} GB. "
                         f"Use a smaller --n or fewer --frames")
    params = {"model": args.model, "n": n, "replicas": reps, "steps": args.steps, "dt": args.dt,
              "c0": args.c0, "noise": args.noise, "kappa": args.kappa, "seed": args.seed,
              "frames": args.frames, "lang": args.lang}
    return _run("phasefield", params, args)


def cmd_ising(args):
    try:
        temps = mx.parse_temperature_list(args.T)
        film_t = mx.parse_temperature_list(args.film_T) if args.film_T else None
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    for ft in film_t or []:
        if not any(abs(ft - T) <= 1e-6 for T in temps):
            raise UsageError(f"--film-T {ft:g} is not one of the --T values")
    if args.therm < 0:
        raise UsageError("--therm must be 0 or more")
    if args.frames < 1:
        raise UsageError("--frames must be at least 1")
    if args.film_every is not None and args.film_every < 1:
        raise UsageError("--film-every must be at least 1 sweep")
    if any(L < 4 or L % 2 for L in args.L):
        raise UsageError("--L must be even and at least 4 (checkerboard update)")
    if args.sweeps < N_BLOCKS_MIN:
        raise UsageError(f"--sweeps must be at least {N_BLOCKS_MIN} (errors come from 20 blocks)")
    n_snaps = (args.therm + args.sweeps) // args.film_every + 2 if args.film_every else args.frames + 2
    need = ising_bytes(max(args.L), len(temps), args.therm + args.sweeps, len(film_t or [1]), n_snaps)
    if need > MAX_RUN_BYTES:
        raise UsageError(f"L = {max(args.L)}, {len(temps)} temperatures, {args.sweeps} sweeps needs "
                         f"about {need / 1e9:.1f} GB; the limit is {MAX_RUN_BYTES / 1e9:.0f} GB")
    params = {"L": args.L, "T": temps, "sweeps": args.sweeps, "therm": args.therm, "seed": args.seed,
              "frames": args.frames, "film_every": args.film_every, "film_T": film_t,
              "start": args.start, "lang": args.lang}
    return _run("ising", params, args)


N_BLOCKS_MIN = 40


MAX_RUN_BYTES = 3e9            # common.md: each process below 3 GB
MAX_DIFFUSION_STEPS = 1e7


def phasefield_bytes(n, replicas, frames):
    """Rough peak memory of a phasefield run: about 100 B per grid point and replica for
    the field, its FFT and temporaries (measured: 810 MB for n 1024, 1 replica, 80 frames),
    plus the float32 snapshots, held twice while the film is stacked."""
    return 100.0 * n * n * replicas + 2 * 4.0 * n * n * frames + 2e8


def ising_bytes(L, n_temps, sweeps, n_films, frames):
    """Rough peak memory of an ising run: about 24 B per spin for the lattice and the
    update temporaries, 24 B per sweep and temperature for m, e and |M| of every sweep,
    float32 snapshots held twice."""
    return 24.0 * n_temps * L * L + 24.0 * sweeps * n_temps + 2 * 4.0 * L * L * frames * n_films + 2e8


def cmd_kmc(args):
    if args.walkers < 20 or args.jumps < 1:
        raise UsageError("--walkers must be at least 20 and --jumps at least 1")
    if args.walkers * args.jumps > 5e7:
        raise UsageError("walkers x jumps above 5e7 needs more than 3 GB of memory")
    if args.frames < 1:
        raise UsageError("--frames must be at least 1")
    if not (math.isfinite(args.a) and args.a > 0):
        raise UsageError("--a must be positive")
    if args.rate is not None:
        gamma = args.rate
        if not (math.isfinite(gamma) and gamma > 0):
            raise UsageError("--rate must be a positive number")
    else:
        if not (args.T > 0 and args.nu > 0 and math.isfinite(args.Eb) and math.isfinite(args.nu)):
            raise UsageError("--T and --nu must be positive and --Eb finite")
        gamma = args.nu * math.exp(-args.Eb / (K_B_EV * args.T))
        if not (math.isfinite(gamma) and gamma > 0):
            raise UsageError(f"Gamma = nu exp(-Eb/(k_B T)) = {gamma:g} 1/s; it must be finite and "
                             f"positive (check --Eb, --T, --nu)")
    params = {"walkers": args.walkers, "jumps": args.jumps, "Eb": args.Eb, "T": args.T, "nu": args.nu,
              "rate": args.rate, "a": args.a, "seed": args.seed, "frames": args.frames,
              "lang": args.lang}
    return _run("kmc", params, args)


K_B_EV = 8.617333262e-5  # eV/K, as in meso_kmc.py


ACCEPT_CASES = ("diffusion", "fit", "phasefield", "ising", "kmc")


def cmd_accept(args):
    names = list(args.names or [])
    if args.all or not names:
        names = list(ACCEPT_CASES)
    bad = [n for n in names if n not in ACCEPT_CASES]
    if bad:
        raise UsageError(f"unknown case(s) {bad}; known: {', '.join(ACCEPT_CASES)}")
    return _run("accept", {"cases": names}, args)


def cmd_doctor(args):
    ok = True
    probe = simrun.probe_engine(KIT, "meso-python")
    source = engine_source()
    if source == "none":
        ok = False
        print("meso-python: none found (MESO_KIT_PYTHON is not set and "
              f"{venv_dir()} does not exist)")
        print(f"  Run: {CMD} setup-venv")
    else:
        print(f"meso-python: {probe['cmd']} ({source}) -> {'ok' if probe['ok'] else 'FAILED'}")
        if not probe["ok"]:
            ok = False
            print(f"  {probe['output'].strip()[:300]}")
            if source == "venv":
                print(f"  Run: {CMD} setup-venv")
    space = simrun.free_space(KIT)
    print(f"runs:        {KIT.runs_root()} ({space['free_gb']:.1f} GB free"
          + (", below 30 GB" if space["warn"] else "") + ")")
    ok = ok and space["ok"]
    lecture = args.lecture_dir or os.environ.get("MESO_KIT_LECTURE_DIR")
    if lecture:
        print(f"lecture dir: {lecture} ({'present' if Path(lecture).expanduser().is_dir() else 'absent'})")
    data = args.data_file or os.environ.get("MESO_KIT_DATA_FILE")
    if data:
        print(f"data file:   {data} ({'present' if Path(data).expanduser().is_file() else 'absent'})")
    print(f"skill:       {_skill_status()} ({SKILL_FILE})")
    return 0 if ok else 1


def _run_command(argv):
    """Run a command with its output on the terminal; returns the exit code. Tests replace it."""
    import subprocess
    return subprocess.run(argv).returncode


def cmd_setup_venv(args):
    """Create the engine venv with the python that runs main.py and install the engine packages."""
    if not ENGINE_REQUIREMENTS.is_file():
        print(f"error: {ENGINE_REQUIREMENTS} is missing", file=sys.stderr)
        return 1
    venv = venv_dir()
    if venv_python().is_file():
        print(f"venv exists: {venv} (installing the engine packages again)")
    else:
        print(f"creating {venv} with {sys.executable}")
        venv.parent.mkdir(parents=True, exist_ok=True)
        code = _run_command([sys.executable, "-m", "venv", str(venv)])
        if code != 0 or not venv_python().is_file():
            print("error: python3 -m venv failed. On Debian or Ubuntu install the package "
                  "python3-venv first.", file=sys.stderr)
            return 1
    code = _run_command([str(venv_python()), "-m", "pip", "install", "-r", str(ENGINE_REQUIREMENTS)])
    if code != 0:
        print(f"error: pip install failed. After a fix, run {CMD} setup-venv again.", file=sys.stderr)
        return 1
    print(f"engine ready: {venv_python()}")
    print(f"check it with: {CMD} doctor")
    return 0


# ── skill and alias ─────────────────────────────────────────────────────────

def install_skill():
    content = _skill_text()
    if SKILL_FILE.is_file() and SKILL_FILE.read_text(encoding="utf-8") == content:
        print(f"Skill current: {SKILL_FILE}")
        return
    SKILL_DIR.mkdir(parents=True, exist_ok=True)
    SKILL_FILE.write_text(content, encoding="utf-8")
    print(f"Installed skill: {SKILL_FILE}")


def uninstall_skill():
    try:
        SKILL_FILE.unlink()
    except FileNotFoundError:
        pass
    try:
        SKILL_DIR.rmdir()
    except OSError:
        pass
    print(f"Removed skill: {SKILL_DIR}")


def tool_installer():
    try:
        from cli_tools_kit import ToolInstaller, ToolMetadata  # lazy: only --install/--remove need it
    except ImportError:
        print("cli-tools-kit is not importable by this interpreter. "
              "Run: pip install -r requirements.txt", file=sys.stderr)
        return None
    import dataclasses
    # skill_name is advertise-only; keep whatever fields this cli-tools-kit version knows.
    known = {f.name for f in dataclasses.fields(ToolMetadata)}
    meta = ToolMetadata(**{k: v for k, v in METADATA.items() if k in known})
    return ToolInstaller(script_path=str(SCRIPT_PATH), metadata=meta)


# ── parser ──────────────────────────────────────────────────────────────────

def _solver_parser(sub, name, help_text, description):
    p = sub.add_parser(name, help=help_text, description=description,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--json", action="store_true", help="print result.json")
    simrun.add_run_options(p, KIT)
    return p


def _add_lang(p):
    p.add_argument("--lang", choices=("en", "de"), default="en",
                   help="language of the film/ titles, notes, column labels and unit names "
                        "(default en; de for the German lecture)")


def build_parser():
    parser = argparse.ArgumentParser(prog="meso-kit", description=__doc__.split("\n\n")[0])
    parser.add_argument("--install", action="store_true", help="install the meso-kit alias and the skill")
    parser.add_argument("--remove", action="store_true", help="remove the alias and the skill")
    parser.add_argument("--install-skill", action="store_true", help="register the Claude Code skill")
    parser.add_argument("--uninstall-skill", action="store_true", help="remove the Claude Code skill")
    parser.add_argument("--print-skill", action="store_true", help="print the skill text; installs nothing")
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("doctor", help="check the engine python, disk space and optional input paths")
    p.add_argument("--lecture-dir", metavar="DIR",
                   help="optional: a folder with lecture scripts to report (env MESO_KIT_LECTURE_DIR)")
    p.add_argument("--data-file", metavar="FILE",
                   help="optional: a measured data file to report (env MESO_KIT_DATA_FILE)")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("setup-venv", help="create the engine venv and install numpy, scipy, "
                       "pandas, openpyxl, matplotlib into it")
    p.set_defaults(func=cmd_setup_venv)

    p = _solver_parser(sub, "diffusion", "1D diffusion, explicit/implicit/Crank-Nicolson "
                       "(also: diffusion fit DATA)",
                       "1D diffusion dc/dt = d/dx (D(c) dc/dx).\n" + LECTURE["diffusion"]
                       + "\nr = D*dt/dx^2; the explicit scheme is stable for r <= 0.5.\n"
                         "Fits of measured profiles: meso-kit diffusion fit DATA --method ...")
    p.add_argument("--length", type=float, default=1e-3, help="length of the bar in m (default 1e-3)")
    p.add_argument("--nx", type=int, default=401, help="grid points including both ends (default 401)")
    p.add_argument("--time", default="3600", help="total time T: seconds or 30min, 2h (default 3600)")
    p.add_argument("--D", default="1e-12",
                   help='D in m^2/s: a number or "expr:1e-13*exp(3*c)" (c, + - * / **, exp, log, sqrt)')
    p.add_argument("--scheme", choices=("explicit", "implicit", "cn"), default="cn",
                   help="explicit Euler, implicit Euler or Crank-Nicolson (default cn)")
    p.add_argument("--dt", type=float, help="time step in s")
    p.add_argument("--r", type=float, help="r = D_max dt/dx^2 sets dt (default 0.4)")
    p.add_argument("--bc", choices=("fixed", "noflux"), default="fixed",
                   help="fixed: ends keep their values; noflux: zero flux, mass conserved")
    p.add_argument("--init", default="step", help="step, slab or a CSV file (x in m, c); with ';' or a tab as separator the numbers may "
                   "have a decimal comma")
    p.add_argument("--c-left", type=float, default=1.0, help="c left of the step / inside the slab")
    p.add_argument("--c-right", type=float, default=0.0, help="c right of the step / outside the slab")
    p.add_argument("--slab-width", type=float, help="slab width in m (default length/5)")
    p.add_argument("--frames", type=int, default=200,
                   help="profiles in film/ (default 200; at most one per time step)")
    p.add_argument("--film-until", metavar="T",
                   help="film t = 0..T with --frames equally spaced frame times (rounded to whole "
                        "steps), for every scheme; seconds or 30s, 2min. Without it: the whole run, "
                        "or for an unstable explicit run steps 0 to 2 x the blow-up step")
    _add_lang(p)
    p.set_defaults(func=cmd_diffusion)

    p = _solver_parser(sub, "diffusion-fit", "fit measured profiles: run as `diffusion fit DATA`",
                       "Evaluate measured diffusion data (CSV or XLSX).\n" + LECTURE["fit"]
                       + "\nerf: D and x0 by least squares with a 95 % interval.\n"
                         "matano: Boltzmann-Matano; several sheets with --temperature also give Q.\n"
                         "layer: w^2 = k t; D = w^2/(24 dx_Cu t) (D = w^2 / (24 dx_Cu t)).\n"
                         "arrhenius: ln D against 1/T; Q in kJ/mol and D0 with standard errors.")
    p.add_argument("data", metavar="DATA", help="CSV or XLSX file (copied into inputs/ of the run folder; the original "
                        "path is kept in job.json). A CSV with ';' or a tab as separator may have decimal commas")
    p.add_argument("--method", required=True, choices=("erf", "matano", "layer", "arrhenius"),
                   help="erf fit, Boltzmann-Matano, parabolic layer growth or Arrhenius")
    p.add_argument("--sheet", nargs="+", help="XLSX sheet name(s), or `all` (default: the first sheet)")
    p.add_argument("--x-col", help="position column (default: the column named pos, position, x, x_um, distance, depth, ...; else the first number column)")
    p.add_argument("--c-col", help="concentration column (default: next numeric column)")
    p.add_argument("--unit-x", default="m", help="unit of the position column: m, mm, um (default m)")
    p.add_argument("--time", nargs="+", help="anneal time per sheet: 201h, 30min, seconds")
    p.add_argument("--temperature", nargs="+", help="anneal temperature per sheet: 1100C or 1373K")
    p.add_argument("--to-atpct", metavar="BASE,SOLUTE",
                   help="convert the c column from wt%% SOLUTE (balance BASE) to at%% first, e.g. Co,Al")
    p.add_argument("--smooth", type=float, default=0.05,
                   help="Savitzky-Golay window as a fraction of the points (default 0.05)")
    p.add_argument("--avg-range", type=float, nargs=2, metavar=("LO", "HI"),
                   help="c range (units of the c column) for the mean D (default 10-90 %% of the step)")
    p.add_argument("--dx-cu", type=float, help="layer: mole-fraction difference dx_Cu in D = w^2 / (24 dx_Cu t), "
                   "a fraction from 0 to 1 (0.2, not 20)")
    p.add_argument("--t-col", help="layer: time column (default: the column named time, t, zeit, ...)")
    p.add_argument("--w-col", help="layer: layer thickness column (default: the column named width, thickness, "
                   "w, layer, dicke, breite, ...)")
    p.add_argument("--unit-t", choices=("s", "min", "h", "d"),
                   help="layer: unit of the time column (default s, SECONDS: a table in minutes without "
                        "--unit-t gives a k 60 times too large)")
    p.add_argument("--unit-w", help="layer: unit of the thickness column: m, mm, um, nm (default um)")
    p.add_argument("--T-col", help="arrhenius: temperature column")
    p.add_argument("--D-col", help="arrhenius: D column (m^2/s)")
    p.add_argument("--unit-T", default="K", choices=("K", "C"), help="arrhenius: temperature unit")
    p.set_defaults(func=cmd_fit)

    p = _solver_parser(sub, "phasefield", "Cahn-Hilliard or Allen-Cahn, spectral, periodic",
                       "Phase field with f = (c^2-1)^2/4: Cahn-Hilliard (conserved, L ~ t^1/3) or\n"
                       "Allen-Cahn (not conserved, L ~ t^1/2), in Fourier space: ch semi-implicit with a\n"
                       "stabilisation term, ac by Strang splitting (exact reaction and diffusion).\n"
                       + LECTURE["phasefield"])
    p.add_argument("--model", choices=("ch", "ac"), default="ch", help="ch or ac (default ch)")
    p.add_argument("--n", type=int, help="grid n x n (default 256 for ch, 512 for ac)")
    p.add_argument("--replicas", type=int,
                   help="independent starts run together; the exponent is fitted to their mean L "
                        "(default 1 for ch, 4 for ac)")
    p.add_argument("--steps", type=int, help="time steps (default: t = 1e4 for ch, 2000 for ac)")
    p.add_argument("--dt", type=float, default=1.0, help="time step (default 1)")
    p.add_argument("--c0", type=float, default=0.0, help="mean concentration (default 0)")
    p.add_argument("--noise", type=float, default=0.05, help="initial noise amplitude (default 0.05)")
    p.add_argument("--kappa", type=float, default=1.0, help="gradient coefficient (default 1)")
    p.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    p.add_argument("--frames", type=int, default=120, help="snapshots in film/, log-spaced (default 120)")
    _add_lang(p)
    p.set_defaults(func=cmd_phasefield)

    p = _solver_parser(sub, "ising", "2D Ising model, Metropolis, checkerboard",
                       "2D Ising model, J = k_B = 1, Metropolis with the checkerboard update; all\n"
                       "temperatures of one size run as one array.\n" + LECTURE["ising"])
    p.add_argument("--L", type=int, nargs="+", default=[50], help="lattice size(s) (default 50)")
    p.add_argument("--T", nargs="+", default=["2.0", "2.27", "2.6"],
                   help="temperatures, or start:stop:step (default 2.0 2.27 2.6)")
    p.add_argument("--sweeps", type=int, default=4000, help="measured sweeps (default 4000)")
    p.add_argument("--therm", type=int, default=500, help="thermalisation sweeps (default 500)")
    p.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    p.add_argument("--start", choices=("cold", "hot"), default="cold",
                   help="cold: all spins up (default); hot: random spins")
    p.add_argument("--frames", type=int, default=200,
                   help="snapshots per film, evenly spaced over all sweeps (default 200)")
    p.add_argument("--film-every", type=int, metavar="N",
                   help="one snapshot every N sweeps (overrides --frames); the last sweep is always filmed")
    p.add_argument("--film-T", nargs="+", help="temperature(s) to film (default: the first; first L only)")
    _add_lang(p)
    p.set_defaults(func=cmd_ising)

    p = _solver_parser(sub, "kmc", "kinetic Monte Carlo of vacancies on a square lattice",
                       "Vacancy random walk by kinetic Monte Carlo (residence-time algorithm).\n"
                       "Gamma is the total jump rate, D = Gamma a^2/4 in 2D.\n" + LECTURE["kmc"])
    p.add_argument("--walkers", type=int, default=10000, help="independent vacancies (default 10000)")
    p.add_argument("--jumps", type=int, default=100, help="jumps per walker (default 100)")
    p.add_argument("--Eb", type=float, default=0.5, help="barrier in eV (default 0.5)")
    p.add_argument("--T", type=float, default=800.0, help="temperature in K (default 800)")
    p.add_argument("--nu", type=float, default=1e13, help="attempt frequency in 1/s (default 1e13)")
    p.add_argument("--rate", type=float, help="total jump rate Gamma in 1/s (overrides Eb, T, nu)")
    p.add_argument("--a", type=float, default=1.0, help="jump length in Å (default 1)")
    p.add_argument("--seed", type=int, default=1, help="random seed (default 1)")
    p.add_argument("--frames", type=int, default=100, help="density maps in film/ (default 100)")
    _add_lang(p)
    p.set_defaults(func=cmd_kmc)

    p = _solver_parser(sub, "accept", "full-size check cases of all solvers in one run",
                       "Runs the full-size checks: diffusion (erf, unstable explicit, mass), fit\n"
                       "(synthetic erf and Matano), phasefield (ch n 256 to 1e4; ac n 512 x 4 to 2000),\n"
                       "ising (L = 64 against Onsager, Binder crossing 16/32), kmc (1e4 x 100).")
    p.add_argument("names", nargs="*", metavar="NAME", help=f"cases: {', '.join(ACCEPT_CASES)}")
    p.add_argument("--all", action="store_true", help="all cases (default)")
    p.set_defaults(func=cmd_accept)

    simrun.add_run_commands(KIT, sub)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 2 and argv[0] == "diffusion" and argv[1] == "fit":
        argv = ["diffusion-fit"] + argv[2:]
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.print_skill:
        sys.stdout.write(_skill_text())
        return 0
    if args.install:
        installer = tool_installer()
        if installer is None:
            return 1
        installer.install()
        install_skill()
        return 0
    if args.remove:
        installer = tool_installer()
        if installer is None:
            return 1
        installer.remove()
        uninstall_skill()
        return 0
    if args.install_skill:
        install_skill()
        return 0
    if args.uninstall_skill:
        uninstall_skill()
        return 0
    if not args.command:
        parser.print_help()
        return 0
    return simrun.dispatch(args)


if __name__ == "__main__":
    sys.exit(main())
