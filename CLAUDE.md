# meso_kit

`meso-kit` (alias = skill name) holds small solvers for a materials simulation lecture and
for diffusion lab experiments: 1D diffusion with fits of measured profiles, Cahn-Hilliard
and Allen-Cahn phase field, the 2D Ising model and kinetic Monte Carlo of vacancies. Each
solver checks itself against a known result and writes a `film/` folder that simfilm turns
into a video. The command list is the skill text: `python3 main.py --print-skill`.

## What a new host needs

- `pip install -r requirements.txt` (cli-tools-kit, for `--install` only), then
  `python3 main.py --install` (alias and skill), then `meso-kit setup-venv`.
- The engine `meso-python` runs the solvers. Order: the variable `MESO_KIT_PYTHON`, else the
  tool-owned venv `~/.local/share/meso-kit/venv` (`bin/python`), else an error that names
  `meso-kit setup-venv`. `setup-venv` creates the venv with the python that runs `main.py`
  and installs `requirements-engine.txt` (numpy, scipy, pandas, openpyxl, matplotlib, lower
  bounds are the tested versions). It can be run again to update the packages.
- `main.py doctor` names the engine it found, checks free disk and the skill. Two optional
  inputs are reported only when given: `--lecture-dir DIR` (or `MESO_KIT_LECTURE_DIR`) and
  `--data-file FILE` (or `MESO_KIT_DATA_FILE`). Neither has a default path.
- `main.py --install` adds the alias and the skill. `--print-skill` prints the skill only.
  The skill shows commands as the alias, never an interpreter path.

## Layout

The folder loads as the package `meso_kit` (no `__init__.py`, `simrun.load_package`).
`main.py` and `meso_expr.py` are stdlib only; every other module runs under the engine.

| File | Content |
|---|---|
| `main.py` | advertise guard, skill text, parser, engine resolution, `setup-venv`, one simrun Calculation per solver, `doctor` |
| `simrun.py` | byte-identical copy of the simrun template of the kit family; never edit it here |
| `worker.py` | runs in the run folder: dispatches on `job["calculation"]`, writes `summary.json` |
| `meso_common.py` | check records, `write_film` (film/ contract), atomic CSV/npy writers |
| `meso_expr.py` | whitelist evaluator for `--D "expr:..."` (AST walk, never `eval`); time/temperature units |
| `meso_diffusion.py` | 1D solver, theta scheme (explicit 0, cn 1/2, implicit 1), erf reference |
| `meso_fit.py` | erf, Boltzmann-Matano, layer growth, Arrhenius; synthetic check profiles |
| `meso_phasefield.py` | spectral ch/ac, energy, interface length, replicas |
| `meso_ising.py` | checkerboard Metropolis on (nT, L, L), block errors, Onsager values, Binder crossing |
| `meso_kmc.py` | residence-time walk of independent vacancies, MSD fit |
| `meso_accept.py` | the full-size checks in one run, one `cases/<name>.json` per case (resume skips them) |

## Contracts

- Run folders `~/meso-kit/runs/<name>-N/` (`MESO_KIT_RUNS`). `result.json` carries `values`,
  `outputs` (`film_dir` = `film`, ising also `film_dir_T2.60` ...) and `checks`.
  `collect` and every solver command exit 3 on a failed check.
- `film/` after the film contract (the document `docs/film.md` in the simrun repository): diffusion kind `profile` (with `reference.npy` = erf
  solution for constant D and step/slab start); phasefield, ising, kmc kind `field`
  (float32 (K, H, W)); `curves.csv` with `t` first, the sync column in it too, empty cells
  for values not computed. `meta.json` has titles, notes, column labels and unit names in English or German (`--lang en|de` on every solver command, default `en`, stored as `lang`) and `curve_default`
  (diffusion `max_abs_c`, phasefield `L_film`, ising `absM`, kmc `MSD_A2`). phasefield
  snapshots are log-spaced, `sync_default` `log10_t` (empty at t = 0), `unit_t` `time units` (`Zeiteinheiten` in German);
  film, `L_film`, `mean_abs_c` show replica 0 (seed `--seed`); `L`, `mean_c` are replica means;
  result.json has `L_end_over_n` (final L / n, no check). Every unit reads after "in":
  phasefield `unit_xy` and L columns `lattice spacings`, ising `unit_xy` `lattice sites` (German: `Gitterabständen`, `Gitterplätzen`). ising:
  `field_values` [-1, 1], |M| after every sweep from sweep 0, a snapshot every
  `--film-every` sweeps plus the last; further `--film-T` in `film_T2.27/` ...
- Diffusion notation follows plain explicit/implicit Euler lecture scripts:
  `r = D dt/dx^2`, `Nt = int(T/dt) + 1` (with a 1e-9 guard so that 0.3/0.1
  gives 4 points), D at half points `D((c_i + c_i+1)/2)`, implicit steps take D from the
  previous step. The explicit scheme never aborts. `first_nonmonotone_step` is the first
  step at which a monotone start is no longer monotone (null for a start that is not),
  `first_overshoot_step` the first step with c outside the start's range by more than
  1e-3 of it, `blow_up_step` the first with max|c| > 2 (each with `_t`). Above |c| = 1e30 the profile is frozen (`frozen_step`): no
  values after it (null in result.json, empty in curves.csv), the film ends there.
- Diffusion `noflux` uses the mirrored half cell; mass is the trapezoid integral.
- The reference for constant D (step or slab start) is the erf solution with mirror
  images for the chosen boundary (`fixed`: odd images around the linear steady state;
  `noflux`: even images), exact on the finite bar for any run time. `cn` must stay
  within 1e-3 of it. `--film-until T` films 0..T at equally spaced frame times rounded to
  whole steps (same times for every scheme at the same dt); `film_end_t` and the film
  note give the last frame's time. Without it an unstable
  explicit run (r > 0.5) films steps 0 to 2 x the blow-up step.

## Decisions and measured numbers

- Allen-Cahn time step. The stabilised semi-implicit step (A = 2, used for ch) slows
  Allen-Cahn by 1 + A dt: a disk shrank at 0.3 of the sharp-interface rate
  R² = R0² − 2κt at dt = 1 (0.81 at dt = 0.1). ac therefore uses Strang splitting (exact
  reaction c e^h / sqrt(1 + c²(e^2h − 1)), exact diffusion), which gives the rate within 1 %
  at dt = 1 and keeps the energy monotone. ch keeps the stabilised step (unconditionally
  energy stable). At dt = 1 its L(t) is within about 7 % of a dt = 0.1 run for
  t >= 100 (n 128, seeds 1 and 2: −6 % at t = 100, −2 to +6 % at t = 1000; the
  seed-to-seed scatter at t = 1000 is of the same size), so CH and AC share one t axis.
- Allen-Cahn exponent. With correct kinetics one 256² run reaches the box size before
  t = 2000 (a replica can end in one phase) and single runs scatter from 0.24 to 0.62 over
  t = 50..2000. Default ac: n = 512, 4 replicas (seeds S..S+3) in one (4, n, n) array, the
  exponent fitted to the replica mean of L. Measured ensemble exponents: 0.485 (seeds 1-4),
  0.501 (11-14), 0.465 (12-15). Run time about 100 s with `--np 4` (indicative).
- ch default (n 256, t to 1e4, one run): exponent 0.325, mass drift 2e-17, 48 s. Video
  recipe: both models at n 512 (ch 0.361, 116 s; ac at n 256 failed one seed in three).
- L(t) = `2 n² / (opposite-sign neighbour pairs)`, the period (stripes of width w give
  2w). `L_sk` (structure-factor moment) is not fitted: slope about 0.25 for ch.
- Ising tolerances are max(brief value, 3 block errors). The Binder crossing uses a
  weighted quadratic fit of U4(32) − U4(16) over T = 2.19..2.35 (a straight line gave 2.25).
- kmc: Γ is the total jump rate, D = Γa²/4 from <R²>(t) = 4Dt over common times up to
  0.75 · jumps / Γ, error from 20 walker groups.
- Measured data files: every input is staged into `inputs/` under a fixed name
  (`data.xlsx`, `init_profile.csv`), never into the kit; job.json keeps the original path
  (`params.source_path`) and the sha256. A Co-Al diffusion couple (three sheets, anneals at
  1100, 1200 and 1300 C) was the test case: Matano per sheet, mean D over 0.5-2.5 wt% Al,
  Arrhenius Q = 315 ± 12 kJ/mol, D0 = 4.8e-3 m²/s. Those data barely depend on c, so they
  test Arrhenius only; D(c) is tested synthetically.

## Limits

- Local runs only (no `--host`). `--np` sets the FFT threads (phasefield, accept).
- main.py checks every input before a run folder exists: D(c) finite and positive on the
  c range of the start, T/dt at most 1e7 steps, frames >= 1, therm >= 0, Gamma > 0,
  `--film-T` one of the `--T` values, an estimated peak memory below 3 GB for phasefield
  (field, FFT and snapshots) and ising (lattice, series, snapshots); kmc refuses
  walkers x jumps above 5e7. `expr:` allows `**` only with a number exponent |p| <= 100
  and computes in floats. Bad data files end the worker with one `error:` line, exit 2.
- Text tables (`diffusion fit` CSV, `--init` file): one reading for all of them.
  `meso_expr.cell_kind` is the one test for a cell (`MISSING_MARKS` is the one list of missing
  marks: what pandas reads plus `n.d.`, `n.v.`, `nd`, `-`, `--`, in any case, spaces ignored).
  `read_table` gives a `Table` (CSV) and `Table.from_frame` makes one from an XLSX sheet, so
  both go through the same code. `plan_fit(method, table, options)` chooses the columns, checks
  the decimal sign, thousands and the layer units of the columns that are used, and returns a
  `Plan`; `main.py` calls it before a run folder exists (CSV) and refuses with exit 2
  (`TableError`), the worker calls it again for the XLSX table (a refusal there is a failed run, exit 1) and
  reads the cells with `read_number`. The decimal sign comes with `;` and tab. Do not add a
  second test for a number or a second list of marks; change `cell_kind`.
  `--init` (`read_numeric_table`) takes separator and decimal sign from its lines of numbers
  only; after its first row of numbers a line that is neither empty, a row of separators
  (`;;`), a `#` comment nor a row of numbers is refused.
  The fits ignore spaces around header names; two names that differ only in those spaces are
  refused (`check_header_names`), empty header cells and names written exactly alike are not;
  only an option (`--x-col`, `--c-col`, `--t-col`, ...) that names a doubled name is refused.
  Each column choice keeps what the fits did before (the origin rule) and refuses only where
  the old choice would be wrong: a temperature, a power or a root, text, one column twice, a
  unit that contradicts the option. When a column is guessed, `pick_column` takes the first number
  column and never passes over an unclear one: numbers and text in it, or `numeric` but not
  `Table.plain` (kit marks, thousands numbers, decimal commas among decimal points) with a plain
  column behind it, stop the fit with the option that chooses. In a table written with decimal
  commas throughout (`Table.german`) those cells are plain, so it gives the columns of the same
  table with points. Do not let `numeric` alone decide a guess. The CSV header as written goes to
  the worker in `df.attrs["raw"]`, for XLSX it is read from the first row, so a column called
  `c.1` next to `c` is not a doubled name.
- `diffusion fit --method layer`: time and width columns are found by whole words in the name
  (`meso_expr.choose_layer_columns`, with units in the name checked against `--unit-t` and
  `--unit-w`, default s and um; a `t` with a temperature unit after it, `T_C`, `T (K)` or `T_anneal (°C)`,
  is a temperature, not the time (not when the unit follows a number: `t at 500 C`):
  `is_temperature_name`; a column given with `--t-col` or
  `--w-col` is refused only for a cell that is neither a number nor a missing mark (`cell_kind`,
  the worker reads it the same way with `read_number`); a unit in the name that the kit does not know, such as `thickness_cm`,
  `time (ms)` or `t [weeks]`, stops the fit with exit 2 also when `--unit-t` or `--unit-w` is
  given: `unknown_unit` counts a unit only in brackets or as its own word after the quantity
  word, and `in`, `us`, `mo`, `y` only in brackets (`us` also as the last word after the
  quantity word); a unit in brackets wins over a sample label such as `S1`, a name in doubt
  keeps the old reading; the message quotes the unit as written); an unclear table stops with exit 2 before a run folder exists (CSV only: an XLSX table is read in
  the worker, so the same message comes from a failed run, exit 1). Without a name that fits,
  the time is the first column with a `t` in its name and the width the first number column
  after it, as the fits did before (`choose_layer_columns`).
  `fit_layer` also gives the log-log exponent with its 95 % interval (t distribution); the
  `exponent` check warns when 0.5 is outside it. `--dx-cu` must be in (0, 1].
- Out of scope: potts, ferro, sorption, Kirkendall/Darken, nanoindentation, remote hosts.

## Tests

```bash
python3 -m pytest -q -p no:cacheprovider
MESO_KIT_SLOW=1 python3 -m pytest -q -p no:cacheprovider
```

The default suite (about 45 s, offline, no venv needed: the tests use the python that runs
them as engine) runs small cases of every check, the expression evaluator, the engine
resolution and `setup-venv` with fakes, and the film/ contract per solver through the CLI.
Two optional tests compare with lecture scripts `fwd_euler.py` and `bwd_euler.py` in the
folder `MESO_KIT_LECTURE_DIR`. They are skipped without it. The slow suite runs
`accept --all` and a three-sheet Co-Al fit on the workbook `MESO_KIT_DATA_FILE` (skipped
without it).
