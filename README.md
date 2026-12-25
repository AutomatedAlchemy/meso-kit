# meso-kit

Small solvers for a materials simulation lecture and for diffusion lab experiments:

- `diffusion`: 1D diffusion with explicit, implicit or Crank-Nicolson steps
- `diffusion fit DATA`: fits of measured profiles (erf, Boltzmann-Matano, layer growth, Arrhenius)
- `phasefield`: Cahn-Hilliard and Allen-Cahn, spectral
- `ising`: 2D Ising model, checkerboard Metropolis
- `kmc`: kinetic Monte Carlo of vacancies

Each solver checks itself against a known result (erf solution, Onsager magnetisation,
coarsening exponents, `D = Γa²/4`) and writes a `film/` folder (a `frames.csv` plus PNG or
`.npy` frames) that simfilm-kit can render as a video. The folder layout is in
[docs/film.md](docs/film.md).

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

## Example

[![Explicit against implicit Euler, Cahn-Hilliard against Allen-Cahn, the Ising model at three temperatures. Click for the full video.](docs/readme_demo.gif)](docs/readme_demo.mp4)

The picture has three parts. The explicit Euler scheme at r = 0.6 zigzags and blows up while
implicit Euler stays smooth. Cahn-Hilliard and Allen-Cahn coarsen with growth slopes 1/3 and
1/2. The 2D Ising model runs at T = 2.0, 2.27 and 2.6 (the critical temperature is 2.269).

The commands for these runs (about 2 minutes in all):

```bash
meso-kit diffusion --scheme explicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name expl-video
meso-kit diffusion --scheme implicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name impl-video
meso-kit phasefield --model ch --n 256 --np 4 --name ch-video
meso-kit phasefield --model ac --n 256 --np 4 --name ac-video
meso-kit ising --L 50 --T 2.0 2.27 2.6 --film-T 2.0 2.27 2.6 --start hot --sweeps 600 --therm 100 --film-every 5 --name ising-video
```

Each run prints its values and checks and writes `result.json` and a `film/` folder to
`~/meso-kit/runs/<name>-1/`. Film titles, notes and unit names are English. `--lang de` writes
them in German.

The two diffusion runs end with `checks: warn`. This is expected. Explicit Euler is unstable
above r = 0.5, and implicit Euler is first order in time and misses the exact solution by
1.1e-3 at this time step.

How these runs become the video above: [docs/demo-video.md](docs/demo-video.md).

### With other kits

![Two phase field runs of meso-kit joined by simfilm-kit in one film with a shared clock](docs/readme_chain.png)

simfilm-kit reads the film folders of both runs and shows them at the same time t. In
Cahn-Hilliard the amount of each phase is conserved, in Allen-Cahn it is not. At t = 140 the
Allen-Cahn domains are larger.

```bash
export MESO_KIT_RUNS=./runs
meso-kit phasefield --model ch --n 256 --np 2 --name ch                                 # 38 s
meso-kit phasefield --model ac --n 256 --np 2 --name ac                                 # 26 s
simfilm-kit render docs/readme_chain_board.json -o coarsening.mp4                       # 37 s
ffmpeg -ss 3.2 -i coarsening.mp4 -frames:v 1 frame.png
python examples/render_readme_chain.py ./runs/ch-1 ./runs/ac-1 frame.png --out docs   # needs numpy, matplotlib and ffmpeg
```

`simfilm-kit new meso-kit:ch-1 meso-kit:ac-1 -o board.json --lang en` writes a first board. The one
in [docs/readme_chain_board.json](docs/readme_chain_board.json) has larger panels.

## Install

```bash
git clone https://github.com/AutomatedAlchemy/meso-kit.git ~/meso-kit && cd ~/meso-kit
pip install -r requirements.txt      # cli-tools-kit, for --install only
python3 main.py setup-venv           # engine venv with numpy, scipy, pandas, openpyxl, matplotlib
python3 main.py --install            # bash alias `meso-kit` + Claude Code skill
source ~/.bashrc
meso-kit doctor
```

If pip refuses with "externally-managed-environment", skip the `pip install` line and
`--install`, and run `python3 main.py` instead of the alias, or use a Python environment of
your own for both.

`main.py` itself uses the standard library only. The solvers run in an engine python
(Python 3.11 or newer): the one in `MESO_KIT_PYTHON`, else the venv
`~/.local/share/meso-kit/venv` that `setup-venv` creates from `requirements-engine.txt`.
Runs go to `~/meso-kit/runs/` (`MESO_KIT_RUNS`).

## Commands

| Command | What it does |
|---|---|
| `diffusion` | 1D diffusion, `--scheme explicit\|implicit\|cn` |
| `diffusion fit DATA --method erf\|matano\|layer\|arrhenius` | fits of measured profiles |
| `phasefield --model ch\|ac` | Cahn-Hilliard or Allen-Cahn |
| `ising` | 2D Ising model |
| `kmc` | kinetic Monte Carlo of vacancies |
| `accept` | full-size checks of all solvers |
| `doctor`, `setup-venv` | engine python, disk; creates the engine venv |
| `runs`, `status`, `wait`, `cancel`, `resume`, `collect` | run handling |

Options are in `meso-kit <command> --help`. `meso-kit --print-skill` prints the full command
list. Without the alias, run `python3 main.py` instead of `meso-kit`.

## Tables of your own

`diffusion fit DATA` reads XLSX or CSV. `diffusion --init FILE` reads a CSV of x and c. A CSV
may use `,`, `;` or a tab as separator. With `;` or a tab the numbers may have a decimal
comma, as German Excel writes them. A byte order mark and Windows line ends are accepted.
Each run prints one line on stderr that names the separator and the decimal sign it found.
The numbers are the same as from the same table written with points.
`examples/profile_de.csv` is a small synthetic example:

```bash
meso-kit diffusion fit examples/profile_de.csv --method erf --time 1h --unit-x um
```

The kit refuses a CSV that it cannot read without guessing, with a message that names the
column and the first cell, and exit code 2, before a run folder exists. It looks at the columns
the fit uses, not at the others:

- a comma as separator and as decimal sign (a comma-separated table with `"0,5"` in quotes),
- decimal commas mixed with decimal points,
- thousands separators (`1.234,5`, `1.234.567`, `1 234`),
- a column of whole numbers of three digits with cells such as `1.000` among them (with `;`
  or a tab as separator). It may mean 1000 or 1.0. Write 1000,
- two header names that differ only in the spaces around them (`time` and ` time`). The fits
  ignore those spaces, also in `--t-col` and the like. Empty header cells (`x;c;;`) and names
  that are written exactly alike are not refused, except when an option such as `--c-col` or
  `--w-col` names such a column (`time,width,width`): the kit cannot tell which of the two is
  meant, so rename one of them.

Write such a table again with `;` as separator, one decimal sign and no thousands separators.
A CSV with a decimal comma needs `;` or a tab as separator. In a `--init` file without `;` and
tab in its lines of numbers, a comma is a separator. Only lines of numbers count there: a header
or comment line with a `;` changes nothing. Lines before the first row of numbers (a header,
comments) are skipped, and so are empty lines, rows of empty cells (`;;`, `,,`) and lines that
start with `#`. Any other line after the first row (a quoted number, `n.v.`, `1'200`) is refused with exit 2 and its line number.

One list of missing marks holds in the check before the run, the fit and XLSX:
an empty cell, `NaN`, `NA`, `N/A`, `#N/A`, `<NA>`, `NULL`, `None` (in any case) and the kit's
own `n.d.`, `n.v.`, `nd`, `-` and `--`, with or without spaces around them. The point is left
out of the fit. `inf` is a number as before. Any other text in a column the fit uses (`<0,2`)
is refused with the column, the line and the cell. In a `--init` file a missing mark or `inf`
in a row after the first row of numbers (`1;n.d.`, `1,NaN`, `inf;0`) is refused with exit 2, like
`n.v.` above. A first line `sep=;`, as some Excel exports
write it, is read as the separator and not as data.

A column that a fit does not use is not looked at, so sample names or sample numbers such as
`1,5` or `1 200` there change nothing. When the kit has to guess a column (no name that
fits, no option), it takes the first number column, for the concentration, D or width the first
one after the position, temperature or time. It stops with exit 2 when that column is unclear
and names the option that chooses (`--c-col`, `--D-col` and so on):

- the column holds numbers and text (`<0.5`, `2 um`, also a sample name such as `1a`), also when
  another number column follows. Columns of dates and of names without a leading digit (`S1`) are
  passed over,
- it has a kit mark (`-`, `n.d.`), a thousands number or a decimal comma in a table with decimal
  points, and another number column without any of these follows (`x, c, no.` or `x, error, c`).

Version 0.1.0 passed over such columns without a word. The output names the columns it used, for
every method. A cell that is one group alone (`1.234`) is a decimal number, except in the
case of whole numbers above.

`diffusion fit` needs UTF-8 text and refuses other files. In Excel save as "CSV UTF-8". A
`--init` file that is not UTF-8 is read with the bytes that cannot be decoded replaced.
XLSX files are read by pandas. A cell of numbers stored as text (`'8.7'`) is read as a number,
and the same rules for missing marks, decimal commas and column choice apply as for a CSV. A
refusal for an XLSX table comes from the run (a failed run folder), not before it.

## Layer growth

`--method layer` fits the thickness w of a reaction layer against the anneal time t. This is a
synthetic table with the time in minutes and the thickness in micrometres:

```
time_min,thickness_um
4,21
9,29
16,41
25,49
36,61
```

```bash
meso-kit diffusion fit layer.csv --method layer --unit-t min --dx-cu 0.25
```

```
layer growth: k = 1.687e-12 +- 3.2e-14 m2/s, R2 = 0.9952, D = 2.812e-13 +- 5.3e-15 m2/s
columns: time = 'time_min' in min (--unit-t), width = 'thickness_um' in um (default)
exponent n of w ~ t^n (log-log fit, 5 points): 0.487 +- 0.02, 95 % interval 0.42 to 0.55 (the square-root law has n = 0.5)
```

Columns and units:

- The time column is the one whose name has the word `time`, `t`, `zeit`, `duration`, `dauer`, `glühzeit`, `auslagerungszeit` or
  `haltezeit`.
  The width column has `width`, `w`, `thickness`, `layer`, `dicke`, `breite` or `schichtdicke`.
  A unit in the name is allowed (`Zeit_min`, `Dicke (um)`). A letter that a digit follows right
  away (`t_S1`, `time D2`, `width M1`) is a sample label, not a unit, and a known unit alone in
  brackets wins over loose words (`time S1 (h)` is in hours). A `t` with a temperature unit
  after it (`T_C`, `T (K)`, `T_anneal (°C)`, `T_min (°C)`, `T_max [K]`) is a temperature, not the
  time; a name such as `t (h) at 500 C`, `t at 500 C` or `Time t (min) 900C` (a unit right
  after a number, or a bracket with a time unit) is still a time. Without such a name the kit
  reads the table as it always did: the first column with a `t` in its name (not a temperature,
  not text) is the time, and the first number column after it is the width. If that does not
  decide, it stops and names the columns it found. Choose them with
  `--t-col NAME --w-col NAME`. When a width has a name that fits, a column with a `t` in its
  name (`batch`, `Start`) is not taken as the time if another number column is left (`hours`,
  `min`): the fit stops and asks for `--t-col`. The words `Temperature`, `Temperatur` and
  `Temp` and a name whose only unit is `°C` or `K` (`Ofen [°C]`) are temperatures, not time
  or width. A name with a power
  or a root (`w^2`, `sqrt time`, `t^0.5`) is never taken as time or width. A row of units under
  the header makes the column text: the kit names the cell and asks you to remove the row. This
  also holds for a column given with `--t-col` or `--w-col`. A missing mark in it (see the list
  above) leaves the row out of the fit and is not text.
- The time unit is seconds unless you give `--unit-t s|min|h|d`. The width unit is micrometres
  unless you give `--unit-w m|mm|um|nm`. A table in minutes without `--unit-t min` gives a k that
  is 60 times too large. A column name with a unit that contradicts the option (`Zeit_min`
  without `--unit-t min`) stops the fit. Every fit prints the columns and units it used.
- A unit in the name of the time or width column that the kit does not know (`thickness_cm`,
  `time (ms)`, `width_pm`, `t [weeks]`; also inch, mil, Å, km, dm, fs to µs, months, years) stops
  the fit with exit 2 before a run folder exists. The message names the column and the unit as
  written in the name.
  Convert the column to `s|min|h|d` or `m|mm|um|nm`, or rename it without the unit. This holds
  also when `--unit-t` or `--unit-w` is given, because the two contradict each other. A unit
  counts only in brackets or as its own word after the quantity word. The words `in`, `us`,
  `mo` and `y` count in brackets only (`[in]`), and `us` also as the last word right after
  the quantity word (`time_us`). `pm`, `dm` and `km` count outside brackets only in lower case
  (`PM alloy` is not a unit). A unit in brackets counts also next to a sample label
  (`time S1 (ms)`), unless another bracket holds a unit the kit knows. A name that is in doubt
  (`min thickness`, `width in um`, `time (m)`, `time_S1_ms`, a unit before `time`) keeps the
  old reading: the default unit applies, or the known unit in the name.
- `--dx-cu` is a fraction from 0 to 1 (0.25, not 25).

What the fit assumes:

- The model is w^2 = k t, a line through the origin, fitted without weights. The long times
  have the largest w^2 and therefore dominate k.
- Growth is controlled by diffusion. There is no starting layer and no incubation time.
- Some papers write w^2 = 2 k t. Then their k is half of the k here.
- D = k / (24 dx) holds only for a couple that reacts as A2B, AB and AB2 with a linear
  concentration gradient in the layer, where dx is the mole-fraction difference you give with
  `--dx-cu`. For any other couple use k alone. The formula was taken from the lab
  instructions of the lecture this kit was written for. The factor 24 follows from a mass
  balance for an AB layer between A2B and AB2, with equal atomic volumes and no diffusion in the
  two neighbours. The composition steps at the two boundaries are 1/2 - 1/3 = 1/6 and
  2/3 - 1/2 = 1/6. The flux D dx/w moves each boundary at 6 D dx/w, so dw/dt = 12 D dx/w and
  w^2 = 24 D dx t. This neglects dx against 1/6.
- R2 shows how close the points are to the line w^2 = k t. It is no test of the square-root
  law. The test is the exponent n of a straight-line fit of ln w against ln t. The kit prints
  n with its standard error and a 95 % interval from the t distribution, and writes them into
  `result.json`. It warns when 0.5 lies outside the interval: the width does not follow the
  square root of time within its scatter, so k changes with the times you use. With fewer than
  three different times no exponent can be given. The interval is wide for few points. A row
  at time 0 or with width 0 counts for k but not for the exponent (it needs the logarithm);
  the output says how many rows it left out. A negative time, or a table without a time above 0,
  is refused.

## References

- Cahn-Hilliard model: J. W. Cahn, J. E. Hilliard, Free Energy of a Nonuniform System. I. Interfacial Free Energy, J. Chem. Phys. 28, 258-267 (1958): <https://doi.org/10.1063/1.1744102>.
- Allen-Cahn model: S. M. Allen, J. W. Cahn, A microscopic theory for antiphase boundary motion and its application to antiphase domain coarsening, Acta Metall. 27, 1085-1095 (1979): <https://doi.org/10.1016/0001-6160(79)90196-2>.
- Semi-implicit spectral time step of `phasefield --model ch`: L. Q. Chen, J. Shen, Applications of semi-implicit Fourier-spectral method to phase field equations, Comput. Phys. Commun. 108, 147-158 (1998): <https://doi.org/10.1016/S0010-4655(97)00115-X>.
- Metropolis steps of `ising`: N. Metropolis et al., Equation of State Calculations by Fast Computing Machines, J. Chem. Phys. 21, 1087-1092 (1953): <https://doi.org/10.1063/1.1699114>.
- Exact energy and critical temperature that the Ising runs are compared with: L. Onsager, Crystal Statistics. I. A Two-Dimensional Model with an Order-Disorder Transition, Phys. Rev. 65, 117-149 (1944): <https://doi.org/10.1103/PhysRev.65.117>.
- Exact spontaneous magnetisation: C. N. Yang, The Spontaneous Magnetization of a Two-Dimensional Ising Model, Phys. Rev. 85, 808-816 (1952): <https://doi.org/10.1103/PhysRev.85.808>.
- Binder cumulant: K. Binder, Finite size scaling analysis of Ising model block distribution functions, Z. Phys. B 43, 119-140 (1981): <https://doi.org/10.1007/BF01293604>.
- Residence-time algorithm of `kmc`: A. B. Bortz, M. H. Kalos, J. L. Lebowitz, A new algorithm for Monte Carlo simulation of Ising spin systems, J. Comput. Phys. 17, 10-18 (1975): <https://doi.org/10.1016/0021-9991(75)90060-1>.
- Correlation factor of a tracer on the square lattice, f = 1/(pi - 1) = 0.46694, named in the comment of `meso_kmc.py` (the vacancy walkers of `kmc` have none): J. L. Bocquet, Correlation factor for diffusion in cubic crystals with solute-vacancy interactions of arbitrary range, Philos. Mag. 94, 3603-3631 (2014): <https://doi.org/10.1080/14786435.2014.965768>. The paper gives the value as a known result of random walk theory.
- Boltzmann-Matano analysis of `diffusion fit`: W. Sprengel, M. Koiwa, The Decisive Contributions by L. Boltzmann and C. Matano to the Quantitative Analysis of Diffusion Phenomena, Diffusion Foundations 1, 49-57 (2014): <https://doi.org/10.4028/www.scientific.net/DF.1.49>. Original by L. Boltzmann, Zur Integration der Diffusionsgleichung bei variabeln Diffusionscoefficienten, Ann. Phys. 289, 959-964 (1894): <https://doi.org/10.1002/andp.18942891315>.

## Tests and licence

```bash
python3 -m pytest -q -p no:cacheprovider   # offline, no venv needed, about 45 s
```

`MESO_KIT_SLOW=1` in front of the command adds the full-size checks.

MIT.
