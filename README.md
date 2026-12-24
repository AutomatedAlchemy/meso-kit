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
column and the first cell, and exit code 2:

- a comma as separator and as decimal sign (a comma-separated table with `"0,5"` in quotes),
- decimal commas mixed with decimal points,
- thousands separators (`1.234,5`, `1.234.567`, `1 234`),
- a column of whole numbers of three digits with cells such as `1.000` among them (with `;`
  or a tab as separator). It may mean 1000 or 1.0. Write 1000.

Write such a table again with `;` as separator, one decimal sign and no thousands separators.
A CSV with a decimal comma needs `;` or a tab as separator. In a `--init` file without `;` and
tab in its lines of numbers, a comma is a separator. Only lines of numbers count there: a header
or comment line with a `;` changes nothing.

In a table for `diffusion fit` a column is checked when every cell in it is a number. A column
that has other text in it, such as sample names, is not checked. A column of sample numbers
such as `1,5` or `1 200` is checked, also when the fit does not use it. A cell that is one
group alone (`1.234`) is a decimal number, except in the case of whole numbers above.

`diffusion fit` needs UTF-8 text and refuses other files. In Excel save as "CSV UTF-8". A
`--init` file that is not UTF-8 is read with the bytes that cannot be decoded replaced.
XLSX files are read as they are.

## Tests and licence

```bash
python3 -m pytest -q -p no:cacheprovider   # offline, no venv needed, about 45 s
```

`MESO_KIT_SLOW=1` in front of the command adds the full-size checks.

MIT.
