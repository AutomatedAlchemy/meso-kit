# meso-kit

Small solvers for a materials simulation lecture and for diffusion lab experiments:

- `diffusion`: 1D diffusion with explicit, implicit or Crank-Nicolson steps
- `diffusion fit DATA`: fits of measured profiles (erf, Boltzmann-Matano, layer growth, Arrhenius)
- `phasefield`: Cahn-Hilliard and Allen-Cahn, spectral
- `ising`: 2D Ising model, checkerboard Metropolis
- `kmc`: kinetic Monte Carlo of vacancies

Each solver checks itself against a known result (erf solution, Onsager magnetisation,
coarsening exponents, `D = Γa²/4`) and writes a `film/` folder that `simfilm` turns into
a video.

## Example

[![Explicit against implicit Euler, Cahn-Hilliard against Allen-Cahn, the Ising model at three temperatures. Click for the full video.](docs/readme_demo.gif)](docs/readme_demo.mp4)

The GIF is a silent 10-second excerpt. Click it for the full 27-second video
([docs/readme_demo.mp4](docs/readme_demo.mp4), 720p, 2.5 MB). It shows three runs of this
kit: the explicit Euler scheme at r = 0.6 zigzagging and blowing up while implicit Euler
stays smooth, Cahn-Hilliard and Allen-Cahn coarsening with growth slopes 1/3 and 1/2, and
the 2D Ising model at T = 2.0, 2.27 and 2.6 (the critical temperature is 2.269).

The runs (about 2 minutes):

```bash
meso-kit diffusion --scheme explicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name expl-video
meso-kit diffusion --scheme implicit --r 0.6 --length 6e-5 --nx 61 --time 40 --film-until 40 --name impl-video
meso-kit phasefield --model ch --n 256 --np 2 --name ch-video
meso-kit phasefield --model ac --n 256 --replicas 1 --steps 500 --np 2 --name ac-video
meso-kit ising --L 50 --T 2.0 2.27 2.6 --film-T 2.0 2.27 2.6 --start hot --sweeps 600 --therm 100 --film-every 5 --name ising-video
```

The film folders carry German unit names in `meta.json`. For the English labels in the
video they were replaced before rendering:

```bash
cd ~/meso-kit/runs
sed -i 's/Gitterabständen/lattice spacings/g; s/Zeiteinheiten/time units/g; s/Gitterplätzen/lattice sites/g' \
    ch-video-1/film/meta.json ac-video-1/film/meta.json ising-video-1/film*/meta.json
```

The three storyboards are [docs/readme_demo_1.json](docs/readme_demo_1.json) to
`readme_demo_3.json` (1280 x 720, 9 s each). Render them with
[simfilm](../simfilm) and join the three MP4 files with ffmpeg:

```bash
for i in 1 2 3; do simfilm render docs/readme_demo_$i.json --np 1 -o film$i.mp4; done
ffmpeg -i film1.mp4 -i film2.mp4 -i film3.mp4 -filter_complex "concat=n=3:v=1:a=0" \
    -c:v libx264 -crf 24 -pix_fmt yuv420p docs/readme_demo.mp4
```

The GIF is 3.4 s of each film (film 1 from 1.2 s, film 2 from 3.0 s, film 3 from 0 s),
10 frames per second, 720 px wide, with a palette from `palettegen` and `paletteuse`.

## Install

```bash
git clone <this repo> ~/meso-kit && cd ~/meso-kit
pip install -r requirements.txt      # cli-tools-kit, for --install only
meso-kit setup-venv                  # engine venv with numpy, scipy, pandas, openpyxl, matplotlib
python3 main.py --install            # bash alias `meso-kit` + Claude skill
source ~/.bashrc
meso-kit doctor
```

Before `--install` the alias does not exist yet: run `python3 main.py setup-venv` for the
first call. `main.py` itself uses the standard library only. The solvers run in an engine
python: the variable `MESO_KIT_PYTHON`, else the tool-owned venv
`~/.local/share/meso-kit/venv` that `setup-venv` creates from `requirements-engine.txt`
(Python 3.11 or newer). Runs go to `~/meso-kit/runs/` (`MESO_KIT_RUNS`). `simrun.py` is a
byte copy of the template in the `simrun` repository.

## Usage

```bash
meso-kit diffusion --scheme explicit --r 0.6 --help
meso-kit phasefield --model ch --help
meso-kit doctor
meso-kit --print-skill            # the full command list
```

Tests: `python3 -m pytest -q -p no:cacheprovider` (offline, no venv needed, about 45 s;
`MESO_KIT_SLOW=1` adds the full-size checks). Licence: MIT.
