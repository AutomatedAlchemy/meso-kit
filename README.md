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

```bash
python3 main.py diffusion --scheme explicit --r 0.6 --help
python3 main.py phasefield --model ch --help
python3 main.py doctor
python3 main.py --print-skill            # the full command list
```

`main.py` uses the standard library only. The solvers run in an engine python with numpy
and scipy (pandas and openpyxl for XLSX input); `MESO_KIT_PYTHON` names it. Runs go to
`~/meso-kit/runs/`. `simrun.py` is a byte copy of the template in the `simrun` repository.

Tests: `python3 -m pytest` (offline, about 10 s; `MESO_KIT_SLOW=1` adds the full-size checks).

Not published yet. Open points for a release are in the local `TODOS.md`. Licence: MIT.
