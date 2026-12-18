# The film/ folder

A run that should become a video writes a folder `film/` and lists it in `result.json`
under `outputs` with the role `film_dir`. simrun does not read or write it. The kits that
write it (`meso-kit`, `lammps-kit`) and the kit that reads it (`simfilm`) follow the
contract below.

```
<run>/film/meta.json     what the frames show
<run>/film/frames.csv    one row per frame
<run>/film/<data>        the frames themselves, see "kinds"
<run>/film/curves.csv    optional, a dense time series
```

## meta.json

```json
{"version": 1, "kit": "meso-kit", "run": "diffusion-3", "title": "...",
 "kind": "frames | field | profile",
 "unit_t": "s", "sync_default": "t",
 "columns": {"strain": {"label": "Strain", "unit": "", "format": "..."}},
 "field_label": "...", "cmap": "viridis", "vmin": 0, "vmax": 1,
 "extent": [x0, x1, y0, y1], "unit_xy": "nm", "x_label": "x", "y_label": "y"}
```

- `kind` is `frames`, `field` or `profile`.
- `sync_default` is `t` or the name of a column of `frames.csv`. It is the quantity that
  keeps several films in step. `columns` describes each sync column (`label`, `unit`,
  optional `format`).
- `field_label`, `cmap`, `vmin`, `vmax`, `extent`, `unit_xy`, `x_label` and `y_label`
  describe a `field` or `profile` film.
- `note` (optional): one sentence on how the film was sampled when that is not one frame
  per equal step of `t`, for example "one of four replicas, seed 3".
- `field_values` (optional): a list such as `[-1, 1]` when the field holds only these
  values (Ising spins). The reader then does not blend neighbouring frames and puts the
  colour bar ticks at these values.
- `curve_default` (optional): the `curves.csv` column that a panel draws by default.

## frames.csv

Header `frame,t[,more sync columns][,file]`. One row per frame. `frame` counts from 0. A
sync column must have a value in at least one row and must not decrease.

## kinds

| `kind` | Data files |
|---|---|
| `frames` | `frame_00000.png`, `frame_00001.png`, ... (RGB, all of the same size). The column `file` of `frames.csv` names each one. |
| `field` | `field.npy`, float32, shape (K, H, W). Row k of `frames.csv` describes `field[k]`. Optional `mask.npy`, bool (H, W), true where the pixel is drawn grey. |
| `profile` | `profile.npy`, float32, shape (K, nx), and `x.npy`, float, shape (nx,). Optional `reference.npy`, shape (K, nx), drawn as an overlay. |

Row 0 of `field.npy` and `mask.npy` is the row at `y0`, the lower edge of `extent`
(`[x0, x1, y0, y1]`). The reader draws row 0 at the bottom.

## curves.csv

Optional. The first column is named `t`, in the unit of `unit_t`. Every other column
carries its unit in its name, for example `sigma_xx_GPa`. A cell left empty is a value
that was not computed. It is read as NaN and not drawn. Never write a cap value such as
`1e30` for it.

When `sync_default` names another column (`strain`, `log10_t`), the writer puts that
column into `curves.csv` as well. If it is missing there, the reader interpolates it from
`frames.csv` over the shared column `t`.

A kit that averages over replicas and films one of them writes the filmed sample's own
series as an extra column (for example `L_film`) and names it in `note`.
