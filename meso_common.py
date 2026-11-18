"""Helpers for the meso-kit workers: the film/ folder, check records, summary.json.

Runs under the engine python (numpy). Loaded as meso_kit.meso_common in tests and as
the plain module meso_common inside a run folder.
"""
from __future__ import annotations

import csv
import io
import os

import numpy as np

try:  # inside the kit package (tests, main.py)
    from . import simrun
except ImportError:  # inside a run folder, next to the copy of simrun.py
    import simrun

FILM_VERSION = 1


def spec(name, value, unit="", lo=None, hi=None, warn_lo=None, warn_hi=None, note=""):
    """A check record; collect turns it into simrun.check(**record)."""
    return {"name": name, "value": None if value is None else float(value), "unit": unit,
            "lo": lo, "hi": hi, "warn_lo": warn_lo, "warn_hi": warn_hi, "note": note}


LANGS = ("en", "de")


def lang_of(params) -> str:
    """The film language of a run: 'en' (default) or 'de'."""
    lang = (params or {}).get("lang") or "en"
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {', '.join(LANGS)}, not {lang!r}")
    return lang


def tr(lang, en, de):
    """The English or the German text, by film language."""
    return de if lang == "de" else en


def num(value, fmt=".3g", lang="en") -> str:
    """A number for film text: decimal comma in German, decimal point in English."""
    text = format(float(value), fmt)
    return text.replace(".", ",") if lang == "de" else text


def save_npy(path, array) -> None:
    with simrun.atomic_open(path, "wb") as handle:
        np.save(handle, array)


def write_csv(path, header, rows) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([_cell(v) for v in row])
    simrun.write_text(path, buf.getvalue())


def _cell(value):
    """A csv cell; a value that was not computed (None, NaN, inf) is an empty cell."""
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.9g}" if np.isfinite(value) else ""
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_film(folder, meta: dict, frame_rows, sync_columns=(), *, field=None, mask=None,
               profile=None, x=None, reference=None, curves=None) -> str:
    """Write a film/ folder after the film contract (docs/film.md in the simrun repository)
    and return its name.

    frame_rows: list of (t, *sync values) per frame. field: (K, H, W); profile: (K, nx)
    with x (nx,) and an optional reference (K, nx). curves: (header, rows).
    """
    folder = str(folder)
    os.makedirs(folder, exist_ok=True)
    k = len(frame_rows)
    if field is not None:
        field = np.asarray(field, dtype=np.float32)
        if field.ndim != 3 or field.shape[0] != k:
            raise ValueError(f"field shape {field.shape} does not match {k} frames")
        save_npy(os.path.join(folder, "field.npy"), field)
        if mask is not None:
            save_npy(os.path.join(folder, "mask.npy"), np.asarray(mask, dtype=bool))
        kind = "field"
    elif profile is not None:
        profile = np.asarray(profile, dtype=np.float32)
        if profile.ndim != 2 or profile.shape[0] != k:
            raise ValueError(f"profile shape {profile.shape} does not match {k} frames")
        save_npy(os.path.join(folder, "profile.npy"), profile)
        save_npy(os.path.join(folder, "x.npy"), np.asarray(x, dtype=float))
        if reference is not None:
            save_npy(os.path.join(folder, "reference.npy"), np.asarray(reference, dtype=np.float32))
        kind = "profile"
    else:
        raise ValueError("write_film needs field or profile")
    header = ["frame", "t"] + list(sync_columns)
    write_csv(os.path.join(folder, "frames.csv"), header,
              [[i] + list(row) for i, row in enumerate(frame_rows)])
    if curves is not None:
        write_csv(os.path.join(folder, "curves.csv"), curves[0], curves[1])
    full = {"version": FILM_VERSION, "kind": kind}
    full.update(meta)
    full["kind"] = kind
    simrun.write_json(os.path.join(folder, "meta.json"), full)
    return os.path.basename(folder.rstrip("/"))


def frame_indices(n_steps: int, frames: int, log: bool = False) -> list:
    """Step numbers (0..n_steps) at which a snapshot is taken: `frames` of them,
    evenly spaced, or geometrically spaced from step 1 when log is True."""
    frames = max(2, int(frames))
    if n_steps <= 0:
        return [0]
    if log:
        raw = np.unique(np.round(np.geomspace(1, n_steps, frames - 1)).astype(int))
        return [0] + [int(v) for v in raw]
    return sorted({int(round(v)) for v in np.linspace(0, n_steps, min(frames, n_steps + 1))})


def write_summary(values: dict, checks: list, outputs: dict, path="summary.json") -> None:
    simrun.write_json(path, {"values": values, "checks": checks, "outputs": outputs})
