"""Render docs/readme_chain.png: two meso-kit runs joined by simfilm-kit in one film.

Usage, from the kit folder (needs numpy, matplotlib and ffmpeg; the film is made by simfilm-kit):

    meso-kit phasefield --model ch --n 256 --np 2 --name ch
    meso-kit phasefield --model ac --n 256 --np 2 --name ac
    simfilm-kit render docs/readme_chain_board.json -o coarsening.mp4
    ffmpeg -ss 3.2 -i coarsening.mp4 -frames:v 1 frame.png
    python examples/render_readme_chain.py ./runs/ch-1 ./runs/ac-1 frame.png --out docs

The left side shows the frame of each run that is closest to t = 140, read from film/field.npy and
film/frames.csv. The right side is the frame of the finished film at 3.2 s, cut above its curve.
"""
import argparse
from pathlib import Path

import numpy as np

from readme_media import GRID, arrow, axes, canvas, caption, panel, note, plt, still


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ch", type=Path, help="run folder of meso-kit phasefield --model ch")
    parser.add_argument("ac", type=Path, help="run folder of meso-kit phasefield --model ac")
    parser.add_argument("frame", type=Path, help="PNG frame of the film made by simfilm-kit")
    parser.add_argument("--out", type=Path, default=Path("docs"), help="folder for the PNG")
    return parser.parse_args()


def main():
    args = parse_args()
    fig = canvas("Two ways to coarsen, one film", [
        "meso-kit phasefield --model ch --n 256 --np 2 --name ch          # and --model ac --name ac",
        "simfilm-kit render docs/readme_chain_board.json -o coarsening.mp4"])
    frame = plt.imread(args.frame)
    frame = frame[:int(frame.shape[0] * .70)]     # the curve under the fields is cut off
    panel(fig, 14, 48, "meso-kit", "film folders")
    for i, (run, name) in enumerate(((args.ch, "Cahn-Hilliard"), (args.ac, "Allen-Cahn"))):
        field = np.load(run / "film/field.npy", mmap_mode="r")
        times = np.genfromtxt(run / "film/frames.csv", delimiter=",", names=True)["t"]
        k = int(np.abs(times - 140).argmin())
        note(fig, 14, 70 + 116 * i, f"{name}, t = {times[k]:.0f}")
        ax = axes(fig, 14, 80 + 116 * i, 90, 90)
        ax.axis("off")
        ax.imshow(np.array(field[k]), cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
    arrow(fig, 128, 148, "film/")
    panel(fig, 152, 48, "simfilm-kit", "one frame of the finished video, both runs at the same time t")
    ax = axes(fig, 152, 62, 554, 554 * frame.shape[0] / frame.shape[1])
    ax.imshow(frame)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(True)
    ax.spines[:].set_color(GRID)
    caption(fig, 324, "simfilm-kit joins the runs on one time axis")
    args.out.mkdir(parents=True, exist_ok=True)
    still(fig, args.out / "readme_chain.png")


if __name__ == "__main__":
    main()
