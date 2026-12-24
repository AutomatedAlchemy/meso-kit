# The demo video

The video in the README shows the five runs of the README example. It is 27 seconds long
(720p) and has three parts of 9 seconds each, one storyboard per part for simfilm-kit:

| Storyboard | Part | Runs it reads |
|---|---|---|
| [readme_demo_1.json](readme_demo_1.json) | explicit against implicit Euler | `expl-video-1`, `impl-video-1` |
| [readme_demo_2.json](readme_demo_2.json) | Cahn-Hilliard against Allen-Cahn | `ch-video-1`, `ac-video-1` |
| [readme_demo_3.json](readme_demo_3.json) | Ising model at three temperatures | `ising-video-1` |

The storyboards are 1280 x 720. They name the runs as `meso-kit:NAME`, so run the five
commands of the README example first (with a fresh runs folder, so that each run is
numbered 1). Then check a storyboard and render it:

```bash
simfilm-kit preview docs/readme_demo_1.json -o sheet.png --n 6
simfilm-kit render docs/readme_demo_1.json -o part1.mp4
```

Render `readme_demo_2.json` and `readme_demo_3.json` the same way, then join the three files,
for example with the concat demuxer of ffmpeg.
