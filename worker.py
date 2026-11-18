"""meso-kit worker: runs under the engine python (meso-python) inside a run folder.

Usage (written into run.sh by main.py): python worker.py job.json
Reads job.json, runs the solver named by job["calculation"] and writes summary.json
(values, check records, outputs) plus the solver's files. collect in main.py turns the
check records into result.json.
"""
import os
import sys

import simrun                                   # the copy in the run folder

simrun.write_versions("meso-python", ["numpy", "scipy", "pandas", "openpyxl", "matplotlib"])

import meso_common as mc  # noqa: E402

job = simrun.read_json(sys.argv[1])
calc = job["calculation"]
params = job["params"]
threads = int(job.get("np") or 1)
params.setdefault("threads", threads)
os.environ.setdefault("MPLBACKEND", "Agg")


def main():
    if calc == "diffusion":
        import meso_diffusion
        data = None
        if params.get("init") == "file":
            data = meso_diffusion.read_profile_file(params["init_file"])
        return meso_diffusion.run(params, ".", data)
    if calc == "diffusion-fit":
        import meso_fit
        return meso_fit.run(params, params["data"], ".")
    if calc == "phasefield":
        import meso_phasefield
        return meso_phasefield.run(params, ".")
    if calc == "ising":
        import meso_ising
        return meso_ising.run(params, ".")
    if calc == "kmc":
        import meso_kmc
        return meso_kmc.run(params, ".")
    if calc == "accept":
        import meso_accept
        return meso_accept.run(params, ".")
    sys.exit(f"worker: unknown calculation {calc!r}")


try:
    values, checks, outputs = main()
except (ValueError, OSError, ArithmeticError) as exc:
    # bad input data (unreadable file, missing column, ...): one line instead of a traceback
    print(f"error: {calc}: {exc}", file=sys.stderr)
    sys.exit(2)

mc.write_summary(values, checks, outputs)
print(f"worker: {calc} done, {len(checks)} checks")
