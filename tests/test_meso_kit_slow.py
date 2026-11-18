"""meso-kit slow tests (MESO_KIT_SLOW=1): `accept --all` and a fit of a measured data file.

The fit test needs a diffusion-couple workbook with three sheets (Co-Al, anneals of 201 h at
1100 C, 151 h at 1200 C, 76 h at 1300 C). Its path is MESO_KIT_DATA_FILE; without it the test
is skipped. The file is read in place and never copied into the kit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"
COAL = Path(os.environ.get("MESO_KIT_DATA_FILE") or "/nonexistent")

pytestmark = pytest.mark.skipif(os.environ.get("MESO_KIT_SLOW") != "1",
                                reason="slow: set MESO_KIT_SLOW=1")


@pytest.fixture
def env(tmp_path):
    e = dict(os.environ)
    e.setdefault("MESO_KIT_RUNS", str(tmp_path / "runs"))
    e["MESO_KIT_MIN_FREE_GB"] = "0"
    return e


def run_json(env, *args, timeout=900):
    proc = subprocess.run([sys.executable, str(MAIN), *args, "--json"], env=env,
                          capture_output=True, text=True, timeout=timeout)
    assert proc.returncode in (0, 3), proc.stdout + proc.stderr
    return proc.returncode, json.loads(proc.stdout[proc.stdout.index("{"):])


def test_accept_all(env):
    pytest.importorskip("scipy")
    code, res = run_json(env, "accept", "--all", "--np", "4")
    checks = {c["name"]: c for c in res["checks"]}
    failed = [c["name"] for c in res["checks"] if c["status"] == "fail"]
    assert not failed, failed
    assert code == 0
    v = res["values"]
    assert checks["diffusion.cn_erf_max_error"]["value"] < 1e-3
    assert 1 <= checks["diffusion.explicit_r0.6_blow_up_step"]["value"] <= 200
    assert checks["fit.erf_synthetic_rel_error"]["value"] < 0.03
    assert checks["fit.matano_synthetic_max_rel_error"]["value"] < 0.10
    assert 0.28 <= checks["phasefield.ch.growth_exponent"]["value"] <= 0.38
    assert 0.45 <= checks["phasefield.ac.growth_exponent"]["value"] <= 0.55
    assert checks["phasefield.ch.mass_conservation"]["value"] < 1e-10
    assert abs(checks["ising.binder_crossing_16_32"]["value"] - 2.269) <= 0.02
    assert abs(checks["ising.absM_T1.5_L64"]["value"]) <= 0.01
    assert abs(checks["ising.absM_T2_L64"]["value"]) <= 0.02
    assert abs(checks["ising.energy_T3_L64"]["value"]) <= 0.01
    assert abs(checks["ising.energy_T5_L64"]["value"]) <= 0.01
    assert abs(checks["kmc.D_msd_over_theory"]["value"] - 1) <= 0.05
    print(json.dumps({k: c["value"] for k, c in checks.items()}, indent=1))
    print("total seconds", v["total_seconds"])


@pytest.mark.skipif(not COAL.is_file(), reason="MESO_KIT_DATA_FILE not set")
def test_coal_three_temperatures(env):
    pytest.importorskip("pandas")
    pytest.importorskip("openpyxl")
    code, res = run_json(env, "diffusion", "fit", str(COAL), "--method", "matano",
                         "--sheet", "all", "--time", "201h", "151h", "76h",
                         "--temperature", "1100C", "1200C", "1300C", "--to-atpct", "Co,Al",
                         "--avg-range", "0.5", "2.5", timeout=300)
    assert code == 0
    arr = res["values"]["arrhenius"]
    print("Q", arr["Q_kJ_mol"], "+-", arr["Q_se_kJ_mol"], "D0", arr["D0_m2_s"])
    assert 250 <= arr["Q_kJ_mol"] <= 400
    assert len(res["values"]["sheets"]) == 3
    # the input is staged into the run folder, the kit folder holds no copy
    assert not list(KIT_DIR.rglob("*.xlsx"))
