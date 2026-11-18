"""meso-kit: engine resolution (MESO_KIT_PYTHON, tool-owned venv, error) and setup-venv with fakes."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

KIT_DIR = Path(__file__).resolve().parents[1]
MAIN = KIT_DIR / "main.py"


def _main():
    name = "meso_kit_test_engine_main"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MAIN)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MESO_KIT_PYTHON", raising=False)
    return tmp_path


def _fake_venv(home):
    py = home / ".local/share/meso-kit/venv/bin/python"
    py.parent.mkdir(parents=True)
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    return py


def test_variable_comes_first(home, monkeypatch):
    _fake_venv(home)
    monkeypatch.setenv("MESO_KIT_PYTHON", "/opt/other/python3")
    m = _main()
    assert m._engine_python() == "/opt/other/python3"
    assert m.engine_source() == "MESO_KIT_PYTHON"


def test_venv_comes_second(home):
    py = _fake_venv(home)
    m = _main()
    assert m._engine_python() == str(py)
    assert m.engine_source() == "venv"


def test_no_engine_gives_an_error_that_names_the_command(home):
    m = _main()
    assert m._engine_python() is None
    assert m.engine_source() == "none"
    with pytest.raises(m.simrun.SimrunError) as err:
        m.simrun.engine_argv(m.KIT, "meso-python")
    assert "meso-kit setup-venv" in str(err.value)


def test_doctor_says_to_run_setup_venv(home, tmp_path):
    env = dict(os.environ, HOME=str(home), MESO_KIT_RUNS=str(tmp_path / "runs"))
    env.pop("MESO_KIT_PYTHON", None)
    proc = subprocess.run([sys.executable, str(MAIN), "doctor"], capture_output=True, text=True,
                          timeout=60, env=env)
    assert proc.returncode == 1
    assert "none found" in proc.stdout
    assert "Run: meso-kit setup-venv" in proc.stdout


def test_doctor_reports_optional_paths_only_when_given(home, tmp_path):
    env = dict(os.environ, HOME=str(home), MESO_KIT_RUNS=str(tmp_path / "runs"),
               MESO_KIT_PYTHON=sys.executable, MESO_KIT_MIN_FREE_GB="0")
    plain = subprocess.run([sys.executable, str(MAIN), "doctor"], capture_output=True, text=True,
                           timeout=60, env=env)
    assert "lecture dir" not in plain.stdout and "data file" not in plain.stdout
    given = subprocess.run([sys.executable, str(MAIN), "doctor", "--data-file",
                            str(tmp_path / "x.xlsx")], capture_output=True, text=True,
                           timeout=60, env=env)
    assert "data file:" in given.stdout and "absent" in given.stdout


def test_setup_venv_creates_the_venv_and_installs_the_requirements(home, monkeypatch, capsys):
    m = _main()
    calls = []

    def fake_run(argv):
        calls.append([str(a) for a in argv])
        if argv[1:3] == ["-m", "venv"]:
            py = Path(argv[3]) / "bin" / "python"
            py.parent.mkdir(parents=True)
            py.write_text("")
        return 0

    monkeypatch.setattr(m, "_run_command", fake_run)
    assert m.cmd_setup_venv(None) == 0
    venv = home / ".local/share/meso-kit/venv"
    assert calls[0] == [sys.executable, "-m", "venv", str(venv)]
    assert calls[1] == [str(venv / "bin/python"), "-m", "pip", "install", "-r",
                        str(KIT_DIR / "requirements-engine.txt")]
    assert "meso-kit doctor" in capsys.readouterr().out


def test_setup_venv_twice_only_installs_again(home, monkeypatch):
    m = _main()
    _fake_venv(home)
    calls = []
    monkeypatch.setattr(m, "_run_command", lambda argv: calls.append(list(argv)) or 0)
    assert m.cmd_setup_venv(None) == 0
    assert len(calls) == 1 and calls[0][1:4] == ["-m", "pip", "install"]


def test_setup_venv_reports_a_failed_venv_and_a_failed_pip(home, monkeypatch, capsys):
    m = _main()
    monkeypatch.setattr(m, "_run_command", lambda argv: 1)
    assert m.cmd_setup_venv(None) == 1
    assert "python3-venv" in capsys.readouterr().err
    _fake_venv(home)
    assert m.cmd_setup_venv(None) == 1
    assert "pip install failed" in capsys.readouterr().err


def test_engine_requirements_have_lower_bounds_for_the_five_packages():
    lines = [ln.split("#")[0].strip() for ln in (KIT_DIR / "requirements-engine.txt").read_text().splitlines()]
    pins = {ln.split(">=")[0]: ln for ln in lines if ln}
    assert set(pins) == {"numpy", "scipy", "pandas", "openpyxl", "matplotlib"}
    assert all(">=" in v for v in pins.values())
