"""Submission routing must never promote an offline demo into physical robot control."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    path = root / "submission" / "run_submission.py"
    if not path.exists():
        path = root / "run_submission.py"  # Extracted ZIP layout.
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("submission_launcher_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "verify_bundle", lambda: {"source_commit": "test", "sha256": {}})
    return module


def test_default_submission_only_delegates_to_playback(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(launcher, "simulation_main", calls.append)
    launcher.main([])
    assert calls == [["--mode", "playback", "--speed", "1.0"]]


def test_offline_robot_dry_forces_echo_for_both_arms(launcher, capsys):
    launcher.main(["--mode", "robot-dry", "--can-right", "can0", "--can-left", "can1", "--plan"])
    plan = json.loads(capsys.readouterr().out)
    args = plan["args"]
    assert args[args.index("--robot") + 1] == "dry"
    assert args[args.index("--robot-can-right") + 1] == "none"
    assert args[args.index("--robot-can-left") + 1] == "none"
    assert "--replay" in args and "--serial" not in args


def test_live_rejects_automatic_headless_start(launcher):
    with pytest.raises(SystemExit) as error:
        launcher.main(["--mode", "robot-live", "--serial", "12345", "--headless"])
    assert error.value.code == 2


def test_physical_modes_require_linux(launcher, monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(SystemExit) as error:
        launcher.main(["--mode", "robot-check"])
    assert error.value.code == 2


def test_live_plan_has_camera_and_no_automatic_confirmation(launcher, capsys):
    launcher.main(["--mode", "robot-live", "--serial", "12345", "--plan"])
    args = json.loads(capsys.readouterr().out)["args"]
    assert args[args.index("--robot") + 1] == "live"
    assert args[args.index("--serial") + 1] == "12345"
    assert "--replay" not in args and "--headless" not in args and "--auto-start" not in args
    assert "--robot-keep-enabled" not in args


def test_anonymized_serial_is_not_accepted_as_hardware_id(launcher):
    with pytest.raises(SystemExit) as error:
        launcher.main(["--mode", "robot-live", "--serial", "D415", "--plan"])
    assert error.value.code == 2
