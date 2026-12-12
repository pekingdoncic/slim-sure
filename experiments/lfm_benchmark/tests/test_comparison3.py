"""Regression tests for selecting and resuming registered evaluations without a GPU."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from common import read_json
from scripts.comparison3 import monitor


def test_entrypoint_and_invalid_selections():
    script = Path(__file__).resolve().parents[1] / "scripts/run_comparison3.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    usage = subprocess.check_output(["bash", str(script), "--help"], text=True)
    assert all(item in usage for item in ("status", "plan", "run", "verify", "report"))
    for args in (("run", "other"), ("run", "sure", "aachen"), ("report", "slim"),
                 ("run", "all", "tp", "extra"), ("start",)):
        rc = subprocess.run(["bash", str(script), *args], capture_output=True).returncode
        assert rc == 64


def test_matching_commands_use_the_registered_models():
    for name, rid in monitor.RUNS.items():
        if name == "SURE":
            continue  # SURE also needs its registered release record, faked below.
        cmd = monitor.schedule(name, "eth", "matching", {"done": 20})
        assert cmd[cmd.index("--run-id") + 1] == rid
        assert cmd[cmd.index("--domain") + 1] == "eth"
        assert cmd[cmd.index("--checkpoint-after-pairs") + 1] == "1400"
        if name == "fixed8":
            assert cmd[2].endswith("/fixed8_multiview_benchmark.py")
            assert cmd[cmd.index("--phase") + 1] == "run"
        else:
            assert cmd[2].endswith("/published_benchmark.py")
            assert rid == "slim3_amp_20261211_v1"


def test_sure_missing_source_then_ready(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "BASE", tmp_path)
    assert monitor.schedule("SURE", "tp", "matching", {"done": 0}) is None
    source = tmp_path / "work/benchmark_assets/weights/sure/source.json"
    source.parent.mkdir(parents=True)
    source.write_text("{}")
    cmd = monitor.schedule("SURE", "tp", "matching", {"done": 0})
    assert cmd[0] == str(monitor.SURE_PY) and cmd[2].endswith("published_benchmark.py")
    assert cmd[-1] == "20"
    assert monitor.schedule("SURE", "tp", "refine", {"coarse": 0}) is None
    assert monitor.schedule("SURE", "tp", "refine", {"coarse": 1})[-1] == "8"


@pytest.mark.parametrize("missing", [True, False])
def test_selected_resume_only_runs_missing_stage(tmp_path, monkeypatch, missing):
    # The selected pair lacks at most one refinement. All other pairs remain empty.
    dest = tmp_path / "results"
    parent = dest / "summary"
    rid = monitor.RUNS["SURE"]
    (dest / rid).mkdir(parents=True)
    monkeypatch.setattr(monitor, "BASE", tmp_path)
    monkeypatch.setattr(monitor, "PARENT", parent)
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--model", "SURE", "--domain", "tp"])
    monkeypatch.setattr(monitor.time, "sleep", lambda seconds: None)
    launched = []

    def state(out, domain):
        selected = out == dest / rid and domain == "tp"
        scores = 840 if not missing or launched else 839
        return dict(cache=selected, done=12907 if selected else 0,
                    coarse=840 if selected else 0, refined=scores if selected else 0,
                    queries=0, pnp=0, metrics={}, coarse_metrics={})

    def start(command, **kwargs):
        assert rid in command and command[2].endswith("/fixed8_refine_eval.py")
        assert command[command.index("--domain") + 1] == "tp" and not launched
        launched.append(command)
        return SimpleNamespace(pid=1, poll=lambda: 0, returncode=0)

    monkeypatch.setattr(monitor, "state", state)
    monkeypatch.setattr(monitor, "subprocess", SimpleNamespace(Popen=start, STDOUT=subprocess.STDOUT))
    monitor.main()
    result = read_json(parent / "status.json")
    assert result["status"] == "partial" and not result["failures"]
    assert result["stages"]["SURE_tp_refine"] == "complete"
    assert result["stages"]["fixed8_eth_matching"] == "not_selected"
    assert len(launched) == int(missing)
