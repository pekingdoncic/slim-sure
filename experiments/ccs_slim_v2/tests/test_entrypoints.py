import os
import shutil
import subprocess
from argparse import Namespace
from pathlib import Path
import pytest
from experiments.ccs_slim_v2.common import EXP,read,write
from experiments.ccs_slim_v2.training import vram_probe
from experiments.ccs_slim_v2.training.options import options
from experiments.ccs_slim_v2.training.sealed import development_proof


def test_shell_preserves_child_exit_and_appends_per_run(tmp_path):
    root=tmp_path/"repo"
    p=root/"experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh"
    p.parent.mkdir(parents=True)
    shutil.copy(EXP/"scripts/run_v2_pipeline.sh",p)
    py=tmp_path/"interpreter"
    py.write_text('#!/bin/sh\nfor x do if [ "$x" = "--print-run-id" ]; then echo fixed; exit 0; fi; done\necho recorded\nexit 37\n')
    py.chmod(0o700)
    cmd=["bash",str(p),"--repo-root",str(root),"--mode","smoke","--python",str(py),"--run-id","fixed"]
    for i in range(2):
        proc=subprocess.run(cmd,capture_output=True)
        assert proc.returncode==37
    log=p.parents[1]/"logs/smoke/fixed/terminal.log"
    assert log.read_text().splitlines()==["recorded","recorded"]


def test_four_isolated_probe_profiles_and_resource_pause(tmp_path,monkeypatch):
    attempted=[]
    def blocked(job,root):
        attempted.append((job["micro"],job["start"],job["end"],job["total"]))
        write(root/"result.json",dict(status="RESOURCE_PRESSURE",error="fixture headroom under 10 GiB"))
        return 75
    monkeypatch.setattr(vram_probe,"child",blocked)
    with pytest.raises(subprocess.CalledProcessError) as info:
        vram_probe.probe(dict(side=1216),tmp_path)
    assert info.value.returncode==75
    assert attempted==[(m,0,3,3) for m in (2,4,8,16)]
    rows=read(tmp_path/"trials_bfloat16.json")
    assert all(not r["stable"] and r["accumulation"]*r["micro"]==16 and r["pairs_per_s"] is None for r in rows)
    assert read(tmp_path/"paused.json")["status"]=="PAUSED_RESOURCE"


def test_probe_precision_fallback_tracks_reason_and_chooses_fastest_safe(tmp_path,monkeypatch):
    def attempt(job,root):
        if job["precision"]=="bfloat16":
            write(root/"result.json",dict(status="ERROR",error="kernel does not support bfloat16"))
            return 1
        micro=job["micro"]
        write(root/"result.json",dict(status="PASS" if micro<16 else "RESOURCE_PRESSURE",
              pairs_per_s={2:1.,4:2.,8:1.99,16:None}[micro]))
        return 0 if micro<16 else 75
    monkeypatch.setattr(vram_probe,"child",attempt)
    selected=vram_probe.probe(dict(side=1024),tmp_path)
    assert selected[0]["micro"]==8 and selected[0]["precision"]=="float16"
    assert "bfloat16" in read(tmp_path/"precision_fallback.json")["reason"]


def test_explicit_retraining_and_separate_formal_proof(tmp_path):
    with pytest.raises(SystemExit):options(["--models","p2"])
    assert "p2" in options(["--models","all"]).models
    state=dict(output=str(tmp_path),run_id="test")
    assert development_proof(state) is None


@pytest.mark.parametrize("failure,expected_code", [
    ("CUDA error: invalid configuration argument", 0),
    ("CUDA error: an illegal memory access was encountered", 1),
    ("nonfinite loss", 1),
])
def test_probe_rejects_only_known_launch_failure(tmp_path, monkeypatch, failure, expected_code):
    from experiments.ccs_slim_v2.training import worker

    class FakeGuard:
        def __init__(self, cap, path):
            pass

        def close(self):
            pass

    def run(job, guard):
        micro = job["micro"]
        if micro == 8:
            raise RuntimeError("CUDA out of memory")
        if micro == 16:
            raise RuntimeError(failure + "\nCUDA debugging context")
        return dict(status="PASS", pairs_per_s=micro / 2)

    def isolated(job, directory):
        path = directory / "job.json"
        write(path, dict(job, directory=str(directory)))
        return worker.main(path)

    monkeypatch.setattr(vram_probe, "Guard", FakeGuard)
    monkeypatch.setattr(vram_probe, "child", isolated)
    monkeypatch.setattr(worker, "run", run)
    job = dict(model="p3_v2", side=1216, options=dict(vram_cap_gib=44))
    if expected_code:
        with pytest.raises(subprocess.CalledProcessError) as exc:
            vram_probe.probe(job, tmp_path)
        assert exc.value.returncode == expected_code
        assert not (tmp_path / "selected.json").exists()
    else:
        choices = vram_probe.probe(job, tmp_path)
        assert [r["micro"] for r in choices] == [4, 2]
        assert read(tmp_path / "selected.json")["selected"]["accumulation"] == 4
    rows = read(tmp_path / "trials_bfloat16.json")
    assert [r["stable"] for r in rows] == [True, True, False, False]
    assert rows[2]["status"] == "RESOURCE_PRESSURE"
    assert rows[3]["status"] == ("ERROR" if expected_code else "UNSUPPORTED_LAUNCH")
    assert rows[3]["exit_code"] == 1 and failure in rows[3]["trace"]
    formal = tmp_path / "train.json"
    write(formal, dict(job, directory=str(tmp_path), action="train", micro=16))
    assert worker.main(formal) == 1
    assert read(tmp_path / "result.json")["status"] == "ERROR"


def test_all_launches_rejected_surface_error(tmp_path, monkeypatch):
    def rejected(job, directory):
        write(directory / "result.json", dict(status="UNSUPPORTED_LAUNCH", error="launch rejected"))
        return 1

    monkeypatch.setattr(vram_probe, "child", rejected)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        vram_probe.probe(dict(model="p3_v2", side=1216), tmp_path)
    assert exc.value.returncode == 1
    assert len(read(tmp_path / "trials_bfloat16.json")) == 4
    assert not (tmp_path / "selected.json").exists()
