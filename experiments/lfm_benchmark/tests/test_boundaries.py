import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from access_policy import Access
from benchmark import execute
from common import BASE,inside
from eval_pipelines.cache_io import commit,indexed_pair,merge
from eval_pipelines.evaluate import cpu_only
from test_cache import fixture

def test_cache_only_denial_precedes_open(monkeypatch):
    args=argparse.Namespace(action="evaluate",plan="md",models="s832",cache_only=True)
    monkeypatch.setattr(Path,"open",lambda *a,**k:pytest.fail("sealed input opened"))
    monkeypatch.setattr(Path,"mkdir",lambda *a,**k:pytest.fail("output created"))
    with pytest.raises(PermissionError): execute(args)

def test_index(tmp_path):
    levels=[fixture(str(i)) for i in range(3)]
    rows=[r for r,record in levels]
    groups=[]
    for i,group in enumerate((levels[::2],levels[1::2])):
        p=tmp_path/f"part{i}.h5"
        sub=[r for r,record in group]
        commit(p,sub,[d for r,d in group],"x","y")
        groups.append((p,sub))
    merge(tmp_path/"matches.h5",groups,rows,"x","y",index_only=True)
    ix=tmp_path/"index.json"
    assert np.array_equal(indexed_pair(ix,rows[2],rows,"x","y")[1]["mkpts1"],levels[2][1][1]["mkpts1"])
    value=json.loads(ix.read_text());value["pairs"][0]["file"]="../outside.h5";ix.write_text(json.dumps(value))
    with pytest.raises(PermissionError): indexed_pair(ix,rows[0],rows,"x","y")

def test_report_path_and_output_symlink(tmp_path):
    from reporting.report import dataset_path
    (tmp_path/"tag").symlink_to(tmp_path.parent,target_is_directory=True)
    with pytest.raises(PermissionError): dataset_path(tmp_path,"../outside")
    with pytest.raises(PermissionError): inside(tmp_path/"tag"/"x")

def test_reference_guard_subprocess(tmp_path):
    code="from eval_pipelines.evaluate import cpu_only\nwith cpu_only():\n import torch"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH=str(BASE),PYTHONDONTWRITEBYTECODE="1")
    p=subprocess.run([sys.executable,"-B","-c",code],cwd=tmp_path,env=env,capture_output=True,text=True)
    assert p.returncode!=0 and "model/compute imports prohibited" in p.stderr

def test_fixed_manifest_identity():
    from reporting.report import MANIFEST_SHA
    assert Access().manifest["sha256"]==MANIFEST_SHA
