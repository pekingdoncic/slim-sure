"""Process-level storage fault injection using synthetic records only; no model or device is involved."""
import json
import os
import subprocess
import sys
import numpy as np
import pytest
from common import BASE,sha
from eval_pipelines.cache_io import commit,verify,resumable_path,receipt_path
from test_cache import fixture

def test_corrupt_generation(tmp_path):
    row,data=fixture("0")
    p=tmp_path/"part.h5"; commit(p,[row],[data],"infer","env")
    p.write_bytes(b"damaged generation")
    original=sha(p)
    q=resumable_path(p,[row],"infer","env")
    assert q!=p and not q.exists()
    commit(q,[row],[data],"infer","env")
    assert resumable_path(p,[row],"infer","env")==q and sha(p)==original
    assert np.array_equal(verify(q,[row],"infer","env")[row["id"]][1]["native_idx"],data[1]["native_idx"])

def test_process_exit_and_resume(tmp_path):
    code="""import json,sys
from pathlib import Path
from test_cache import fixture
from eval_pipelines.cache_io import commit,verify,receipt_path
from common import sha
dest=Path(sys.argv[1])
for part in range(3):
    entries=[fixture(str(i)) for i in range(2*part,min(5,2*part+2))]
    rows=[r for r,data in entries]; file=dest/f'part{part}.h5'
    if receipt_path(file).exists():
        verify(file,rows,'test','env')
        continue
    with (dest/'computed').open('a') as f:
        for row in rows: f.write(row['id']+'\\n')
    commit(file,rows,[data for r,data in entries],'test','env')
    if sys.argv[2]=='stop': sys.exit(86)
"""
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(BASE),str(BASE/"tests"))),PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="")
    def run(flag): return subprocess.run([sys.executable,"-B","-c",code,str(tmp_path),flag],cwd=tmp_path,env=env,capture_output=True,text=True)
    first=run("stop");assert first.returncode==86,first.stderr
    before=sha(tmp_path/"part0.h5")
    second=run("resume");assert second.returncode==0,second.stderr
    lines=(tmp_path/"computed").read_text().splitlines()
    assert len(lines)==len(set(lines))==5 and sha(tmp_path/"part0.h5")==before
