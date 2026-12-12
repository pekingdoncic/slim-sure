import os
import subprocess
import sys

import numpy as np
import pytest

from experiments.ccs_slim_v2_repro_audit.audit.audit_1029 import CLASSES, breakdown, classify
from experiments.ccs_slim_v2_repro_audit.audit.audit_lhg_multiseed import concentration, paired
from experiments.ccs_slim_v2_repro_audit.audit.audit_repro_diff import compare, sample
from experiments.ccs_slim_v2_repro_audit.audit.common import (HOME_DIR, ROOT, contributions, git_outside, grouped_auc, stats)
from experiments.ccs_slim_v2_repro_audit.audit.run import parse
from experiments.ccs_slim_v2_repro_audit.audit.solver import shuffle_indices


def row(n,r,t,status="ok"):
    return dict(n_matches=n,rotation_error=r,translation_error=t,solver_status=status,epi=0.5)


def test_exclusive_categories_and_empty_medians():
    example = [row(4,None,None,"failed"),row(5,None,None,"failed"),row(5,11,10),
               row(5,10,11),row(7,11,11),row(5,10,10)]
    assert [classify(x) for x in example]==list(CLASSES)
    assert classify(row(8,np.nan,0))=="solver_failed"
    table=breakdown(example+[example[-1]]*94)
    assert [r["count"] for r in table]==[1,1,1,1,1,95]
    assert sum(r["pct"] for r in table)==100
    assert table[0]["median_rotation_error"] is None
    assert breakdown([example[-1]])[1]["median_epi"] is None


def test_native_trapezoidal_attribution_hand_calculated():
    e={("s","a"):2,("s","b"):8,("t","c"):0,("t","d"):10}
    assert list(contributions(e).values())==pytest.approx([22.5,12.5,25,0])
    assert grouped_auc(e)["overall"]==pytest.approx(60.)
    tied={("s","a"):6,("s","b"):6}
    assert list(contributions(tied).values())==pytest.approx([27.5,27.5])
    assert contributions({("s","a"):None})=={("s","a"):0.}


def test_seed_pairing_and_signed_concentration():
    keys=[(s,"one") for s in ("1012","1026","1029")]
    on={k:{"0":[2,1],"1":[6,2]} for k in keys}
    off={k:{"0":[4,1],"1":[4,2]} for k in keys}
    rows,summary,shifts=paired(on,off,[0,1],True)
    delta=next(x for x in summary if x["scope"]=="overall" and x["metric"]=="delta")
    assert [x["delta"] for x in rows if x["scope"]=="overall"]==pytest.approx([10,-10])
    assert delta["mean"]==pytest.approx(0) and delta["std"]==pytest.approx(np.sqrt(200))
    assert delta["r1_wins"]==1
    c,_=concentration(dict(a=3,b=2,c=1,d=-3,e=0))
    assert c["net"]==3 and c["positive"]==3 and c["negative"]==1
    assert c["top3_net_pct"]==200 and c["top5_positive_pct"]==100
    assert concentration(dict(a=-1))[0]["top3_net_pct"] is None


def test_paired_order_and_strict_comparison():
    p=np.array([[0.,0.],[3.,2.],[4.,4.]])
    a=(p,p+2,np.arange(3))
    b=tuple(x[::-1] for x in a)
    val=compare(a,b)
    assert val["order_only"] and not val["coords_ordered_equal"] and val["max_abs_xy0"]==4
    changed=compare(a,(p+0.00001,p+2,np.arange(3)))
    assert not changed["coords_ordered_equal"] and not changed["point_multiset_equal"]
    assert compare(a,tuple(x[:2] for x in a))["max_abs_xy0"] is None
    key=("1029","1029/001/002")
    perm=shuffle_indices("tp",key,0,17)
    assert np.array_equal(perm,shuffle_indices("tp",key,0,17)) and set(perm)==set(range(17))
    assert not np.array_equal(perm,shuffle_indices("tp",key,1,17))


def test_sampling_and_cli():
    keys=[(s,str(i)) for s in ("1012","1026","1029") for i in range(100)]
    z=sample(keys)
    assert len(z)==len(set(z))==30 and all(sum(k[0]==s for k in z)==10 for s in ("1012","1026","1029"))
    assert parse(["--seeds","0,7"]).seeds==[0,7]
    with pytest.raises(SystemExit):parse(["--seeds","1,1"])


def test_write_confinement_and_protected_git_state(tmp_path):
    original=tmp_path/"historical"; original.mkdir()
    target=original/"record";target.write_text("archived")
    own=tmp_path/"audit";own.mkdir()
    initial=git_outside()
    code="""
import sys
from pathlib import Path
from experiments.ccs_slim_v2_repro_audit.audit.isolate import restrict_writes
own,target=map(Path,sys.argv[1:])
restrict_writes(own)
assert target.read_text()=="archived"
for f in (target,target.parent/"created"):
    try:
        f.write_text("disallowed")
    except PermissionError:
        pass
    else:
        raise AssertionError("write escaped audit root")
(own/"allowed").write_text("pass")
"""
    subprocess.run([sys.executable,"-B","-c",code,str(own),str(target)],cwd=ROOT,check=True)
    assert target.read_text()=="archived" and not (original/"created").exists()
    assert (own/"allowed").read_text()=="pass"
    assert git_outside()==initial
