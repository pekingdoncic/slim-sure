from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpcompute import *
from tpmodel import external_specs
from tpreport import auc_formula
from tprun import parser

def test_receipts_models_and_coordinate_roundtrip():
    r=cohort("smoke")[0]
    receipts=[receipt(m,r) for m in MODELS]
    assert len(set(IDS.values()))==5 and len(set(str(x[0]) for x in receipts))==5
    assert receipts[2][3]["effective_k"]==6 and receipts[4][3]["effective_thr"]==.1
    sys.path.insert(0,str(ROOT))
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import ResizePlan
    plan=ResizePlan.make((327,743),832,1200)
    points=np.array([[0,0],[40.1,12.7]])
    assert np.allclose(plan.to_original(plan.to_network(points)),points,rtol=0,atol=1e-12)

def test_real_solvers_r0_and_shared_permutations_gt_independence():
    r=cohort("smoke")[0];a,row=raw_input(BASE,"P8",r,None);a["native_index"]=np.arange(len(a["p"]))
    mm=meta(r);mm2=dict(mm,T_0to1=np.eye(4).tolist())
    for method in ("R0","U0","M1k_5","M10k_5"):
        ix,_=order_for(method,0,"P8",r,a);solver,order,cap=scheme(method)
        f=highsolve if cap==10000 else sc.solve_ordered
        spec=sc.Method(method,solver,order)
        def execute(metadata):
            return f(spec,metadata,a["p"][ix],a["q"][ix])[0]
        result=execute(mm)
        assert result["solver_method"]==getattr(cv2,solver)
        assert execute(mm2)["normalized_solver_sha"]==result["normalized_solver_sha"]
        if method=="R0":
            assert same(result["rotation_deg"],row["arch_rot"]) and same(result["translation_deg"],row["arch_trans"]) and result["status"]==row["arch_status"]
    tampered=dict(r,T_0to1=np.eye(4).tolist())
    for i in range(5):
        a1,_=order_for("R5",i,"P8",r,a);a2,_=order_for("U5",i,"F8",tampered,a)
        assert np.array_equal(a1,a2) and len(np.unique(a1))==len(a1)
    raw,_=raw_input(BASE,"P8",r,None)
    inp={k:v[:12] for k,v in raw.items()};changed=dict(inp,T_0to1=mm2["T_0to1"])
    assert sc.ordered_sha(*fuse(inp,inp).values())==sc.ordered_sha(*fuse(changed,changed).values())

def test_fixed_denominator_and_dual_end_dedup():
    assert sc.native_auc([5,None])["auc@10"]==37.5
    assert auc_formula(np.array([5,np.inf]),10)==37.5
    a=dict(p=np.array([[0.,0.]]),q=np.array([[0.,0.]]),score=np.array([.02]))
    b=dict(p=np.array([[2.,0.],[0.,0.],[3.,0.]]),q=np.array([[2.,0.],[3.,0.],[0.,0.]]),score=np.array([9.,8.,7.]))
    merged=fuse(a,b)
    assert list(merged["b_kept"])==[False,True,True] and list(merged["b_to_fused"])==[0,1,2]
    assert merged["source_branch"].tolist()==[0,1,1]

def test_missing_external_and_torn_resume(tmp_path):
    args=parser().parse_args(["--mode","smoke","--run-id","test"])
    specs=external_specs(args)
    for spec in specs.values():
        assert spec["status"]=="READY" or spec["missing"] and spec["retry"]
    r=cohort("smoke")[0];p=tmp_path/"a.npz";j=tmp_path/"a.json"
    assert valid_cached(p,j,"abc","P8",r) is None
    p.write_bytes(b"complete");j.write_text(json.dumps(dict(model="P8",pair_id=r["pair_id"],protocol="abc",artifact_sha=sha(p))))
    assert valid_cached(p,j,"abc","P8",r)
    assert valid_cached(p,j,"abc","F8",r) is None
    p.write_bytes(b"torn");assert valid_cached(p,j,"abc","P8",r) is None

def test_s832_native_cutoff_hook_cpu():
    import ast
    import inspect
    import torch
    from tpmodel import patched_norm
    src=ROOT/"src/slim.py"
    tree=ast.parse(src.read_text())
    node=next(n for cls in tree.body if isinstance(cls,ast.ClassDef) and cls.name=="SLiM" for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_coarse_match_norm_clue")
    ns={"torch":torch}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),"exec"),ns)
    core=type("Native",(),{node.name:ns[node.name]})()
    assert len(patched_norm(core))==64
    constants=inspect.unwrap(core._coarse_match_norm_clue).__code__.co_consts
    assert .30 in constants and .65 not in constants

def test_forward_worker_payload_excludes_gt(monkeypatch):
    import pytest
    import tpmodel
    class Captured(Exception):
        pass
    captured=[]
    def take_request(path,payload):
        captured.append(payload["rows"])
        raise Captured
    rows=cohort("smoke")
    args=parser().parse_args(["--mode","smoke","--run-id","test","--cache-only"])
    monkeypatch.setattr(tpmodel,"dump",take_request)
    for batch in (rows,[dict(r,T_0to1=np.eye(4).tolist(),K0=np.zeros((3,3)).tolist()) for r in rows]):
        with pytest.raises(Captured):
            tpmodel.launch_forward(BASE,"S832",batch,args,"frozen")
    assert digest(captured[0])==digest(captured[1])
    assert set(captured[0][0])=={"scene","pair_id","image0","image1","wh0","wh1"}
