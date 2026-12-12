import gc
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch
from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.protocol import cohort,csvfile,digest,pair_key,read,receipt,sha,verified,write
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
from ..models.matcher import Matcher
from ..training.options import EXP,model_config
from ..training.environment import deterministic, native_configs
from .development import benchmark,evaluate,fingerprint,infer,load,valid_pair,timing_settings,timing_valid


def reset():
    gc.collect();torch.cuda.empty_cache()


def frozen(ctx,cfg):
    seed_all(66)
    model=Matcher(cfg,ctx.weights).cuda().eval()
    payload=torch.load(ctx.checkpoints["p4_v2"],map_location="cpu",weights_only=False)
    if payload["identity"]!=ctx.run["identity"] or payload["side"]!=1216:raise ValueError("wrong frozen P4")
    model.load_state_dict(payload["model"],strict=True)
    model.core.coarse_match_thres=.1
    return model


def pair_path(folder,dom,row):
    return folder/"pairs"/(digest([dom,*pair_key(row),"0to1"])+".json")


def eval_valid(folder,key,ctx):
    if not (folder/"eval.json").is_file():return False
    try:
        e=read(folder/"eval.json")
        ledger=folder/"pair_coverage.json"
        if ledger.is_file():
            state=read(ledger)
            if state["identity"]!=key or state["status"]!="complete":return False
        expected={pair_path(folder,d,r) for d,rows in ctx.cohorts.items() for r in rows}
        return (e["identity"]==key and e["scope"]==ctx.scope
                and set((folder/"pairs").glob("*.json"))==expected
                and set(e["result"])==set(ctx.cohorts) and all(e["result"][d]["complete"]
                and e["result"][d]["pairs"]==len(rows) for d,rows in ctx.cohorts.items())
                and all(valid_pair(p,key) for p in expected))
    except (KeyError,TypeError,ValueError,OSError):return False


def seal_tree(folder,key):
    files={str(f.relative_to(folder)):sha(f) for f in folder.rglob("*") if f.is_file() and f!=folder/"complete.json"}
    receipt(folder/"complete.json",key,files)


def tree_valid(folder,key):
    p=folder/"complete.json"
    if not verified(p,key):return False
    files=read(p)["payload"]
    actual={str(f.relative_to(folder)) for f in folder.rglob("*") if f.is_file() and f!=p}
    return bool(files) and set(files)==actual and all(sha(folder/k)==h for k,h in files.items())


BASELINES = {"P4_v2": "p4_v2", "P3_v1": "P3", "P1": "P1"}


def baseline_key(base, label, task, config):
    original = BASELINES[label]
    protocol = timing_settings(base) if task == "speed" else base["solver_protocol"]
    return digest(["unified-v2", base, label, base["checkpoint"][original], config, task, protocol])


def preserve_tree(path):
    # Preserve the old tree for audit; a new identity must start with a clean directory.
    path.rename(path.with_name(path.name + ".superseded." + uuid4().hex))


def unified(ctx,a,guard):
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import lock
    paths = {}
    configs = native_configs(ctx.run)
    root = ctx.folder/"eval_baselines_unified"
    for label, original in BASELINES.items():
        jobs = ("speed",) if label == "P1" else ("development", "speed")
        for task in jobs:
            key = baseline_key(ctx.base, label, task, configs[original])
            shared = EXP/".cache/eval_baselines_unified"/ctx.scope/key
            folder = root/label/task
            name = label+"/"+task
            entry = dict(identity=key, scope=ctx.scope, path=str(folder))
            def complete(p):
                if not tree_valid(p, key):
                    return False
                if task == "speed":
                    return timing_valid(p, key, timing_settings(ctx.base))
                if not eval_valid(p, key, ctx):
                    return False
                record = read(p/"eval.json")
                return record["label"]==label and record["side"]==1216

            with lock(shared.parent/(key+".lock")):
                matches = (configs[original] == ctx.base["native_baselines"]["configs"][original]
                           and ctx.ck_sha[original] == ctx.base["checkpoint"][original])
                if matches and complete(folder):
                    status = "resumed"
                elif matches and complete(shared):
                    if folder.exists():
                        preserve_tree(folder)
                    shutil.copytree(shared, folder)
                    status = "reused"
                elif a.skip_baseline_reval:
                    status = "SKIPPED_NO_MATCHING_CACHE"
                else:
                    if not matches:
                        raise ValueError(f"{label} native configuration changed since preflight")
                    paths[name] = dict(entry, status="running")
                    write(root/"stage.json", paths)
                    request = folder/"request.json"
                    if folder.exists() and (not request.is_file() or read(request).get("identity")!=key or
                                            (folder/"complete.json").is_file()):
                        preserve_tree(folder)
                    write(request, dict(identity=key, model=label, task=task, config=configs[original]))
                    model = native.load_model(ctx, original)
                    try:
                        if task == "development":
                            evaluate(ctx, a, model, label, 1216, folder, key, guard)
                        else:
                            benchmark(ctx, a, model, label, folder, key, guard)
                    finally:
                        del model
                        reset()
                    seal_tree(folder, key)
                    if not complete(folder):
                        raise RuntimeError(f"incomplete baseline receipts: {name}")
                    staging = shared.with_name(key+".publishing."+uuid4().hex)
                    shutil.copytree(folder, staging)
                    if shared.exists():
                        preserve_tree(shared)
                    staging.rename(shared)
                    status = "measured"
            paths[name] = dict(entry, status=status)
            write(root/"stage.json",paths)
    return paths


def audit_native(ctx,a,guard):
    root=ctx.folder/"v2_audit"
    small=SimpleNamespace(**vars(ctx))
    small.cohorts={d:cohort(v,d,"smoke") for d,v in ctx.cohorts.items()}
    small.allowed={d:set(map(pair_key,v)) for d,v in small.cohorts.items()}
    small.scope="smoke"
    for name in ("native","compat"):
        model=native.load_model(ctx,"p4_v2") if name=="native" else frozen(ctx,model_config(a,"P4_v2",fixed=16))
        key=digest([ctx.base,"audit",name,small.cohorts])
        evaluate(small,a,model,name,1216,root/name,key,guard,audit=True)
        del model;reset()
    comparisons=[]
    for dom,rows in small.cohorts.items():
        for r in rows:
            x,y=[read(pair_path(root/n,dom,r))["payload"]["row"] for n in ("native","compat")]
            checks={k:x[k]==y[k] for k in ("input_hash","forward_hashes","matches_hash","rotation_error","translation_error","solver_status")}
            operations=x["operator_trace"]
            counts={k:sum(o["operation"]==k for o in operations) for k in ("full_dual_softmax","row_lse","col_lse","local_topm_softmax")}
            comparisons.append(dict(domain=dom,pair_id=r["pair_id"],checks=checks,counts=counts,operations=operations))
            if not all(checks.values()) or set(counts.values())!={1}:raise ValueError(f"native v2 audit mismatch {checks}, {counts}")
    spec=dict(data_root=str(ctx.data_root),texturepoor_root=str(ctx.texturepoor_root),cohorts=small.cohorts,root=str(root),
              weights=str(ctx.weights),weights_sha=sha(ctx.weights),checkpoint=str(ctx.checkpoints["p4_v2"]),ck_sha=ctx.ck_sha["p4_v2"],
              v2=str(a.v2_report),cap=a.vram_cap_gib)
    write(root/"repeat_request.json",spec)
    result=root/"independent_process.json"
    # A new interpreter, restored official model, same ordered outputs and solver inputs.
    subprocess.run([sys.executable,"-m","experiments.ccs_slim_v3.evaluation.baselines",str(root/"repeat_request.json")],check=True)
    previous=read(a.diag_run_dir/"baseline_reproduction.json")
    write(root/"audit.json",dict(status="PASS",pairs=comparisons,independent=read(result),
         selection="row_z(raw edge logits) + 0.25 * row_z(CCFI block scores); training-only annealed GT replacement",
         attribution="production DS after index_add; MD grid diagnostics may separately normalize pre-residual logits; profile groups final DS in LHG",
         history={k:previous.get(k) for k in ("status","equivalence","historical_comparison","reason")},history_file=str(a.diag_run_dir/"baseline_reproduction.json")))


def repeat(path):
    from ..training.vram_probe import Guard
    j=read(path);root=Path(j["root"]);deterministic()
    if sha(j["weights"])!=j["weights_sha"]:raise ValueError("official weights changed")
    ctx=SimpleNamespace(run=read(Path(j["v2"])/"run.json"),weights=Path(j["weights"]),checkpoints={"p4_v2":Path(j["checkpoint"])},
        ck_sha={"p4_v2":j["ck_sha"]},allowed={d:set(map(pair_key,v)) for d,v in j["cohorts"].items()},
        data_root=Path(j["data_root"]),texturepoor_root=Path(j["texturepoor_root"]))
    guard=Guard(j["cap"],root/"repeat_memory.json")
    try:
        model=native.load_model(ctx,"p4_v2");rows=[]
        from experiments.ccs_slim_v2_repro_audit.audit.solver import solve,equal
        for d,records in j["cohorts"].items():
            for r in records:
                guard.check()
                f=pair_path(root/"native",d,r)
                a=read(f)["payload"]["row"];b,meta=load(ctx,d,r,1216)
                out=infer(model,b,d=="md");x=native.extract(out,meta)
                same={k:fingerprint(v)==a["matches_hash"][k] for k,v in x.items()}
                with np.load(f.with_suffix(".npz")) as cached:
                    pose=solve(a["meta"],cached["p"],cached["q"],66)
                expected=[a["rotation_error"],a["translation_error"]] if a["solver_status"]=="ok" else None
                ok=equal(expected,pose)
                if not ok or not all(same.values()):raise ValueError(f"cross-process or replay mismatch: {r['pair_id']}, {same}")
                rows.append(dict(pair_id=r["pair_id"],direction="0to1",hashes=same,cached_pose_equal=ok))
                del b,out
        write(root/"independent_process.json",dict(pid=os.getpid(),solver_seed=66,atol_deg=1e-7,rows=rows,status="PASS"))
    finally:guard.close()


def zero_training(ctx,a,guard):
    root=ctx.folder/"frozen_routes"
    plans=[("K16",16,"fixed",0),("K8",8,"fixed",0),("adaptive",None,"adaptive",0)]
    plans += [(f"random_{i}",None,"random",i) for i in range(1 if ctx.scope=="smoke" else 3)]
    plans += [("K6",6,"fixed",0),("K12",12,"fixed",0)]
    for label,k,policy,seed in plans:
        cfg=model_config(a,label,policy,fixed=k,seed=seed)
        key=digest([ctx.base,label,cfg,ctx.ck_sha["p4_v2"]])
        model=frozen(ctx,cfg);mechanism=label in ("K6","K12")
        folder=root/label
        evaluate(ctx,a,model,label,1216,folder,key,guard,domains=("md",) if mechanism else ("md","tp"),mechanism=mechanism)
        if not mechanism:benchmark(ctx,a,model,label,folder/"speed",key,guard)
        del model;reset()
    detail=[]
    for r in ctx.cohorts["md"]:
        grids=[np.load(pair_path(root/k,"md",r).with_suffix(".grid.npz")) for k in ("K6","K12")]
        try:
            x,y=grids
            for field in ("source","target","entropy","source_block"):
                if not np.array_equal(x[field],y[field]):raise ValueError("mechanism denominator or entropy changed")
            if not np.array_equal(x["flags"]&1,y["flags"]&1):raise ValueError("texture split changed")
            for lo,hi in ((0,.5),(.5,.75),(.75,.9),(.9,1.000001)):
                for band in (0,1):
                    keep=(x["entropy"]>=lo)&(x["entropy"]<hi)&((x["flags"]&1)==band)
                    success=[(z["flags"]&32)!=0 for z in grids]
                    halo=[((z["flags"]&2)!=0)&((z["flags"]&4)!=0) for z in grids]
                    rescued=keep&~success[0]&success[1];lost=keep&success[0]&~success[1]
                    new=keep&~x["block"]&y["block"]
                    detail.append(dict(pair_id=r["pair_id"],route="predicted",entropy_low=lo,entropy_high=min(1,hi),band="LT" if band else "Other",
                       den=int(keep.sum()),source_blocks=len(np.unique(x["source_block"][keep])),new_correct_block_cells=int(new.sum()),
                       new_correct_unique_source_blocks=len(np.unique(x["source_block"][new])),retained_halo_new=int((keep&~halo[0]&halo[1]).sum()),
                       rescued=int(rescued.sum()),lost=int(lost.sum()),net=int(rescued.sum()-lost.sum())))
        finally:
            for x in grids:x.close()
    csvfile(root/"md_mechanism.csv",detail)


if __name__=="__main__":repeat(Path(sys.argv[1]))
