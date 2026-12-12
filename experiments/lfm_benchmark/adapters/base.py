import os
from pathlib import Path
import sys
from access_policy import PLAN, registered
from common import BASE, ROOT, config, digest, inside, read_json, safe_name, sha

def interpreter(local,method,entry):
    explicit=local.get("interpreters",{}).get(method)
    entry=str(inside(entry))
    if explicit: return [str(Path(explicit).resolve(strict=True)), "-B",entry]
    env=local.get("conda_envs",{}).get(method,config("methods")["methods"][method]["environment"])
    return ["conda","run","--no-capture-output","-n",safe_name(env),"python","-B",entry]

def gpu_rows(inventory):
    import csv
    if any(inventory[k]["rc"]!=0 for k in ("devices","jobs")): return []
    occupied={r[0].strip() for r in csv.reader(inventory["jobs"]["stdout"].splitlines()) if r}
    rows=[]
    for r in csv.reader(inventory["devices"]["stdout"].splitlines()):
        idx,uuid,name,driver,total,free,util=[s.strip() for s in r]
        rows.append(dict(index=int(idx),uuid=uuid,name=name,driver=driver,total=int(total),free=int(free),
                         utilization=int(util),idle=uuid not in occupied and int(util)==0 and int(free)>12*1024))
    return rows

def method_assignments(methods, devices):
    if not devices: raise ValueError("no allocated devices")
    return {name:devices[i%len(devices)] for i,name in enumerate(methods)}

def partitions(rows,world=2):
    if world not in (1,2): raise ValueError("supported world sizes: 1, 2")
    return [rows[rank::world] for rank in range(world)]

def endpoint(wh,active,canvas,*,padding=(0,0,0,0),crop=(0,0),half_pixel=True):
    w,h=wh
    aw,ah=active
    sx,sy=aw/w,ah/h
    x=padding[0]-crop[0]+(sx/2 if half_pixel else 0)
    y=padding[1]-crop[1]+(sy/2 if half_pixel else 0)
    return dict(original_wh=list(wh),input_wh=list(canvas),active_wh=list(active),scale_xy=[sx,sy],
                crop_xy=list(crop),padding_ltrb=list(padding),valid_xyxy=[padding[0],padding[1],padding[0]+aw,padding[1]+ah],
                original_center="OpenCV integer",input_center="n+0.5" if half_pixel else "n",
                T_original_to_input=[[sx,0,x],[0,sy,y],[0,0,1]])

def project(points,matrix):
    import numpy as np
    p=np.asarray(points,dtype=np.float64).reshape(-1,2)
    q=np.c_[p,np.ones(len(p))]@np.asarray(matrix).T
    return q[:,:2]/q[:,2:3]

def cache_root(infer):
    if len(infer)!=64 or any(c not in "0123456789abcdef" for c in infer): raise ValueError("invalid inference hash")
    return inside(BASE/"cache_matches"/"tp"/PLAN/"s832"/infer)

def source_identity():
    files=["src/slim.py","src/recurrent_refinement.py","src/reliability.py","src/texture_budget.py","configs/cfg_outdoor_test.py",
           "experiments/ccs_slim_tp300_probe/tpmodel.py","experiments/lowtex_pro5000_hr_aug/data/pad32_adapter.py",
           "experiments/lowtex_pro5000_hr_aug/evaluation/eval_hr.py","experiments/ccs_slim_v2_diag/diag/native.py",
           "experiments/ccs_slim_v3/evaluation/kernel_registry.py"]
    files+= [str(p.relative_to(ROOT)) for p in sorted((ROOT/"src/backbone").glob("**/*.py"))]
    files+= [str((BASE/p).relative_to(ROOT)) for p in ("adapters/infer_slim.py","adapters/base.py","eval_pipelines/cache_io.py")]
    return {p:sha(registered(ROOT,p)) for p in files}

def inference_spec(access,out,devices):
    from importlib import metadata
    from access_policy import OFFICIAL_SHA
    method=config("methods")["methods"]["s832"]
    weight=registered(access.roots["weights"],method["checkpoint"])
    if sha(weight)!=OFFICIAL_SHA: raise ValueError("official weight digest mismatch")
    snapshot=read_json(inside(out/"environment.json"))
    exe=access.local.get("interpreters",{}).get("s832",sys.executable)
    env=snapshot["dependencies"][exe]
    supplemental=inside(out/"dependency_checks.json")
    if supplemental.exists():
        receipt=read_json(supplemental)[exe]
        if receipt.get("blocker")=="PENDING_SERVER_GPU":
            env["mamba_ssm"]=dict(status="NOT_VERIFIED",blocker="PENDING_SERVER_GPU",details={"version":receipt["mamba_distribution"]["stdout"]})
    modules=("torch","cv2","triton","mamba_ssm","numpy")
    for k in modules:
        allowed=env[k]["status"]=="VERIFIED_IMPORT" or (k=="mamba_ssm" and env[k].get("blocker")=="PENDING_SERVER_GPU" and env[k].get("details",{}).get("version"))
        if not allowed: raise RuntimeError("unverified model environment "+k)
    images={}
    for r in access.manifest["rows"]:
        images[r["id"]]=[sha(p) for p in access.images(r)]
    history=registered(ROOT,"experiments/ccs_slim_tp300_probe/runtime/S832_fp16_choices.json")
    import subprocess
    from common import sandbox_env
    params="import sys;sys.path.insert(0,sys.argv[1]);from configs.cfg_outdoor_test import get_cfg_defaults;print(get_cfg_defaults().MODEL.dump(),end='')"
    work=inside(BASE/"work"/out.name/"config_probe")
    env_probe=sandbox_env(work)
    cfg=subprocess.run([exe,"-B","-c",params,str(ROOT)],env=env_probe,cwd=work,capture_output=True,text=True,timeout=30,check=True).stdout
    return dict(method=method,expanded_model_config=cfg,sources=source_identity(),weights_sha=OFFICIAL_SHA,manifest=access.manifest["sha256"],
                image_sha=images,environment={k:env[k]["details"] for k in modules},python=str(Path(exe).resolve()),
                hardware=sorted(set((d["name"],d["driver"]) for d in devices)),
                kernel_registry=sha(history) if history.is_file() else None,
                execution=dict(deterministic=True,cublas=":4096:8",tf32=False,cudnn_benchmark=False,autocast="float16",
                               padding="right_bottom",model_output="inference_scale",coordinates="xy_original",seed=66))
