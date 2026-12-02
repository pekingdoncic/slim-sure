"""Bind one run to approved development inputs, exact weights, code, settings and hardware."""
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
from .protocol import *


def real_data(root_md,root_tp,cohorts):
    import numpy as np
    from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import index_path,metadata,resolve_image
    hashes={}
    def add(path):
        path=Path(path).resolve(strict=True)
        if str(path) not in hashes:
            hashes[str(path)]=sha(path)
        return hashes[str(path)]
    previous=None
    for row in sorted(cohorts["md"],key=lambda r:r["index"]):
        index=index_path(root_md,row["index"])
        actual=add(index)
        official=root_md/"index/scene_info_0.1_0.7"/row["index"]
        if add(official)!=row["index_sha"]:
            raise ValueError(f"official development index hash mismatch: {official}")
        # The native loader uses the no-SfM derivative of this verified index.
        # Bind its bytes and the original images, depth, intrinsics and ordered frames.
        if index!=previous:
            ref=np.load(official,allow_pickle=True)
            if isinstance(ref,np.ndarray):ref=ref.item()
            previous=index
        info=metadata(index)
        if list(ref["pair_infos"][row["ordinal"]][0])!=list(row["frame_indices"]):
            raise ValueError("frozen MegaDepth frame order mismatch")
        for side,i in enumerate(row["frame_indices"]):
            for key in ("intrinsics","poses"):
                if not np.allclose(info[key][i],ref[key][i],rtol=0,atol=1e-7):
                    raise ValueError("derived development calibration mismatch")
            if Path(str(info["image_paths"][i])).name!=Path(row[f"frame{side}"]).name:
                raise ValueError("development image identity mismatch")
        for i in row["frame_indices"]:
            for key in ("image_paths","depth_paths"):
                add(resolve_image(root_md/"train",info[key][i]))
    for row in cohorts["tp"]:
        poses=[]
        for i in (0,1):
            parts=Path(row[f"image{i}"]).parts[-4:]
            if parts[0]!=row["scene"] or parts[0] not in TP_SCENES or parts[2]!="images":
                raise ValueError("unregistered Texture-Poor image")
            im=root_tp.joinpath(*parts)
            add(im)
            kp=im.parents[1]/"intrins"/(im.stem+".txt")
            pose=im.parents[1]/"poses"/(im.stem+".txt")
            add(kp);add(pose)
            if not np.allclose(np.loadtxt(kp),row[f"K{i}"],rtol=1e-8,atol=1e-6):
                raise ValueError(f"frozen camera mismatch: {im.name}")
            poses.append(np.loadtxt(pose))
        if not np.allclose(poses[1]@np.linalg.inv(poses[0]),row["T_0to1"],atol=2e-6):
            raise ValueError("frozen relative pose mismatch")
    return hashes


def build(args):
    import torch,cv2,numpy as np
    from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import threshold
    from .eval_external_baselines import resolve as external_paths
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    root=root_path(args.repo_root)
    e=root/"experiments"
    v2=Path(args.v2_run_dir or e/"ccs_slim_v2/reports/medium"/V2).resolve()
    v1=Path(args.v1_run_dir or e/"lowtex_pro5000_hr_aug/reports/medium"/V1).resolve()
    state=read(v2/"run.json"); old=read(v1/"progress.json")
    if state["run_id"]!=V2 or state["status"] not in ("COMPLETE","COMPLETE_WITH_GAPS") or old["run_id"]!=V1:
        raise ValueError("wrong frozen training runs")
    science=state["science"]
    def mapped(raw,local):
        return local if local.exists() else Path(raw)
    md=Path(args.data_root or mapped(science["data_root"],root/"data/megadepth")).resolve()
    tp=Path(args.texturepoor_root or mapped(science["texturepoor_root"],root/"data/TexturePoorSfM_dataset")).resolve()
    weights=mapped(science["weights"],root/"ckpt"/Path(science["weights"]).name)
    freeze=read(v1/"model_freeze.json")
    selected=read(v2/"selection.json")
    v2out=mapped(state["output"],e/"ccs_slim_v2/outputs/medium"/V2)
    v1out=e/"lowtex_pro5000_hr_aug/outputs/medium"
    checkpoints={};ck_sha={}
    for name in ("p3_v2","p4_v2","P1","P2","P3"):
        if name in selected:
            spec=selected[name]; ck=mapped(spec["path"],v2out/name/"R1216/checkpoint_best.ckpt")
            if spec["identity"]!=state["identity"]:raise ValueError("selected identity mismatch")
        else:
            spec=freeze.get("models",{}).get(name,{})
            ck=mapped(spec.get("checkpoint",""),v1out/name/V1/"R1216/checkpoint_best.ckpt")
        checkpoints[name]=ck
        ck_sha[name]=sha(ck) if ck.is_file() else None
        if (ck_sha[name] or name in selected) and ck_sha[name]!=spec.get("sha256"):
            raise ValueError(f"selected checkpoint mismatch for {name}")
    cohorts,manifests=load_cohorts(root,args.mode)
    data=real_data(md,tp,cohorts)
    protocol=read(HERE/"configs/protocol.json")
    code=sources(root)
    solver=root/"utils/metrics.py"
    if sha(solver)!=science["solver_sha"] or sha(weights)!=science["weights_sha"]:
        raise ValueError("historical solver or initialization mismatch")
    digest_sources={name:sha(v2/name) for name in ("final_comparison.csv","selection.json","calibration/texture_R1216.json")}
    historical_targets={}
    for label in ("p4_v2","P3"):
        folder=(v2out/label if label=="p4_v2" else v1out/label/V1)/"R1216"
        for domain in DOMAINS.values():
            f=folder/"selected"/(domain+".json")
            if f.is_file():
                info=read(f); table=folder/info.get("pair_records",f"selected/{domain}_pairs.jsonl")
                if folder.resolve() not in table.resolve().parents:raise ValueError("pair ledger outside development stage")
                for s in (f,table):
                    if s.is_file():historical_targets[str(s)]=sha(s)
    external=external_paths(args,root)
    hardware=dict(gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),name=torch.cuda.get_device_name(0),
                  uuid=str(torch.cuda.get_device_properties(0).uuid),torch=torch.__version__,cuda=torch.version.cuda,
                  opencv=cv2.__version__,numpy=np.__version__,python=sys.version,deterministic=torch.are_deterministic_algorithms_enabled(),cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    identity=dict(version=protocol["version"],mode=args.mode,v2=state["identity"],v1=freeze["identity"],
                  protocol=digest(protocol),code=digest(code),commit=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip(),
                  checkpoint_sha=ck_sha,weights_sha=sha(weights),manifest_sha=manifests,data_sha=digest(data),
                  order={k:digest([pair_key(r) for r in rows]) for k,rows in cohorts.items()},solver_sha=sha(solver),
                  baseline=digest([digest_sources,historical_targets]),external=external,hardware=hardware,skip_external=args.skip_external,
                  settings=dict(k=protocol["ks"],threshold_multipliers=protocol["multipliers"],top_n=protocol["top_n"]))
    return SimpleNamespace(root=root,mode=args.mode,run=state,freeze=freeze,v1=v1,v2=v2,v2out=v2out,v1out=v1out,
                           cohorts=cohorts,allowed={k:set(map(pair_key,v)) for k,v in cohorts.items()},weights=weights,
                           ck_sha=ck_sha,checkpoints=checkpoints,external=external,protocol=protocol,data_root=md,texturepoor_root=tp,
                           texture=threshold(v2/"calibration",1216),identity=digest(identity),details=identity,code=code,data=data,
                           history=historical(v2),skip_external=args.skip_external)


def runtime_dir(ctx,resume):
    base=HERE/"reports"/ctx.mode
    base.mkdir(parents=True,exist_ok=True)
    if resume:
        for p in sorted(base.glob("*/identity.json"),reverse=True):
            try:
                if read(p)["identity"]==ctx.identity:return p.parent
            except (OSError,ValueError,KeyError):pass
    tag=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")+"_"+ctx.identity[:8]
    d=base/tag;d.mkdir()
    write(d/"identity.json",dict(identity=ctx.identity,**ctx.details))
    write(d/"data_hashes.json",ctx.data);write(d/"source_hashes.json",ctx.code)
    write(d/"protocol.json",ctx.protocol)
    write(d/"cohort.json",{k:[dict(scene=s,pair_id=i) for s,i in map(pair_key,rows)] for k,rows in ctx.cohorts.items()})
    return d
