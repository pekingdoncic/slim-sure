import collections
import importlib.util
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from access_policy import Access, OFFICIAL_SHA, POLICY, dataset_root, registered
from common import BASE, ROOT, atomic, config, digest, dump, inside, log, sandbox_env, sha, table

def command(argv,env=None,work=None):
    try:
        proc=subprocess.run(argv,cwd=work,env=env,text=True,capture_output=True,timeout=70)
        return dict(argv=list(map(str,argv)),rc=proc.returncode,stdout=proc.stdout.strip(),stderr=proc.stderr[-1500:].strip())
    except (OSError,subprocess.TimeoutExpired) as e:
        return dict(argv=list(map(str,argv)),rc=None,stdout="",stderr=str(e))

def gpu_inventory():
    return {k:command(["nvidia-smi","--query-"+query,"--format=csv,noheader,nounits"])
            for k,query in (("devices","gpu=index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu"),
                            ("jobs","compute-apps=gpu_uuid,pid,used_gpu_memory"))}

def reference_names(path):
    with path.open("rb") as f:
        size=os.fstat(f.fileno()).st_size
        def count():
            return struct.unpack("<Q",f.read(8))[0]
        n=count()
        if n>size//73: raise ValueError("invalid COLMAP record count")
        names=[]
        for _ in range(n):
            f.seek(64,1)
            name=bytearray()
            while True:
                char=f.read(1)
                if char==b"\0": break
                if not char or len(name)>4096: raise ValueError("invalid COLMAP image name")
                name+=char
            names.append(name.decode("utf8"))
            observations=count()
            if observations>(size-f.tell())//24: raise ValueError("truncated COLMAP observations")
            f.seek(observations*24,1)
        if f.tell()!=size: raise ValueError("trailing bytes in images.bin")
        return names

def integrity(access,out):
    import cv2
    cv2.setNumThreads(1)
    summary=[]
    bad=[]
    detail=[]
    for group,target in (("Day",824),("Night",191),("Reference",None)):
        path=access.aachen_manifest(group)
        row=dict(group=group,expected=target,listed=None,unique=None,duplicates=None,missing=None,zero=None,decode_failed=None,valid=None,status="UNKNOWN",index=str(path))
        try:
            names=reference_names(path) if group=="Reference" else [s.split()[0] for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip() and not s.lstrip().startswith("#")]
            freqs=collections.Counter(names)
            paths={name:access.aachen_image(name,freqs) for name in freqs}
            row.update(expected=len(names) if target is None else target,listed=len(names),unique=len(freqs),duplicates=len(names)-len(freqs),missing=0,zero=0,decode_failed=0,valid=0)
            for name,image in paths.items():
                if not image.is_file(): state="missing"
                elif image.stat().st_size==0: state="zero"
                else:
                    try: state="valid" if cv2.imread(str(image),cv2.IMREAD_COLOR) is not None else "decode_failed"
                    except cv2.error: state="decode_failed"
                row[state]+=1
                record=dict(group=group,name=name,status=state,occurrences=freqs[name])
                detail.append(record)
                if state!="valid" or freqs[name]!=1: bad.append(record)
            row["status"]="PASS" if row["valid"]==row["expected"] and not row["duplicates"] and row["valid"]==len(names) else "INCOMPLETE"
        except (OSError,ValueError,struct.error) as exc: row["reason"]=str(exc)
        summary.append(row)
    table(out/"aachen_integrity.csv",summary,list(summary[0]))
    table(out/"aachen_missing.csv",bad,["group","name","status","occurrences"])
    table(out/"aachen_files.csv",detail,["group","name","status","occurrences"])
    return summary

PROBE = """import importlib, json, platform, sys
name=sys.argv[1]
if name=="selective_scan_cuda": import torch
m=importlib.import_module(name)
r={'version':str(getattr(m,'__version__','unknown')),'module':str(getattr(m,'__file__','built-in'))}
if name=='torch':
 r.update(cuda=m.version.cuda,cudnn=m.backends.cudnn.version(),python=platform.python_version())
if name=='cv2': r['build']=m.getBuildInformation()
print(json.dumps(r))"""

def audit(out,access):
    work=inside(BASE/"work"/out.name/"audit")
    env=sandbox_env(work)
    interpreters=access.local.get("audit_interpreters",[sys.executable])
    deps={}
    for exe in interpreters:
        info={}
        for name in ("numpy","cv2","h5py","pytest","torch","triton","mamba_ssm","selective_scan_cuda","causal_conv1d","pycolmap","hloc"):
            r=command([exe,"-B","-c",PROBE,name],env,work)
            r["status"]="VERIFIED_IMPORT" if r["rc"]==0 else ("MISSING" if ("No module named '"+name+"'") in r["stderr"] else "INCOMPATIBLE")
            if name=="mamba_ssm" and "0 active drivers" in r["stderr"]:
                v=command([exe,"-B","-c","from importlib.metadata import version; print(version('mamba-ssm'))"],env,work)
                r.update(status="NOT_VERIFIED",blocker="PENDING_SERVER_GPU",details={"version":v["stdout"],"cpu_probe":"Triton requires a visible device"})
            if r["rc"]==0: r["details"]=json.loads(r.pop("stdout").splitlines()[-1])
            info[name]=r
        deps[exe]=info
    gpu=gpu_inventory()
    canonical={k:str(v) for k,v in access.roots.items()}
    data={k:{"root":str(dataset_root(k,access.roots,access.local)),"exists":dataset_root(k,access.roots,access.local).is_dir(),"execution":"NOT_RUN"} for k in config("datasets")["datasets"]}
    weight=registered(access.roots["weights"],"megadepth_19epochs.ckpt")
    assets={}
    for k,spec in config("methods")["environment_candidates"].items():
        repo=registered(access.roots["repos"],spec["repo"])
        assets[k]=dict(path=str(repo),exists=repo.is_dir(),env_candidate=spec.get("env"),status="NOT_VERIFIED" if repo.is_dir() else "MISSING")
    conda=Path.home()/".conda/environments.txt"
    resources=dict(host=platform.node(),kernel=platform.release(),repo=str(ROOT),commit=command(["git","-C",str(ROOT),"rev-parse","HEAD"])["stdout"],
                   python=sys.executable,policy=POLICY,roots=canonical,data=data,assets=assets,gpu=gpu,
                   disk_free_bytes=shutil.disk_usage(BASE).free,conda=conda.read_text().splitlines() if conda.is_file() else [],
                   colmap=shutil.which("colmap"),dependencies=deps,visibility=os.environ.get("CUDA_VISIBLE_DEVICES","unrestricted"),
                   weights=dict(path=str(weight),sha256=sha(weight) if weight.is_file() else None,expected=OFFICIAL_SHA))
    dump(out/"environment.json",resources)
    aachen=integrity(access,out)
    manifest=access.manifest
    dump(out/"smoke_manifest.json",manifest)
    saved=inside(BASE/"manifests/tp_dev_smoke9.json")
    if saved.exists() and json.loads(saved.read_text())!=manifest: raise ValueError("frozen manifest changed")
    if not saved.exists(): dump(saved,manifest)
    ref=["src/slim.py","configs/cfg_outdoor_test.py","utils/metrics.py","experiments/ccs_slim_tp300_probe/tpmodel.py","experiments/ccs_slim_tp300_probe/tpcompute.py",
         "experiments/ccs_slim_v3_prosac_probe/science.py","experiments/ccs_slim_v3_prosac_probe/archive.py","experiments/ccs_slim_v2_diag/diag/native.py","experiments/ccs_slim_v3/evaluation/kernel_registry.py","experiments/lowtex_pro5000_hr_aug/data/pad32_adapter.py","experiments/lowtex_pro5000_hr_aug/evaluation/eval_hr.py"]
    identity=dict(host=resources["host"],commit=resources["commit"],interpreter=sys.executable,reference_source_sha256={p:sha(registered(ROOT,p)) for p in ref},
                  dependencies="environment.json",weight=resources["weights"],manifest_sha256=manifest["sha256"],policy=POLICY)
    dump(out/"identity.json",identity)
    protocols=config("protocols")
    dump(out/"protocol.json",dict(config=protocols,sha256=digest(protocols)))
    lines=["# 服务器盘点",f"主机 {resources['host']}，仓库 {ROOT}，提交 {resources['commit']}。",f"解释器 {sys.executable}。磁盘剩余 {resources['disk_free_bytes']} 字节。",
           "## GPU",gpu["devices"]["stdout"],"计算进程",gpu["jobs"]["stdout"],"## 数据根"]
    lines += [f"- {k} {v['root']}，存在 {v['exists']}，正式任务 NOT_RUN。" for k,v in data.items()]
    lines += ["## Aachen 完整性"]+[f"- {r['group']} 有效 {r['valid']} / {r['expected']}，缺失 {r['missing']}，零字节 {r['zero']}，解码失败 {r['decode_failed']}。" for r in aachen]
    lines += ["## 环境"]+[f"- {exe}　"+", ".join(k+" "+v["status"]+" "+v.get("details",{}).get("version","") for k,v in items.items()) for exe,items in deps.items()]
    lines += ["## 第三方仓库"]+[f"- {k}　{a['status']}　{a['path']}" for k,a in assets.items()]
    lines += ["完整 OpenCV 构建、Conda 列表、权重摘要及逐项子进程回执见 [environment.json](environment.json)。"]
    atomic(out/"inventory.md","\n\n".join(lines)+"\n")
    return dict(gpu=gpu["devices"]["stdout"],aachen=aachen,smoke_count=len(manifest["rows"]))
