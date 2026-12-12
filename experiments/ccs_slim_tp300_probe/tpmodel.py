"""Locate offline external baselines and generate missing original-coordinate matches on one GPU."""
import argparse
import contextlib
import inspect
import os
import shutil
import subprocess
import textwrap
import time
import types
from tpbase import *

def external_specs(args):
    result={}
    for name,folder in (("RoMa","romatch"),("LoMa","loma")):
        key=name.upper()
        candidates=[]
        explicit=getattr(args,key.lower()+"_dir",None) or os.getenv(key+"_DIR")
        if explicit:
            candidates.append(Path(explicit).expanduser())
        for parent in (ROOT/"external",ROOT/"third_party",ROOT/"baselines",ROOT.parent,ROOT.parent/"git_repos",Path.home()/"projects",Path.home()/".cache/torch/hub"):
            if parent.is_dir():
                candidates.extend(p for p in parent.iterdir() if p.is_dir() and (folder in p.name.lower() or name.lower() in p.name.lower()))
        repo=next((x.resolve() for x in candidates if x.is_dir() and any(y.exists() for y in (x/folder,x/"src"/folder,x/"setup.py",x/"pyproject.toml"))),None)
        wenv=os.getenv(key+"_WEIGHTS")
        weights=[Path(wenv).expanduser()] if wenv else []
        if repo:
            for parent in (repo/"weights",repo/"checkpoints",repo/"ckpt",repo/"pretrained",repo,Path.home()/".cache"/"torch"/"hub"/"checkpoints"):
                if parent.is_dir():
                    weights.extend(sorted(p for p in parent.iterdir() if p.suffix in (".pth",".pt",".ckpt") and (repo in p.parents or name.lower() in p.name.lower())))
        weight=next((p.resolve() for p in weights if p.is_file()),None)
        penv=os.getenv(key+"_PYTHON")
        interpreters=([Path(penv)] if penv else [Path.home()/"miniconda3"/"envs"/name.lower()/"bin/python",Path(sys.executable)])
        interpreter=next((p for p in interpreters if p.is_file() and os.access(p,os.X_OK)),None)
        hook=os.getenv(key+"_ADAPTER")
        possible=[Path(hook)] if hook else [ROOT/"experiments/phase_b"/(name.lower()+"_adapter.py"),ROOT/"external/phase_b"/(name.lower()+"_adapter.py")]
        adapter=next((p.resolve() for p in possible if p.is_file()),None)
        missing=[]
        if not repo: missing.append("官方源码目录")
        if not weight: missing.append("本地官方主权重")
        if not interpreter: missing.append("可执行推理环境")
        if hook and not adapter: missing.append("指定适配器")
        result[name]=dict(status="SKIPPED" if missing else "READY",missing=missing,repo=str(repo) if repo else None,
            weights=str(weight) if weight else None,weight_sha=sha(weight) if weight else None,python=str(interpreter) if interpreter else None,
            adapter=str(adapter) if adapter else None,adapter_entry=str(adapter or BASE/"tpmodel.py"),searched=[str(p) for p in candidates],
            retry=f"{key}_WEIGHTS=/absolute/weights {key}_PYTHON=/absolute/env/bin/python bash experiments/ccs_slim_tp300_probe/scripts/run_tp300_probe.sh --mode full --run-id tp300_full_01 --resume --{name.lower()}-dir /absolute/{name}")
    return result

def patched_norm(model):
    func=type(model)._coarse_match_norm_clue
    src=textwrap.dedent(inspect.getsource(func))
    for side in (0,1):
        old=f"norm{side}[b].max() * 0.65"
        check(src.count(old)==1,"official norm cutoff site changed")
        src=src.replace(old,f"norm{side}[b].max() * 0.30")
    # Count after native statistical fallback as well as after primary pruning.
    lines=[]
    for line in src.splitlines():
        if line.strip().startswith("min_len = min(candidate_i"):
            indent=line[:len(line)-len(line.lstrip())]
            lines.append(indent+'data.setdefault("tp_norm_counts", []).append([int(mask0[b].sum()) if mask0 is not None else norm0[b].numel(), int(mask1[b].sum()) if mask1 is not None else norm1[b].numel(), candidate_i.numel(), candidate_j.numel()])')
        lines.append(line)
    check(any("tp_norm_counts" in line for line in lines),"count instrumentation")
    ns=dict(inspect.unwrap(func).__globals__)
    exec(compile("\n".join(lines),str(BASE/"tpmodel.py"),"exec"),ns)
    model._coarse_match_norm_clue=types.MethodType(ns[func.__name__],model)
    return digest(src)

def environment_guard():
    import torch
    import random
    random.seed(66);np.random.seed(66);torch.manual_seed(66)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    free,total=torch.cuda.mem_get_info()
    alloc=min(42*1024**3,free-12*1024**3)
    check(alloc>0,"GPU reserve unavailable")
    torch.cuda.set_per_process_memory_fraction(alloc/total,0)
    return torch

def match_paths(out,model,r):
    p=out/"forward"/model/(pairkey(r)+".npz")
    return p,p.with_suffix(".json")

def emit_match(out,model,r,arrays,identity,extra):
    p,j=match_paths(out,model,r)
    npout(p,arrays)
    dump(j,dict(pair_id=r["pair_id"],scene=str(r["scene"]),forward_identity=identity,blob_sha=sha(p),**extra))

def s832(req):
    root=Path(req["out"]);rows=req["rows"]
    sys.path.insert(0,str(ROOT))
    import cv2
    torch=environment_guard()
    from configs.cfg_outdoor_test import get_cfg_defaults
    from src.slim import SLiM
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
    from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload
    from experiments.ccs_slim_v2_diag.diag.native import extract
    from experiments.ccs_slim_v3.evaluation.kernel_registry import training_kernels
    cfg=get_cfg_defaults()
    model=SLiM(cfg.MODEL)
    checkpoint=ROOT/"ckpt/megadepth_19epochs.ckpt"
    check(sha(checkpoint)==OFFSHA,"S832 official checkpoint")
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)["state_dict"]
    model.load_state_dict(dict(state),strict=True)
    del state
    model.eval().cuda()
    patch=patched_norm(model)
    check(abs(model.coarse_match_thres-.1)<1e-8,"Norm is independent of coarse threshold")
    runtime=dict(weights=OFFSHA,model=sha(ROOT/"src/slim.py"),config=sha(ROOT/"configs/cfg_outdoor_test.py"),patch=patch,
        coarse_thr=float(model.coarse_match_thres),rru=int(model.refine_iters),side=832,norm=.30,fp16=True,eval=True,batch=1,
        pad="bottom/right",torch=str(torch.__version__),opencv=cv2.__version__,gpu=str(torch.cuda.get_device_properties(0).uuid),
        deterministic=torch.are_deterministic_algorithms_enabled(),cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],protocol=req["protocol"])
    identity=digest(runtime)
    dump(root/"S832_forward_identity.json",dict(identity=identity,**runtime))
    kt=BASE/"runtime"/"S832_fp16_choices.json"
    kt.parent.mkdir(parents=True,exist_ok=True)
    repeated=set(req["repeat"])
    def forward(r):
        images=[cv2.imread(str(ROOT/r["image"+str(i)]),cv2.IMREAD_GRAYSCALE) for i in (0,1)]
        check(all(im is not None and list(im.shape[::-1])==r["wh"+str(i)] for i,im in enumerate(images)),"image dimensions")
        inputs,plans=prepare(images,[np.eye(3)]*2,832,valid_1216=1200)
        data=upload(inputs)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            model(data)
            raw=extract(data,{"plans":plans})
        torch.cuda.synchronize()
        counts=data["tp_norm_counts"]
        check(len(counts)>=1,"missing norm audit")
        return {k:raw[k] for k in ("p","q","score")},dict(ms=1000*(time.perf_counter()-start),peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
           count_valid=counts[0][:2],count_after_cut=counts[0][2:],count_after_fallback=counts[-1][2:],
           active_wh=[[p.rw,p.rh] for p in plans],original_wh=[r["wh0"],r["wh1"]])
    with training_kernels(kt,identity):
        seen=[]
        for r in rows:
            p,j=match_paths(root,"S832",r)
            hashes=[sha(ROOT/r["image"+str(i)]) for i in (0,1)]
            if j.is_file() and p.is_file():
                saved=read(j)
                if saved.get("forward_identity")==identity and saved.get("image_sha")==hashes and saved["blob_sha"]==sha(p):
                    if r["pair_id"] in repeated:
                        seen.append((r["pair_id"],saved["repeat_equal"]))
                    continue
            a,g=forward(r)
            repeat=None
            if r["pair_id"] in repeated:
                b,_=forward(r)
                repeat=all(np.array_equal(a[k],b[k]) for k in a)
                check(repeat,"stratified forward mismatch "+r["pair_id"])
                seen.append((r["pair_id"],repeat))
            emit_match(root,"S832",r,a,identity,dict(**g,repeat_equal=repeat,image_sha=hashes))
    dump(root/"S832_determinism.json",dict(repeats=seen,kernel_registry_sha=sha(kt),kernel_registry=str(kt),runtime=runtime))
    check(len(seen)==len(repeated) and all(x[1] for x in seen),"stratified repeats missing")

def ext_forward(req):
    import cv2
    from PIL import Image
    from urllib.parse import urlparse
    spec=req["spec"]; name=req["model"]; repo=Path(spec["repo"]);weight=Path(spec["weights"])
    sys.path[:0]=[str(repo),str(repo/"src")]
    torch=environment_guard()
    def local_weight(url,*args,**kw):
        basename=kw.get("file_name") or Path(urlparse(url).path).name
        candidates=[p for p in (weight.parent/basename,repo/"weights"/basename,Path.home()/".cache/torch/hub/checkpoints"/basename) if p.is_file()]
        if name=="LoMa" and url==preset.weights_url:
            candidates.insert(0,weight)
        if not candidates:
            raise FileNotFoundError("missing local official component "+basename)
        return torch.load(candidates[0],map_location=kw.get("map_location","cpu"))
    torch.hub.load_state_dict_from_url=local_weight
    if name=="LoMa":
        from loma import LoMa
        from loma.loma import LoMaB
        preset=LoMaB()
        model=LoMa(preset).eval().cuda()
    else:
        from romatch import roma_outdoor
        model=roma_outdoor(device="cuda",weights=torch.load(weight,map_location="cpu")).eval()
    for r in req["rows"]:
        ims=[str(ROOT/r["image"+str(i)]) for i in (0,1)]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.inference_mode():
            if name=="LoMa":
                ims=[torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2,0,1)[None].float().cuda()/255 for p in ims]
                p,q=model.match(*ims)[:2]; score=None
            else:
                warp,certainty=model.match(*ims,device="cuda")
                matches,score=model.sample(warp,certainty)
                w,h=r["wh0"];v,u=r["wh1"]
                p,q=model.to_pixel_coordinates(matches,h,w,u,v)
        torch.cuda.synchronize()
        array=lambda x: x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        a=dict(p=array(p).reshape(-1,2).astype(float),q=array(q).reshape(-1,2).astype(float))
        a["score"]=array(score).reshape(-1) if score is not None else np.full(len(a["p"]),np.nan,np.float32)
        emit_match(Path(req["out"]),name,r,a,digest(spec),dict(ms=(time.perf_counter()-start)*1000,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,coordinates="original_pixel"))

def querygpu(gpu):
    cm=["nvidia-smi","-i",str(gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"]
    return int(subprocess.check_output(cm,text=True).strip())

def launch_forward(out,m,rows,args,protocol,spec=None):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","parent leaked GPU")
    # Strip all pose/intrinsics labels from model worker requests.
    feed=[{k:r[k] for k in ("scene","pair_id","image0","image1","wh0","wh1")} for r in rows]
    req=out/(m+"_request.json")
    repeats=[next(r["pair_id"] for r in rows if str(r["scene"])==s) for s in SCENES]
    dump(req,dict(out=str(out),model=m,rows=feed,repeat=repeats,protocol=protocol,spec=spec))
    if args.cache_only:
        check(all(match_paths(out,m,r)[1].is_file() for r in rows),f"--cache-only: missing {m} cache")
        return
    check(querygpu(args.gpu)>12*1024,"GPU free reserve")
    tmp=BASE/"runtime"
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),CUBLAS_WORKSPACE_CONFIG=":4096:8",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
      TRITON_CACHE_DIR=str(tmp/"triton"),CUDA_CACHE_PATH=str(tmp/"cuda"),TORCHINDUCTOR_CACHE_DIR=str(tmp/"inductor"),TMPDIR=str(tmp/"tmp"),
      XDG_CACHE_HOME=str(tmp/"xdg"),TORCH_HOME=str(tmp/"torch"),MPLCONFIGDIR=str(tmp/"mpl"),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_DEVICE_ORDER="PCI_BUS_ID")
    for key in ("TRITON_CACHE_DIR","CUDA_CACHE_PATH","TORCHINDUCTOR_CACHE_DIR","TMPDIR","XDG_CACHE_HOME","TORCH_HOME","MPLCONFIGDIR"):
        Path(env[key]).mkdir(parents=True,exist_ok=True)
    cmd=[sys.executable if spec is None else spec["python"],str(BASE/"tpmodel.py") if not spec or not spec["adapter"] else spec["adapter"],str(req)]
    with (out/(m+"_worker.log")).open("a") as log:
        child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            while child.poll() is None:
                free=querygpu(args.gpu)
                use=subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True)
                occupied=max([0]+[int(x.split(",")[1]) for x in use.splitlines() if x.split(",")[0].strip()==str(child.pid)])
                check(free>=10*1024 and occupied<=44*1024,"GPU reserve/cap reached, owned worker stopped")
                time.sleep(1)
        finally:
            if child.poll() is None: child.terminate();child.wait()
        if child.returncode==78 and spec:
            return False
        check(child.returncode==0,f"{m} worker exit {child.returncode}, see {m}_worker.log")
    return True

if __name__=="__main__":
    runcheck()
    req=read(sys.argv[1])
    if req["model"]=="S832": s832(req)
    else:
        try: ext_forward(req)
        except (FileNotFoundError,ImportError) as exc:
            print(str(exc),flush=True);sys.exit(78)
