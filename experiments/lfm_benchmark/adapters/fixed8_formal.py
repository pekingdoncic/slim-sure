"""The evaluated fixed8 architecture and immutable training receipt."""
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from adapters.base import endpoint
from common import BASE, ROOT, digest, read_json, sha
from eval_pipelines.cache_io import COORD
from eval_pipelines.fixed8_inputs import datafile

TRAIN=ROOT/"experiments/ccs_slim_v3/reports/medium/v3_medium_fixed8_01"
STAGE=TRAIN/"groups/fixed8/R1216"
WEIGHT_SHA="f6ca1256fdc8cc280cbe18535ead9c34a8577cba8d6630e5a80115dc7b1a2f93"
BASE_SHA="bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132"
BASE_WEIGHT=ROOT/"ckpt/megadepth_19epochs.ckpt"

def configuration(request):
    pointer=read_json(STAGE/"last.json"); stage=read_json(STAGE/"stage.json")
    if (pointer["path"],pointer["step"],pointer["cursor"],pointer["sha256"])!=("checkpoint_0.ckpt",8000,128000,WEIGHT_SHA):raise ValueError("training checkpoint pointer changed")
    if stage["result"]["checkpoint"]!=pointer or stage["result"]["status"]!="PASS":raise ValueError("incomplete training stage")
    weight=STAGE/pointer["path"]
    if not (request.get("user_confirmed_named_development_checkpoint") and request["weights"]==str(weight.relative_to(ROOT)) and request["weight_sha256"]==WEIGHT_SHA and sha(weight)==WEIGHT_SHA and sha(BASE_WEIGHT)==BASE_SHA):raise PermissionError("weight or release identity differs")
    cfg=read_json(TRAIN/"resolved_config.json")["groups"]["fixed8"]
    if (cfg["router_topk"],cfg["route_policy"],cfg["valid_long_side_1216"],cfg["eval_precision"])!=(8,"fixed",1200,"float16"):raise ValueError("model configuration changed")
    sources=[Path(__file__),BASE/"eval_pipelines/fixed8_inputs.py",BASE/"eval_pipelines/cache_io.py",BASE/"adapters/base.py",ROOT/"src/slim.py",ROOT/"configs/cfg_outdoor_test.py"]
    for rel in ("experiments/ccs_slim_v3/models","experiments/ccs_slim_v2/models","experiments/lowtex_pro5000_hr_aug/models","src/backbone"):
        sources.extend((ROOT/rel).rglob("*.py"))
    for rel in ("experiments/lowtex_pro5000_hr_aug/data/pad32_adapter.py","experiments/lowtex_pro5000_hr_aug/data/dataset_adapter.py","experiments/lowtex_pro5000_hr_aug/evaluation/eval_hr.py","experiments/ccs_slim_v2_diag/diag/native.py","experiments/ccs_slim_v3/evaluation/kernel_registry.py","experiments/ccs_slim_v3/configs/fp16_kernels.json"):
        sources.append(ROOT/rel)
    return dict(checkpoint=str(weight.relative_to(ROOT)),weight_sha256=WEIGHT_SHA,base_weight_sha256=BASE_SHA,stage_identity=pointer["identity"],step=pointer["step"],cursor=pointer["cursor"],config=cfg,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(set(sources))})

def guard_gpu(request):
    policy=request["shared_gpu_exception"]
    line=subprocess.check_output(["nvidia-smi","--id="+policy["device"],"--query-gpu=uuid,memory.free,name,driver_version","--format=csv,noheader,nounits"],text=True).strip().split(", ")
    if len(line)!=4 or line[0]!=policy["device"] or int(line[1])<policy["reserved_free_gib"]*1024:raise RuntimeError("insufficient reserved GPU headroom or unexpected hardware")
    jobs=subprocess.check_output(["nvidia-smi","--id="+policy["device"],"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    other={int(x.strip()) for x in jobs.splitlines() if x.strip()}-{os.getpid(),int(policy["existing_pid"])}
    if other:raise RuntimeError("unregistered GPU process appeared "+str(sorted(other)))
    return dict(uuid=line[0],name=line[2],driver=line[3])

class Worker:
    def __init__(self,request,spec):
        self.gpu=guard_gpu(request)
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("0",self.gpu["uuid"]):raise PermissionError("GPU selection differs from audited allocation")
        sys.path.insert(0,str(ROOT))
        import torch
        import cv2
        from experiments.ccs_slim_v3.models.matcher import Matcher
        from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
        from experiments.ccs_slim_v3.evaluation.kernel_registry import frozen_kernels
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("requested CUDA GPU unavailable")
        policy=request["shared_gpu_exception"]
        free,total=torch.cuda.mem_get_info()
        limit=min(policy["max_allocator_gib"]*1024**3,free-policy["reserved_free_gib"]*1024**3)
        if limit<6*1024**3:raise RuntimeError("insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(limit/total)
        torch.set_num_threads(1);cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False);seed_all(66)
        torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
        from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as training_digest
        obj=torch.load(ROOT/spec["checkpoint"],map_location="cpu",weights_only=False)
        if obj["identity"]!=spec["stage_identity"] or obj["config"]!=training_digest(spec["config"]) or (obj["side"],obj["step"])!=(1216,8000):raise ValueError("checkpoint payload/config mismatch")
        model=Matcher(spec["config"],BASE_WEIGHT)
        model.load_state_dict(obj["model"],strict=True);self.model=model.cuda().eval();del obj
        self.precision={"dtype":"autocast_float16","deterministic":True,"seed":66,"active_long_edge":1200,"canvas_side":1216,"batch":1,"coarse_threshold":float(model.core.coarse_match_thres),"fine_threshold":float(model.core.fine_match_thres) if hasattr(model.core,"fine_match_thres") else None,"confidence":"dual softmax on fine match logits","coordinate_system":COORD,"allocator_cap_bytes":int(limit)}
        self.environment={"device":self.gpu,"torch":str(torch.__version__),"triton":metadata.version("triton"),"mamba_ssm":metadata.version("mamba-ssm"),"cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"numpy":np.__version__,"cv2":cv2.__version__}
        self.kernel_context=frozen_kernels

    def forward(self,domain,row,*,resolve=datafile):
        import torch
        from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import gray
        from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
        from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload,matched_original
        from experiments.ccs_slim_v2_diag.diag.native import confidence
        images=[gray(resolve(domain,p)) for p in row["paths"]]
        if [[im.shape[1],im.shape[0]] for im in images]!=row["wh"]:raise ValueError("image dimensions changed")
        batch,plans=prepare(images,[np.eye(3),np.eye(3)],1216,valid_1216=1200)
        for k in ("K0","K1"):batch.pop(k,None)
        with torch.inference_mode(),self.kernel_context(),torch.autocast("cuda",dtype=torch.float16):
            d=upload(batch);d["audit_pair_id"]=row["id"]
            torch.cuda.synchronize();start=time.perf_counter()
            self.model(d,diagnostics=False)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            p,q,live=matched_original(d,plans,return_ids=True)
            a=dict(mkpts0=np.asarray(p,np.float32),mkpts1=np.asarray(q,np.float32),native_idx=live.astype(np.int32),mconf=np.asarray(confidence(d,live),np.float32))
            raw=len(d["fine_coord_0"])
        ends=[endpoint([pl.w,pl.h],[pl.rw,pl.rh],[pl.side,pl.side],padding=[0,0,pl.side-pl.rw,pl.side-pl.rh]) for pl in plans]
        record=dict(row=row,raw_count=raw,valid_count=len(live),removed_count=raw-len(live),status="OK" if len(live) else "EMPTY_MATCH",coordinate_system=COORD,filter_rule="finite native fine coordinates in both active image rectangles, undo resize and half pixel",has_conf=True,confidence_definition="product of fine row and column softmax",ends=ends,match_stage="fine",gpu_forward_seconds=seconds)
        return record,a
