"""Use separate GPU workers on an isolated copy of a real Smoke activation boundary."""
import sys
import subprocess
import shutil
from pathlib import Path

import torch
from experiments.ccs_slim_v3.audit.check_step_replay import compare_tensors,first_backbone_update,validate_replay,REPLAY_LIMITS
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write,sha

out=Path(__file__).resolve().parent
run=Path("experiments/ccs_slim_v3/reports/smoke/v3_smoke_01").resolve()
original=run/"groups/fixed8/R1024"
jobs=[read(p) for p in (original/"formal/attempts").glob("*/job.json")]
job=next(j for j in jobs if "eval_signature" in j and j["micro"]==4)
def execute(name):
    dest=out/"rru_boundary"/name
    dest.mkdir(parents=True,exist_ok=True)
    spec=dest/"job.json"
    write(spec,dict(job,stage=str(dest/"R1024"),report=str(dest),start=0,end=4,total=20,
                    training_kernel_path=str(out/"rru_boundary/training_kernels.json"),attempt=name,runtime_revision=sha(Path("experiments/ccs_slim_v3/training/worker.py"))))
    with (dest/"worker.log").open("w") as f:
        subprocess.run([sys.executable,"-B","-m","experiments.ccs_slim_v3.training.worker",str(spec)],
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    return dest/"R1024"
a=execute("continuous")
ptr=read(a/"last.json")
p=a/"checkpoint_1.ckpt"
third=torch.load(p,map_location="cpu",weights_only=False)
assert third["step"]==3 and third["cursor"]==48 and ptr["step"]==4
b=out/"rru_boundary/resumed/R1024";b.mkdir(parents=True,exist_ok=True)
shutil.copyfile(p,b/p.name)
write(b/"last.json",dict(step=3,cursor=48,identity=third["identity"],path=p.name,sha256=sha(b/p.name)))
del third
b=execute("resumed")
def payload(d):
    pointer=read(d/"last.json")
    path=d/pointer["path"]
    assert pointer["sha256"]==sha(path)
    return torch.load(path,map_location="cpu",weights_only=False)
x,y=payload(a),payload(b)
rx,ry=[read(s/"updates/000004.json") for s in (a,b)]
for k in ("step","cursor","config","identity","scheduler","sampler_cursor","aug_cursor","fine_cursor"):
    assert x[k]==y[k],k
for k in ("pair_ids","visit_ids_sha","augmentation_sha","lr","phase","rru_saved_activations"):
    assert rx[k]==ry[k],k
assert not read(a/"updates/000003.json")["rru_saved_activations"] and rx["rru_saved_activations"]
result=dict(step=x["step"],cursor=x["cursor"],rru_continuous=rx["rru_saved_activations"],rru_resumed=ry["rru_saved_activations"],
            equal_ids_lr_augmentation_scheduler=True,committed_original_updates_added=0,thresholds=REPLAY_LIMITS,
            rng_cpu_equal=torch.equal(x["rng"][2],y["rng"][2]),rng_cuda_equal=torch.equal(x["rng"][3],y["rng"][3]),
            state=compare_tensors((v,y["model"][k]) for k,v in x["model"].items()),
            optimizer=compare_tensors((v,y["optimizer"]["state"][i][k]) for i,st in x["optimizer"]["state"].items() for k,v in st.items() if torch.is_tensor(v)))
previous=torch.load(a/"checkpoint_1.ckpt",map_location="cpu",weights_only=False)
result["first_backbone_update"]=first_backbone_update(previous,x,y)
write(out/"rru_boundary.json",result)
validate_replay(result)
assert result["rng_cpu_equal"] and result["rng_cuda_equal"]
print(result,flush=True)
