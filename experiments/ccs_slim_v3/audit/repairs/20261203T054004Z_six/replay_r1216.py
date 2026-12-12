"""Two new workers resume the same archived Stage 1 checkpoint at the formal microbatch."""
import sys
import subprocess
from pathlib import Path
import torch
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write,sha
from experiments.ccs_slim_v3.audit.check_step_replay import compare_tensors,validate_replay,REPLAY_LIMITS
out=Path(__file__).resolve().parent
run=Path('experiments/ccs_slim_v3/reports/smoke/v3_smoke_01').resolve()
a=run/'groups/fixed8'
jobs=[read(p) for p in (a/'R1216/formal/attempts').glob('*/job.json')]
job=next(j for j in jobs if 'eval_signature' in j and j['micro']==2)
scratch=out/'r1216_replay'
outputs=[]
for label in ('first','second'):
    target=scratch/label
    target.mkdir(parents=True,exist_ok=True)
    link=target/'R1024'
    if not link.exists():link.symlink_to(a/'R1024',target_is_directory=True)
    assert link.resolve()==(a/'R1024').resolve()
    stage=target/'R1216'
    spec=target/'job.json'
    write(spec,dict(job,stage=str(stage),report=str(target),start=10,end=11,total=20,attempt=label,
                    runtime_revision=sha(Path('experiments/ccs_slim_v3/training/worker.py')),
                    training_kernel_path=str(scratch/'training_kernels.json')))
    with (target/'worker.log').open('w') as f:
        subprocess.run([sys.executable,'-B','-m','experiments.ccs_slim_v3.training.worker',str(spec)],
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    ptr=read(stage/'last.json')
    assert ptr['step']==11 and ptr['cursor']==176 and ptr['sha256']==sha(stage/ptr['path'])
    outputs.append((torch.load(stage/ptr['path'],map_location='cpu',weights_only=False),read(stage/'updates/000011.json')))
(x,rx),(y,ry)=outputs
for k in ('step','cursor','scheduler','identity','config','fine_cursor','aug_cursor','sampler_cursor'):
    assert x[k]==y[k],k
for k in ('pair_ids','lr','augmentation_sha','rru_saved_activations'):
    assert rx[k]==ry[k],k
record=dict(step=11,cursor=176,micro=2,equal_ids_lr_augmentation_scheduler=True,
            rru_saved_activations=rx['rru_saved_activations'],thresholds=REPLAY_LIMITS,
            rng_cpu_equal=torch.equal(x['rng'][2],y['rng'][2]),rng_cuda_equal=torch.equal(x['rng'][3],y['rng'][3]),
            state=compare_tensors((v,y['model'][k]) for k,v in x['model'].items()),
            optimizer=compare_tensors((v,y['optimizer']['state'][i][k]) for i,s in x['optimizer']['state'].items() for k,v in s.items() if torch.is_tensor(v)))
write(out/'r1216_replay.json',record)
validate_replay(record);assert record['rng_cpu_equal'] and record['rng_cuda_equal']
print(record)
