"""Read the original Smoke receipts and compare them with fresh inference or raw training images."""
import csv
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import default_collate
from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.protocol import digest,load_cohorts,pair_key,read,write
from experiments.ccs_slim_v2_repro_audit.audit.solver import solve,equal
from experiments.ccs_slim_v3.data.texture_dropout import Visits
from experiments.ccs_slim_v3.evaluation.baselines import pair_path
from experiments.ccs_slim_v3.evaluation.development import fingerprint,load,infer
from experiments.ccs_slim_v3.models.matcher import Matcher
from experiments.ccs_slim_v3.training.environment import deterministic
from experiments.ccs_slim_v3.training.vram_probe import Guard,free_gib
from experiments.ccs_slim_v3.training.worker import recover
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import TrainPool
from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import coarse_truth
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import energy,threshold
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all

out=Path(__file__).resolve().parent
v=Path('experiments/ccs_slim_v3').resolve()
r=v/'reports/smoke/v3_smoke_01'
cfg=read(r/'resolved_config.json')
a=cfg['arguments']

def run_model(name,guard):
    rows,_=load_cohorts(Path.cwd(),'smoke')
    ctx=SimpleNamespace(data_root=Path(a['data_root']),texturepoor_root=Path(a['texturepoor_root']),
                        allowed={dom:set(map(pair_key,items)) for dom,items in rows.items()})
    folder=r/'groups'/name/'R1216'
    guard.admit(7.)
    model=Matcher(cfg['groups'][name],Path(a['weights'])).cuda().eval()
    state=recover(folder/'last.json',read(folder/'stage.json')['identity'])
    model.load_state_dict(state['model'])
    del state
    result=[]
    for dom,items in rows.items():
        for record in items:
            guard.admit(7.)
            data,meta=load(ctx,dom,record,1216)
            ref=read(pair_path(folder/'dev',dom,record))['payload']['row']
            forward=infer(model,data,dom=='md')
            arrays=native.extract(forward,meta)
            hashed={k:fingerprint(value)==ref['matches_hash'][k] for k,value in arrays.items()}
            input_ok=digest({k:fingerprint(data[k]) for k in ('image0','image1','mask0','mask1')})==ref['input_hash']
            pose=[ref['rotation_error'],ref['translation_error']] if ref['solver_status']=='ok' else None
            pose_ok=equal(solve(ref['meta'],arrays['p'],arrays['q'],66),pose)
            result.append(dict(domain=dom,pair_id=record['pair_id'],input_equal=input_ok,ordered_outputs=hashed,pose_equal=pose_ok))
            del data,forward,arrays
    ok=all(x['input_equal'] and all(x['ordered_outputs'].values()) and x['pose_equal'] for x in result)
    write(out/(name+'_forward.json'),dict(model=name,pid=os.getpid(),pass_all=ok,pairs=result))
    print(name,len(result),ok,flush=True)
    assert ok and len(result)==8

def audit_texture(guard):
    group=cfg['groups']['adaptive_texdrop']
    assert group['augmentation']=='none'
    rows=list(csv.DictReader((r/'texture_supervision.csv').open()))
    known={int(x['res']):x for x in rows if x['model']=='adaptive_texdrop'}
    result=[]
    def upload(item):
        return {k:t.cuda() for k,t in default_collate([item]).items() if isinstance(t,torch.Tensor)}
    for side,start in ((1024,0),(1216,160)):
        args=Path(a['data_root']),v/'.cache/index',side,group
        clean=TrainPool(*args,start=start,stop=start+160)
        aug=Visits(*args,start=start,stop=start+160)
        cutoff=threshold(Path(a['v2_report'])/'calibration',side)
        counts=dict(den=0,before=0,after=0,gained=0,lost=0)
        sampled=[]
        for i in range(0,160,8):
            guard.admit(1.5)
            x,y=clean[i],aug[i]
            assert x['pair_id']==y['pair_id'] and torch.equal(x['image0'],y['clean_image0'])
            for k in ('K0','K1','T_0to1','T_1to0','depth0','depth1','mask0','mask1'):
                assert torch.equal(x[k],y[k]),k
            sampled.append(int(x['pair_id']))
            raw,changed=upload(x),upload(y)
            with torch.no_grad():
                valid=coarse_truth(raw,group)['valid']
                before,eligible0=energy(raw,'0');after,eligible1=energy(changed,'0')
                assert torch.equal(eligible0,eligible1)
                valid &= eligible0
                b=before[valid]<=cutoff;z=after[valid]<=cutoff
                for k,val in [('den',valid.sum()),('before',b.sum()),('after',z.sum()),('gained',(~b&z).sum()),('lost',(b&~z).sum())]:
                    counts[k]+=int(val)
            del raw,changed
        ok=all(n==int(known[side][k]) for k,n in counts.items())
        result.append(dict(side=side,raw_image_and_geometry_equal=True,pair_ids=sampled,counts=counts,agrees=ok))
        assert ok
    write(out/'texture_readback.json',result)
    print('texture',[(x['side'],x['counts']) for x in result],flush=True)

if __name__=='__main__':
    if free_gib()<18:raise RuntimeError('insufficient headroom for independent validation')
    deterministic();seed_all(66)
    with tempfile.TemporaryDirectory(prefix='gpu_readback_',dir=v/'.cache/tmp') as tmp:
        guard=Guard(44.,Path(tmp)/'memory.json')
        try:
            if sys.argv[1]=='texture':audit_texture(guard)
            else:run_model(sys.argv[1],guard)
        finally:guard.close()

