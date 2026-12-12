"""Verify registered source, committed exposures and pose/1029 summaries directly on the server."""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import csv
import json
import socket
import subprocess
import getpass
import math

import cv2
import numpy as np
from experiments.ccs_slim_v2_diag.diag.protocol import read,write,sha,load_cohorts
from experiments.ccs_slim_v2_repro_audit.audit.solver import solve,equal
from experiments.ccs_slim_v2_repro_audit.audit.audit_1029 import CLASSES
from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as training_digest

out=Path(__file__).resolve().parent
root=Path.cwd()
v=root/'experiments/ccs_slim_v3'
r=v/'reports/smoke/v3_smoke_01'
groups=('fixed8','adaptive','adaptive_texdrop')
def read_csv(p):
    with p.open() as f:return list(csv.DictReader(f))
def compact_digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_list():
    names=[f for sub in ('audit','configs','data','evaluation','models','scripts','tests','training')
           for f in (v/sub).iterdir() if f.is_file() and f.suffix in ('.py','.sh','.yaml','.json','.sha256')
           and not(sub=='audit' and f.suffix=='.json')]
    names.extend(v/n for n in ('README.md','protocol_addendum.md','protocol_frozen.md'))
    return {str(p.relative_to(v)):sha(p) for p in sorted(names)}
def registry():
    software=read(r/'software_receipt.json')
    active=read(r/'active_execution.json')['details']['base']
    cfg=read(r/'resolved_config.json')
    files=file_list()
    global_sha=sha256(''.join(k+' '+h+'\n' for k,h in sorted(files.items())).encode()).hexdigest()
    assert all(sha(root/k)==h for k,h in active['code'].items())
    assert all(sha(r/k)==h for k,h in software['artifacts'].items())
    assert all(sha(p)==h for p,h in read(r/'data_hashes.json').items())
    for name in ('frozen','addendum'):
        for line in (v/'audit'/(name+'.sha256')).read_text().splitlines():
            h,p=line.split();assert sha(v/p)==h
    state=read(r/'run.json');assert (state['phase'],state['mode'])==('COMPLETE','smoke')
    mode_dirs=sorted(x.name for x in (v/'reports').iterdir() if x.is_dir())
    m,_=load_cohorts(root,'full')
    forecast={k:dict(sorted(Counter(str(row['scene']) for row in rr).items())) for k,rr in m.items()}
    visits={};phases={};stages={};init={}
    expected_groups=cfg['arguments']['models']
    assert list(groups)==expected_groups
    eval_signature=training_digest([active['forward'],active['solver_protocol'],active['samples'],active['hardware']])
    for g in groups:
        visits[g]=[];phases[g]=Counter();stages[g]={};init[g]=read(r/'groups'/g/'initial.json')['sha256']
        for side,start in ((1024,0),(1216,10)):
            stage=r/'groups'/g/f'R{side}';ptr=read(stage/'last.json')
            assert ptr['step']==start+10 and ptr['cursor']==16*(start+10) and ptr['sha256']==sha(stage/ptr['path'])
            records=[read(stage/'updates'/f'{i:06d}.json') for i in range(start+1,start+11)]
            assert [u['cursor'] for u in records]==list(range(16*(start+1),16*(start+11),16))
            assert all(len(u['pair_ids'])==16 for u in records)
            visits[g].extend(x for u in records for x in u['pair_ids'])
            phases[g].update(u['phase'] for u in records)
            probes=read(stage/'probe/trials.json');assert set(probes)=={'2','4','8','16'}
            eligible=[t for t in probes.values() if t['status']=='PASS']
            chosen=read(stage/'probe/selected.json')['selected']
            assert chosen==max(eligible,key=lambda t:t['pairs_s'])['micro']
            assert all(u['memory']['reserved_gib']<=40 and u['memory']['min_free_gib']>=10 and u['memory']['peak_process_gib']<=44 for u in records)
            marker=read(stage/'stage.json')
            did=training_digest([marker['identity'],g,side,ptr['sha256'],'smoke',eval_signature])
            assert read(stage/'dev/eval.json')['identity']==did
            st=dict(checkpoint=ptr['sha256'],eval_identity=did,micro=chosen,steps=len(records),
                    peak_reserved=max(u['memory']['reserved_gib'] for u in records),min_free=min(u['memory']['min_free_gib'] for u in records))
            if side==1216:
                perf=read(stage/'speed/perf.json')
                pid=compact_digest([training_digest([marker['identity'],ptr['sha256']]),perf['settings']]);assert perf['identity']==pid
                st.update(speed_identity=pid,median_ms=perf['clean']['median_ms'],p95_ms=perf['clean']['p95_ms'])
            stages[g][side]=st
        assert len(visits[g])==320 and phases[g]=={'head_only':3,'end_to_end':17}
    assert len(set(init.values()))==1 and visits[groups[0]]==visits[groups[1]]==visits[groups[2]]
    route=read_csv(r/'routing_costs.csv')
    def quotas(label):
        return {(i['domain'],i['pair_id'],i['direction']):tuple(i[k] for k in ('d0_high','d0_eligible','d1_high','d1_eligible'))
                for i in route if i['model']==label}
    assert len(quotas('frozen_adaptive'))==8 and quotas('frozen_adaptive')==quotas('frozen_random_0')
    audit=read(r/'v2_audit/audit.json');back=read(r/'v2_audit/training_backward.json')
    assert all(all(pair['checks'].values()) and set(pair['counts'].values())=={1} for pair in audit['pairs'])
    assert len(audit['pairs'])==8 and len(back['rows'])==2 and all(x['counts']=={'forward':1,'backward':0} for x in back['rows'])
    git=lambda *cmd:subprocess.check_output(['git',*cmd],cwd=root,text=True)
    assert git('status','--short','--untracked-files=all','--','.',':(exclude)experiments/ccs_slim_v3')==(v/'audit/supplement_before.status').read_text()
    chosen_cfg=cfg['groups']['adaptive']
    keys=('seed_model','seed_sampler','seed_augmentation','seed_fine','workers','refine_iters','route_loss_weight','rank_loss_weight','graph_chunk_size','route_block_chunk','halo_radius_coarse_grid','source_neighbor_degree','graph_max_degree','graph_layers','lhg_max_delta','backbone_lr','new_module_lr','k_low','k_high','high_entropy_ratio')
    return dict(host=socket.gethostname(),user=getpass.getuser(),repo=str(root),git_head=git('rev-parse','HEAD').strip(),
                git_v3=git('status','--porcelain','--','experiments/ccs_slim_v3').strip(),gpu=software['hardware']['name'],
                sources_sha256=global_sha,source_count=len(files),source_manifest=files,verified_report_hashes=software['artifacts'],
                data_hash_files=len(read(r/'data_hashes.json')),mode_dirs=mode_dirs,mode=state['mode'],science=software['science'],
                sealed=software['sealed'],dev_manifest=forecast,smoke=software['scope'],model_config={k:chosen_cfg[k] for k in keys},
                matched_visits_per_group=320,exposures=960,shared_initial_sha=init[groups[0]],stages=stages,phase_counts=phases,
                calibrated_hash=active['forward']['fp16_kernel_sha'],v2_forward_pairs=len(audit['pairs']),backward=[x['counts'] for x in back['rows']],
                external=read(r/'external_current.json'),protected=read(r/'protected_writes.json')['status'],
                frozen_route_receipts=[name for name in ('K16','K8','adaptive','random_0','K6','K12') if (r/'frozen_routes'/name/'eval.json').is_file()])

def category(row):
    if row['n_matches']<5:return CLASSES[0]
    a,b=row['rotation_error'],row['translation_error']
    if a is None or b is None or row['solver_status']!='ok':return CLASSES[1]
    return CLASSES[4 if a>10 and b>10 else 2 if a>10 else 3 if b>10 else 5]
def auc10(xs):
    errors=sorted(float('inf') if x is None else x for x in xs)
    ex,ey=0.,0.;area=0.;n=len(errors)
    for ix,val in enumerate(errors):
        if val>=10:break
        recall=(ix+1)/n
        area+=(val-ex)*(ey+recall)/2
        ex,ey=val,recall
    return 10*(area+(10-ex)*ey)

def geometry(meta,p,q):
    k0,k1,T=(np.asarray(meta[k],dtype=float) for k in ('K0','K1','T_0to1'))
    a,b,c=T[:3,3];E=np.array([[0,-c,b],[c,0,-a],[-b,a,0.]])@T[:3,:3]
    F=np.linalg.inv(k1).T @ E @ np.linalg.inv(k0)
    x,y=(np.c_[pts,np.ones(len(pts))] for pts in (p,q))
    l1,l0=x@F.T,y@F
    den=np.sum(l0[:,:2]**2+l1[:,:2]**2,axis=1)
    keep=(den>np.finfo(float).tiny)&(np.sum(y*l1,axis=1)**2<=den)&(np.linalg.norm(F)>=1e-15)
    vals=dict(eligible_epi_points=int(keep.sum()),matches_evaluable=len(x) if np.linalg.norm(F)>=1e-15 else 0)
    for i,points in enumerate((p,q)):
        wh=np.asarray(meta['wh'][i]);grid=math.ceil(wh[0]/32)*math.ceil(wh[1]/32)
        for prefix,ps in (('cov',points),('epi_cov',points[keep])):
            ps=ps[((ps>=0)&(ps<wh)).all(axis=1)]
            vals[f'{prefix}{i}_cells']=len(np.unique(np.floor(ps/32),axis=0));vals[f'{prefix}{i}_den']=grid
    return vals

def pose_tables():
    cv2.setNumThreads(1)
    series={};groups1029={};ori=0;perms=0
    for model in (*groups,'P4_v2'):
        folder=(r/'eval_baselines_unified/P4_v2/development') if model=='P4_v2' else r/'groups'/model/'R1216/dev'
        series[model]=defaultdict(dict);groups1029[model]={}
        for path in (folder/'pairs').glob('*.json'):
            data=read(path)['payload'];row=data['row'];key=(row['scene_id'],row['pair_id'])
            domain='tp' if key[0] in ('1012','1026','1029') else 'md'
            cache=path.with_suffix('.npz');assert sha(cache)==data['files'][cache.name]
            with np.load(cache) as arch:
                p,q=arch['p'],arch['q']
                if key[0]=='1029':groups1029[model][key[1]]=(row,geometry(row['meta'],p,q))
                saved=[row['rotation_error'],row['translation_error']] if row['solver_status']=='ok' else None
                for idx in (-1,0,1):
                    if idx==-1:permutation=slice(None)
                    else:
                        h=compact_digest(['v3-order',domain,*key,row['direction'],idx])
                        permutation=np.random.default_rng(int(h[:32],16)).permutation(len(p));perms+=1
                    pose=solve(row['meta'],p[permutation],q[permutation],66)
                    if idx==-1:
                        assert equal(pose,saved);ori+=1
                    series[model][(domain,idx)][key]=max(pose) if pose is not None else None
    oldfile=r/'reference_inputs/1029_pairs.csv';frozen=read(r/'1029_frozen_ids.json')
    old={x['pair_id']:x['category'] for x in read_csv(oldfile) if x['config']=='k16_t0.1_nall_r1' and x['scene']=='1029'}
    fixed={k for k,z in old.items() if z=='both_fail'}
    assert len(old)==100 and len(fixed)==93 and fixed==set(frozen['old_both_fail']) and set(old)==set(frozen['all']) and sha(oldfile)==frozen['sha256']
    orders=read_csv(r/'order_sensitivity.csv');mat=read_csv(r/'1029_migration.csv');geo=read_csv(r/'1029_geometry.csv')
    order_rows=cells=geom_rows=0;max_diff=0.;cohorts={}
    for new,old_model in [('adaptive','fixed8'),('adaptive_texdrop','adaptive'),('adaptive','P4_v2'),('fixed8','P4_v2'),('adaptive_texdrop','P4_v2')]:
        comparison=new+'-'+old_model
        for line in (x for x in orders if x['comparison']==comparison):
            def macro(model):
                vals=series[model][line['domain'],int(line['permutation'])];scenes=defaultdict(list)
                for k,value in vals.items():scenes[k[0]].append(value)
                if line['scene']=='scene_equal':return float(np.mean([auc10(x) for x in scenes.values()]))
                return auc10(scenes[line['scene']])
            assert int(line['solver_seed'])==66
            discrepancy=abs(float(line['delta_points'])-(macro(new)-macro(old_model)))
            max_diff=max(max_diff,discrepancy);order_rows+=1
        for scope,ids in [('all_100',set(old)),('old_P4_both_fail_93',fixed)]:
            observed=sorted(set(groups1029[new])&ids)
            assert observed==sorted(set(groups1029[old_model])&ids)
            cohorts[scope]=dict(expected=len(ids),observed=len(observed),ids=observed)
            expected=defaultdict(list)
            for key in observed:
                expected[category(groups1029[old_model][key][0]),category(groups1029[new][key][0])].append(key)
            rows=[x for x in mat if x['comparison']==comparison and x['cohort']==scope]
            assert {(x['reference_class'],x['new_class']) for x in rows}=={(i,j) for i in CLASSES for j in CLASSES} and len(rows)==36
            for line in rows:
                c0,c1=line['reference_class'],line['new_class'];at=expected[c0,c1]
                assert sorted(json.loads(line['pair_ids']))==sorted(at) and len(at)==int(line['count'])
                assert sorted(json.loads(line['rescued_ids']))==sorted(at if c1==CLASSES[-1] and c0!=c1 else [])
                assert sorted(json.loads(line['lost_ids']))==sorted(at if c0==CLASSES[-1] and c0!=c1 else [])
                cells+=1
            for line in (x for x in geo if x['comparison']==comparison and x['cohort']==scope):
                m=line['model'];counts=Counter()
                for key in observed:counts.update(groups1029[m][key][1])
                assert all(int(line[k])==val for k,val in counts.items())
                assert abs(counts['eligible_epi_points']/counts['matches_evaluable']-float(line['epi_pooled']))<1e-12
                for prefix in ('cov0','cov1','epi_cov0','epi_cov1'):
                    assert abs(counts[prefix+'_cells']/counts[prefix+'_den']-float(line[prefix+'_pooled']))<1e-12
                assert int(line['final_successes'])==sum(category(groups1029[m][k][0])==CLASSES[-1] for k in observed)
                geom_rows+=1
    assert max_diff<1e-10 and (ori,perms,order_rows,cells,geom_rows)==(32,64,63,360,20)
    return dict(original=ori,permuted=perms,order_rows=order_rows,max_delta_error=max_diff,migration_cells=cells,geometry_rows=geom_rows,required_migration_cells=216,required_geometry_rows=12,scope=cohorts,seed=66)

if __name__=='__main__':
    write(out/'run_readback.json',registry())
    results=pose_tables();write(out/'pose_readback.json',results);print(results)

