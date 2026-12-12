"""Server-only contract probes. Faults are isolated from the production Smoke directory."""
import ast
import csv
import inspect
import io
import math
import shutil
import tempfile
from contextlib import nullcontext,redirect_stdout
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.ccs_slim_v2.models.matcher import EdgeBudgetError
from experiments.ccs_slim_v2_diag.diag.protocol import read,write
from experiments.ccs_slim_v3.audit import protected_observation,verify_delivery
from experiments.ccs_slim_v3.evaluation import baselines as bs,development as dev
from experiments.ccs_slim_v3.evaluation.comparisons import COMPARISONS
from experiments.ccs_slim_v3.training import summarize_results as reports,vram_probe as memory,worker
from experiments.ccs_slim_v3.training.options import options

out=Path(__file__).resolve().parent
v=Path('experiments/ccs_slim_v3').resolve()
run=v/'reports/smoke/v3_smoke_01'
tmp_parent=v/'.cache/tmp'
base=read(run/'active_execution.json')['details']['base']
args=read(run/'resolved_config.json')['arguments']
real_groups=('fixed8','adaptive','adaptive_texdrop')

def historical_config_cache():
    historical=read(Path(args['v2_report'])/'run.json')
    alter=deepcopy(historical)
    prior=alter['science']['configs']['p4_v2']['router_topk']
    alter['science']['configs']['p4_v2']['router_topk']=8
    cohorts={d:[dict(scene=s,pair_id=p) for s,p in keys] for d,keys in base['samples'].items()}
    ctx=SimpleNamespace(folder=run,base=base,ck_sha=base['checkpoint'],scope='smoke',cohorts=cohorts,run=alter)
    with patch('experiments.lowtex_pro5000_hr_aug.utils.run_io.lock',lambda _:nullcontext()),patch.object(bs,'write'),patch.object(bs.shutil,'copytree',side_effect=AssertionError('no copy permitted')),patch.object(bs.native,'load_model',side_effect=AssertionError('skip requested')):
        selected=bs.unified(ctx,SimpleNamespace(skip_baseline_reval=True),None)
    original=read(run/'eval_baselines_unified/stage.json')
    tasks={k:dict(status=selected[k]['status'],matches_original_key=selected[k]['identity']==original[k]['identity'])
           for k in ('P4_v2/development','P4_v2/speed')}
    return dict(conforms=all(x['status']=='SKIPPED_NO_MATCHING_CACHE' for x in tasks.values()),
                archived_k=prior,controlled_k=8,tasks=tasks)

def mixed_group_report():
    # All generated outputs go to the temporary folder. Symlinks below expose read-only inputs to rebuild().
    with tempfile.TemporaryDirectory(prefix='swapped_report_',dir=tmp_parent) as tmp:
        dest=Path(tmp)/'v3_smoke_01'
        dest.mkdir()
        for name in ('resolved_config.json','identity.json','active_execution.json','external_current.json'):
            shutil.copyfile(run/name,dest/name)
        shutil.copytree(run/'reference_inputs',dest/'reference_inputs')
        for name in ('eval_baselines_unified','frozen_routes'):
            (dest/name).symlink_to(run/name,target_is_directory=True)
        (dest/'groups').mkdir()
        for g in real_groups[1:]:
            (dest/'groups'/g).symlink_to(run/'groups'/g,target_is_directory=True)
        source=run/'groups/fixed8'
        target=dest/'groups/fixed8'
        (target/'R1216').mkdir(parents=True)
        for p in source.iterdir():
            if p.name!='R1216':(target/p.name).symlink_to(p,target_is_directory=p.is_dir())
        for p in (source/'R1216').iterdir():
            value=run/'groups/adaptive/R1216'/p.name if p.name in ('dev','speed') else p
            (target/'R1216'/p.name).symlink_to(value,target_is_directory=value.is_dir())
        def logged_a(root):
            return next(row for row in csv.DictReader((root/'final_comparison.csv').open())
                        if row['origin']=='current_training' and row['model']=='fixed8')
        actual=logged_a(run)
        try:reports.rebuild(dest)
        except (ValueError,AssertionError) as error:return dict(conforms=True,rejection=repr(error))
        mixed=logged_a(dest)
        cols=['model','checkpoint_sha','eval_identity','tp_auc10','md_auc10','median_ms']
        return dict(conforms=False,original={k:actual[k] for k in cols},accepted={k:mixed[k] for k in cols},
                    whole_report_written=(dest/'FINAL_RESEARCH_REPORT.md').is_file())

def failure_coverage():
    records=[{'scene':'unit','pair_id':'one'},{'scene':'unit','pair_id':'two'}]
    ctx=SimpleNamespace(cohorts={'md':records},scope='full')
    outcomes={}
    for error in (EdgeBudgetError('one',27000001,24000001,24000000),FileNotFoundError('controlled missing image')):
        with tempfile.TemporaryDirectory(prefix='failed_pairs_',dir=tmp_parent) as tmp:
            folder=Path(tmp)
            with patch.object(dev,'pair_outputs',side_effect=error) as f:
                try:dev.evaluate(ctx,SimpleNamespace(tqdm_refresh=60),SimpleNamespace(eval=lambda:None),'controlled',1216,folder,'unit',None,domains=('md',))
                except (RuntimeError,OSError,ValueError) as exc:
                    outcomes[type(exc).__name__]=dict(expected_pairs=2,visited=f.call_count,
                           receipts={str(p.relative_to(folder)):read(p) for p in folder.rglob('*.json')})
    return dict(conforms=all(x['visited']==2 and len(x['receipts'])>=2 for x in outcomes.values()),cases=outcomes)

def short_gate():
    # Run the contrast loop from the current rebuild source; use supplied metrics and a controlled CI only.
    source=ast.parse(inspect.getsource(reports.rebuild))
    loop=next(n for n in source.body[0].body if isinstance(n,ast.For) and isinstance(n.iter,ast.Name) and n.iter.id=='COMPARISONS')
    fixture={g:{'tp_auc10':(11. if g=='adaptive' else 10.),'md_auc10':50.} for g in (*real_groups,'P4_v2')}
    ns=dict(COMPARISONS=COMPARISONS,args={'models':list(real_groups)},texture=[],scope='full',sets=fixture,current=fixture,
            interval=lambda *_:{'low':.2,'high':1.8},diffs=[],cis={})
    exec(compile(ast.Module(body=[loop],type_ignores=[]),inspect.getsourcefile(reports.rebuild),'exec'),ns)
    row=next(x for x in ns['diffs'] if x['comparison']=='adaptive-P4_v2')
    return dict(conforms=row.get('method_decision') not in ('CANDIDATE','CANDIDATE_UNCERTAIN','NO_GO'),
                test='short decision block, controlled point estimates and CI, no long-mode run',
                comparison=row['comparison'],decision=row.get('method_decision'),tp_delta=row.get('tp_auc10_delta'))

def state_replay():
    archived=read(run/'engineering_replay/step11_equal_micro.json')
    broken=deepcopy(archived)
    broken['state'].update(max_abs=1000.,relative_l2=1.)
    broken['optimizer'].update(max_abs=1000.,relative_l2=1.)
    raw_read=verify_delivery.read;seen={}
    def substitute(p):
        return broken if Path(p)==run/'engineering_replay/step11_equal_micro.json' else raw_read(p)
    def sink(p,data):
        if Path(p).name=='software_receipt.json':seen['software_status']=data['status']
    tree_proof=read(run/'protected_writes.json')
    with patch.object(verify_delivery,'read',side_effect=substitute),patch.object(verify_delivery,'write',side_effect=sink),patch.object(Path,'write_text',return_value=0),patch.object(protected_observation,'verify',return_value=tree_proof),redirect_stdout(io.StringIO()):
        try:verify_delivery.main(run)
        except (ValueError,AssertionError) as exc:seen['rejected']=repr(exc)
    assign=next(n for n in ast.walk(ast.parse(inspect.getsource(worker.train))) if isinstance(n,ast.Assign) and
                any(isinstance(t,ast.Attribute) and t.attr=='save_rru_activations' for t in n.targets))
    expr=compile(ast.Expression(body=assign.value),inspect.getsourcefile(worker.train),'eval')
    policies=[eval(expr,dict(side=1024,trial=False,step=i,total=2000,math=math)) for i in (0,300)]
    return dict(conforms=seen.get('software_status')!='PASS' and policies[0]==policies[1],actual_state=archived['state'],
                actual_optimizer=archived['optimizer'],injected_model_max_abs=1000.,injected_optimizer_relative_l2=1.,
                acceptance=seen,R1024_at_next_step_301=dict(continuous_worker=policies[0],resumed_worker=policies[1]))

def small_cap():
    a=options(['--vram-cap-gib','4'])
    estimate=memory.estimate(a,1024,2)
    class SleepCalled(Exception):pass
    sleeping=False
    with patch.object(memory,'free_gib',return_value=69.),patch.object(memory.time,'sleep',side_effect=SleepCalled):
        try:memory.wait_for_capacity(estimate,a.vram_cap_gib)
        except SleepCalled:sleeping=True
    return dict(conforms=not sleeping,cap=a.vram_cap_gib,minimum_micro=2,estimated_gib=estimate,
                simulated_free_gib=69.,attempted_sleep=sleeping)

if __name__=='__main__':
    checks={}
    for fn in (historical_config_cache,mixed_group_report,failure_coverage,short_gate,state_replay,small_cap):
        try:checks[fn.__name__]=fn()
        except Exception as exc:
            import traceback
            checks[fn.__name__]=dict(test_error=repr(exc),trace=traceback.format_exc())
        write(out/'contract_checks.json',checks)
        print(fn.__name__,checks[fn.__name__].get('conforms'),checks[fn.__name__].get('test_error',''),flush=True)

