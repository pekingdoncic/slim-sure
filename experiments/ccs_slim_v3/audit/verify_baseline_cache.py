"""Exercise skip/reuse with the actual smoke cache, without loading a CUDA model."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from experiments.ccs_slim_v2_diag.diag.protocol import digest,read,write,verified,load_cohorts,pair_key
from experiments.ccs_slim_v3.evaluation.baselines import unified


def main(folder):
    p=folder/"active_execution.json"
    base=read(p if p.is_file() else folder/"identity.json")["details"]["base"]
    rows={d:[dict(scene=s,pair_id=i) for s,i in items] for d,items in base["samples"].items()}
    root=folder/"cache_acceptance"
    args=SimpleNamespace(skip_baseline_reval=True)
    paths=read(folder/"resolved_config.json")["arguments"]
    historic=read(Path(paths["v2_report"])/"run.json")
    context=SimpleNamespace(scope=base["cohort"],base=base,cohorts=rows,ck_sha=base["checkpoint"],run=historic,folder=root/"matching")
    first=unified(context,args,None)
    assert all(r["status"] in ("reused","resumed") for r in first.values())
    again=unified(context,args,None)
    assert all(r["status"]=="resumed" for r in again.values())
    results={"exact":first,"resumed":again}
    speed_checks={}
    for name,stage in again.items():
        if not name.endswith("/speed"):continue
        directory=Path(stage["path"])
        perf=read(directory/"perf.json")
        settings=perf["settings"]
        assert settings["gpu"]==base["hardware"] and settings["forward"]==base["forward"]
        assert settings["ids"]==base["samples"]["md"] and (settings["warm"],settings["repeats"])==(1,1)
        expected=digest([stage["identity"],settings])
        assert perf["identity"]==expected
        alternate=digest([stage["identity"],dict(settings,repeats=3)])
        samples=[p for mode in ("clean","profile") for p in (directory/mode).glob("*.json")]
        assert len(samples)==2*len(settings["ids"])
        assert all(verified(p,expected) and not verified(p,alternate) for p in samples)
        speed_checks[name]=dict(matched_samples=len(samples),altered_repeats_rejected=True)
    for label,override in (("weight",{"weights":"changed"}),("data",{"data":"changed"}),("forward",{"forward":{"precision":"different"}}),
                           ("solver",{"solver":"changed"}),("coverage",{"samples":dict(base["samples"],md=list(reversed(base["samples"]["md"])))}),("device",{"hardware":{"uuid":"different"}}),
                           ("timing_protocol",{"protocol":dict(base["protocol"],timing="changed")})):
        context.base=dict(base,**override);context.folder=root/label
        miss=unified(context,args,None)
        assert all(r["status"]=="SKIPPED_NO_MATCHING_CACHE" for r in miss.values())
        results[label]=miss
    from copy import deepcopy
    context.run=deepcopy(historic)
    context.run["science"]["configs"]["p4_v2"]["router_topk"]=8
    context.base=base;context.folder=root/"historical_k8"
    miss=unified(context,args,None)
    assert all(miss["P4_v2/"+task]["status"]=="SKIPPED_NO_MATCHING_CACHE" for task in ("development","speed"))
    results["historical_k8"]=miss
    context.run=historic
    full,_=load_cohorts(Path(paths["repo_root"]),"full")
    context.cohorts=full
    context.base=dict(base,cohort="full",samples={d:list(map(pair_key,v)) for d,v in full.items()})
    context.scope="full";context.folder=root/"full_namespace"
    split=unified(context,args,None)
    assert all(r["status"]=="SKIPPED_NO_MATCHING_CACHE" for r in split.values())
    results["different_scope"]=split
    write(root/"acceptance.json",dict(status="PASS",results=results,speed_protocol=speed_checks))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);main(p.parse_args().folder.resolve())
