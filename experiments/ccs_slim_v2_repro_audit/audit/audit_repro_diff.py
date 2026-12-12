"""Historical ledgers, matched reruns, and orthogonal solver seed/order interventions."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from tqdm import tqdm

from .common import (CACHE, ROOT, ON, OFF, TP, grouped_auc, contributions, stats,
                     read, write, sha, digest, csvfile)
from .solver import REFERENCE, equal, error, errors_at, solve
from .audit_lhg_multiseed import paired

GROUPS = (("p4_v2","tp"),("p4_v2","md"),("P2","md"))


def history(inputs, model, domain):
    if model=="P2":
        stage=Path(inputs.freeze["models"]["P2"]["checkpoint"]).parent
    else:
        stage=Path(read(inputs.v2/"selection.json")[model]["path"]).parent
    stage=stage.resolve(strict=True)
    name={"tp":"texturepoor","md":"megadepth"}[domain]
    summary_file=stage/"selected"/(name+".json")
    summary=read(summary_file)
    log=(stage/summary["pair_records"]).resolve(strict=True)
    if stage not in log.parents or summary["split"]!="dev" or int(summary["side"])!=1216:
        raise ValueError("Selected historical record is outside the development stage")
    with log.open() as stream:
        records=[json.loads(line) for line in stream if line.strip()]
    if len(records)!=len(inputs.order[domain]):
        raise ValueError(f"Historical cohort size mismatch: {log}")
    old={(str(q["scene"]),str(q["pair_id"])):q for q in records}
    if set(old)!=set(inputs.order[domain]):
        raise ValueError(f"Historical pair IDs differ: {log}")
    score=grouped_auc({k:x["error"] for k,x in old.items()})["overall"]
    if not np.isclose(score,summary["scene_equal"]["auc@10"],rtol=0,atol=1e-8):
        raise ValueError(f"Wrong selected ledger: {log}")
    return old,summary,log


def array_triplet(obj):
    for keys in (("p","q","score"),("kpts0","kpts1","scores"),("mkpts0","mkpts1","mconf")):
        if all(k in obj for k in keys):
            return tuple(np.asarray(obj[k]) for k in keys)
    return None


def historical_exports(old, log, domain):
    stage=log.parent.parent
    dirs=[log.parent,stage/"selected",stage/"cache"]
    for parent in tuple(dirs):
        dirs.extend([parent/"matches",parent/"pairs",parent/"matches"/domain,parent/"pairs"/domain])
    dirs=[p for p in dirs if p.is_dir()]
    found={}
    for key,row in old.items():
        inline=array_triplet(row)
        candidates=[]
        for label in ("match_file","matches_file","match_path","npz"):
            if isinstance(row.get(label),str):
                candidates.extend([log.parent/row[label], stage/row[label]])
        for directory in dirs:
            for stem in (digest(list(key)),key[1].replace("/","_")):
                candidates.append(directory/(stem+".npz"))
        meta=row.get("meta",row)
        if inline is None:
            for f in candidates:
                f=f.resolve()
                if stage not in f.parents or not f.is_file():
                    continue
                with np.load(f,allow_pickle=False) as data:
                    inline=array_triplet(data)
                    if inline is not None:
                        meta={**meta,**{k:data[k].tolist() for k in ("K0","K1","T_0to1","wh","scale","plans") if k in data}}
                        break
        if inline is not None:
            p,q,s=inline
            if p.shape!=(row["matches"],2) or q.shape!=p.shape or s.size!=len(p):
                raise ValueError(f"Historical coordinates do not match selected ledger for {key}")
            found[key]=(p,q,s.reshape(-1),meta)
    return found


def compare(a,b):
    p,q,s=a; u,v,t=b
    same_n=len(p)==len(u)
    ordered=same_n and np.array_equal(p,u) and np.array_equal(q,v)
    pmax=float(np.max(np.abs(p-u))) if same_n and len(p) else (0.0 if same_n else None)
    qmax=float(np.max(np.abs(q-v))) if same_n and len(p) else (0.0 if same_n else None)
    unordered=ordered
    if same_n and not ordered:
        x,y=np.column_stack((p,q)),np.column_stack((u,v))
        unordered=np.array_equal(x[np.lexsort(x.T[::-1])],y[np.lexsort(y.T[::-1])])
    return dict(count_equal=same_n,coords_ordered_equal=ordered,point_multiset_equal=unordered,
                order_only=unordered and not ordered,score_equal=same_n and np.array_equal(s,t),
                max_abs_xy0=pmax,max_abs_xy1=qmax)


def sample(keys, wanted=30):
    scenes=sorted({k[0] for k in keys})
    selected=[]
    for i,scene in enumerate(scenes):
        rows=[k for k in keys if k[0]==scene]
        n=min(len(rows),wanted//len(scenes)+(i<wanted%len(scenes)))
        selected.extend(rows[idx] for idx in np.linspace(0,len(rows)-1,n,dtype=int))
    return selected


def forward_probes(inputs, args, missing, out):
    request=[dict(model=model,domain=dom,scene=s,uid=uid) for (model,dom),keys in missing.items()
             for s,uid in sample(keys) if keys]
    if not request:
        return [],[]
    spec={"pairs":request,"selection":"scene-balanced evenly spaced frozen manifest order, no outcomes used"}
    folder=CACHE/"requests"/digest([inputs.ident["identity"],spec])
    folder.mkdir(parents=True,exist_ok=True)
    request_file=folder/"request.json";write(request_file,spec)
    details=[];profiles=[]
    for profile in ("deterministic_fp16","default_fp16"):
        env=os.environ.copy()
        if profile=="deterministic_fp16":
            env["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        else:
            env.pop("CUBLAS_WORKSPACE_CONFIG",None)
        result=folder/(profile+".json")
        cmd=[sys.executable,"-B","-m","experiments.ccs_slim_v2_repro_audit.audit.forwards",
             "--diag-run-dir",str(inputs.diag),"--v1-run-dir",str(inputs.v1),"--v2-run-dir",str(inputs.v2),
             "--profile",profile,"--request",str(request_file),"--result",str(result)]
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)
        fresh=read(result);profiles.append(fresh["settings"])
        lookup={g:history(inputs,*g)[0] for g in missing}
        for item in tqdm(fresh["paths"].values(),desc=f"compare {profile}",mininterval=2):
            row=item["item"];model,dom=row["model"],row["domain"]; key=(row["scene"],row["uid"])
            cur=inputs.pairs(model,ON,dom)[key]
            old=lookup[model,dom][key]
            exports=[]
            for f in item["files"]:
                with np.load(f,allow_pickle=False) as z:exports.append(array_triplet(z))
            rec=read(item["receipt"])
            meta_ok=all(np.array_equal(np.asarray(rec["meta"][k]),np.asarray(cur.meta[k]))
                        for k in ("K0","K1","T_0to1","wh"))
            if not meta_ok:raise ValueError("New forward calibration differs from current archive")
            e1=error(solve(cur.meta,*exports[0][:2],REFERENCE))
            e2=error(solve(cur.meta,*exports[1][:2],REFERENCE))
            repeated=compare(exports[0],exports[1]);current=compare(exports[0],cur.arrays())
            details.append(dict(model=model,domain=dom,scene=key[0],pair_id=key[1],profile=profile,
                archived_n=old["matches"],current_n=cur.row["n_matches"],replay_n=len(exports[0][0]),
                historical_count_equal=len(exports[0][0])==old["matches"],historical_pose_equal=equal(e1,old["error"]),
                historical_pose=old["error"],current_pose=cur.row["pose_error"],replay1_pose=e1,replay2_pose=e2,
                calibration_current_equal=meta_ok,plans=rec["plans"],
                **{"repeat_"+k:v for k,v in repeated.items()},**{"archive_"+k:v for k,v in current.items()}))
    csvfile(out/"forward_repeat_pairs.csv",details)
    return details,profiles


def run(inputs,solver,args,out):
    attr=[]; pair_table=[]; seed_table=[]; raw_table=[]; missing={}
    order_by_config={}
    for model,dom in GROUPS:
        current=inputs.pairs(model,ON,dom)
        old,summary,log=history(inputs,model,dom)
        historical=historical_exports(old,log,dom)
        missing[model,dom]=[k for k in current if k not in historical]
        original=solver.series(current,"original")
        shuffled=solver.series(current,"shuffle")
        order_by_config[model,dom]=shuffled
        archived={k:v["error"] for k,v in old.items()}
        observed=errors_at(original,REFERENCE)
        weights_old,weights_new=contributions(archived),contributions(observed)
        old_auc=grouped_auc(archived)["overall"]; now=grouped_auc(observed)["overall"]
        count_changed=0; changed_error=0; both=0; changed_contrib=0.0
        for key,cur in current.items():
            row=old[key];new_n=cur.row["n_matches"]
            cn=new_n!=row["matches"];ce=not equal(observed[key],row["error"],1e-6)
            impact=weights_new[key]-weights_old[key]
            count_changed+=cn;changed_error+=ce;both+=(cn and ce)
            if cn:changed_contrib+=impact
            pair_table.append(dict(model=model,domain=dom,scene=key[0],pair_id=key[1],historical_n=row["matches"],
               current_n=new_n,historical_error=row["error"],current_error=observed[key],count_changed=cn,
               error_changed=ce,macro_auc_contribution_change=impact))
            if key in historical:
                p,q,s,meta=historical[key]
                calib={k:bool(np.array_equal(meta[k],cur.meta[k])) if k in meta else None for k in ("K0","K1","T_0to1","wh")}
                raw_table.append(dict(model=model,domain=dom,scene=key[0],pair_id=key[1],
                    **compare((p,q,s),cur.arrays()),**{k+"_equal":v for k,v in calib.items()},
                    historical_scale=meta.get("scale",meta.get("plans")),current_original_wh=cur.meta["wh"],
                    historical_points_current_seed66_pose=error(solve(cur.meta,p,q,REFERENCE))))
        if model=="p4_v2":
            b=inputs.baseline["domains"][dom]
            if not np.isclose(b["auc10_delta"],now-old_auc) or len(b["pair_differences"])!=(count_changed+changed_error-both):
                raise ValueError("Historical reconstruction disagrees with baseline_reproduction.json")
        scene_file=inputs.diag/"scenes"/model/(ON+("_md" if model=="P2" else "")+".json")
        scenes=read(scene_file)[dom]
        for sc,value in grouped_auc(observed).items():
            if sc!="overall" and not np.isclose(value,scenes[sc]["auc@10"]):raise ValueError("Scene ledger mismatch")
        groups={}
        for mode,series in (("solver_seed",original),("order_fixed_solver66",shuffled)):
            scores=[]
            for seed in solver.seeds:
                values=errors_at(series,seed);aucs=grouped_auc(values)
                scores.append(aucs["overall"])
                seed_table.append(dict(model=model,domain=dom,intervention=mode,seed=seed,**aucs,
                            delta_original=aucs["overall"]-now,
                            changed_pairs=sum(not equal(values[k],observed[k]) for k in values)))
            groups[mode]=stats(scores)
        seed=groups["solver_seed"];order=groups["order_fixed_solver66"]
        attr.append(dict(model=model,domain=dom,pairs=len(current),historical_auc=old_auc,current_auc=now,
             observed_delta=now-old_auc,historical_raw_pairs=len(historical),count_changed=count_changed,
             error_changed=changed_error,count_and_error_changed=both,
             count_change_group_delta=changed_contrib,equal_count_group_delta=now-old_auc-changed_contrib,
             original_seed66_equal=len(current),solver_mean=seed["mean"],solver_std=seed["std"],solver_span=seed["span"],
             order_mean=order["mean"],order_std=order["std"],order_span=order["span"],order_min=order["minimum"],
             order_max=order["maximum"],order_min_delta=order["minimum"]-now,order_max_delta=order["maximum"]-now,
             selected_ledger=str(log.relative_to(ROOT)) if log.is_relative_to(ROOT) else str(log),ledger_sha=sha(log)))
    # Same permutation seeds and solver 66 for both arms reveal sensitivity hidden by the classic OpenCV RNG.
    control=solver.series(inputs.pairs("p4_v2",OFF,"tp"),"shuffle")
    lp,ls,_=paired(order_by_config["p4_v2","tp"],control,solver.seeds)
    csvfile(out/"lhg_order_control.csv",lp)
    csvfile(out/"historical_pair_differences.csv",pair_table)
    csvfile(out/"solver_order_controls.csv",seed_table)
    csvfile(out/"historical_raw_comparison.csv",raw_table,("model","domain","scene","pair_id","coords_ordered_equal"))
    repeats,profiles=forward_probes(inputs,args,missing,out)
    for row in attr:
        for profile in ("deterministic_fp16","default_fp16"):
            sub=[q for q in repeats if q["profile"]==profile and (q["model"],q["domain"])==(row["model"],row["domain"])]
            row[profile+"_pairs"]=len(sub)
            for key in ("repeat_count_equal","repeat_coords_ordered_equal","repeat_score_equal","repeat_point_multiset_equal",
                        "repeat_order_only","archive_coords_ordered_equal","archive_count_equal","historical_count_equal",
                        "historical_pose_equal","calibration_current_equal"):
                row[profile+"_"+key]=sum(q[key] for q in sub)
            if sub:
                for e in ("historical_pose","current_pose","replay1_pose","replay2_pose"):
                    row[profile+"_subset_"+e]=grouped_auc({(q["scene"],q["pair_id"]):q[e] for q in sub})["overall"]
    csvfile(out/"repro_diff_attribution.csv",attr)
    return dict(attribution=attr,profiles=profiles,paired_order=ls,solver_threads=1,library_default_threads=solver.default_threads)
