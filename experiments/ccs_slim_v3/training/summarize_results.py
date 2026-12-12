"""Rebuild all analysis tables from committed checkpoints, match exports and telemetry."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from experiments.ccs_slim_v2_diag.diag.protocol import csvfile,digest,read,verified,write,sha
from ..evaluation.comparisons import COMPARISONS,order_controls,migrations,interval
from ..evaluation.development import eval_signature, group_eval_key, timing_settings, timing_valid, valid_pair
from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as checkpoint_digest
from .options import EXP,BUDGET


def number(x,places=3):
    return f"{float(x):.{places}f}" if x is not None and x!="" else "—"


def csvrows(p):
    with p.open() as f:return list(csv.DictReader(f))


def table(rows,cols):
    def cell(v):
        if v is None or v=="":return "—"
        if isinstance(v,float):return number(v)
        return str(v).replace("|","/").replace("\n"," ")
    return "\n".join(["| "+" | ".join(cols)+" |","| "+" | ".join("---" for _ in cols)+" |",
        *["| "+" | ".join(cell(r.get(k)) for k in cols)+" |" for r in rows]])


def eval_data(path,label,expected):
    record=read(path/"eval.json")
    rows={}
    for p in sorted((path/"pairs").glob("*.json")):
        if not valid_pair(p,record["identity"]):raise ValueError(f"invalid pair receipt {p}")
        r=read(p)["payload"]["row"]
        dom="tp" if r["scene_id"] in ("1012","1026","1029") and r["pair_id"].startswith(r["scene_id"]+"/") else "md"
        key=(dom,r["scene_id"],r["pair_id"],r["direction"])
        if key in rows:raise ValueError("duplicate directional pair")
        rows[key]=r,p
    want={(d,s,i,"0to1") for d,items in expected.items() for s,i in items}
    if set(rows)!=want:raise ValueError(f"coverage mismatch {label}: {len(rows)}/{len(want)}")
    from experiments.ccs_slim_v2_diag.diag.metrics import aggregate
    for domain, items in expected.items():
        ordered = [rows[(domain,s,i,"0to1")][0] for s,i in items]
        metrics, scenes = aggregate(ordered, list(map(tuple,items)), domain)
        if metrics!=record["result"].get(domain) or scenes!=record["scenes"].get(domain):
            raise ValueError(f"evaluation summary differs from verified pairs: {path}")
    out=dict(model=label,eval_identity=record["identity"],scope=record["scope"],res=record["side"])
    for d,z in record["result"].items():
        for key,val in z.items():
            if key.startswith(("tp_","md_")) or key in ("lt_pct","halo_pct","lt_precision_pct","lt_epe_px","other_pct"):
                out[key]=val
        out[d+"_pairs"]=z["pairs"];out[d+"_failures"]=z["failures"]
        out[d+"_mean_matches"]=float(np.mean([r["n_matches"] for k,(r,f) in rows.items() if k[0]==d]))
    routes=[r["route"] for r,f in rows.values() if r.get("route",{}).get("deduplicated_edges") is not None]
    if routes:
        for k in ("raw_edges","deduplicated_edges","edges","d0_high","d0_eligible","d1_high","d1_eligible","predicted_union_blocks"):
            if k in routes[0]:out["mean_"+k]=float(np.mean([v[k] for v in routes]))
        out["over_budget_pairs"]=sum(v.get("truncated",0)>0 for v in routes)
        for d in (0,1):
            if out.get(f"mean_d{d}_eligible",0):out[f"high_ratio_d{d}"]=out[f"mean_d{d}_high"]/out[f"mean_d{d}_eligible"]
        n=sum(v.get("delta_count",0) for v in routes);out["delta_saturation_ratio"]=sum(v.get("delta_saturated",0) for v in routes)/n if n else None
    for band in ("lt","other"):
        rr=[r[band] for (d,*_),(r,_) in rows.items() if d=="md" and band in r]
        den=sum(v["den"] for v in rr);nr=sum(v["in_pool"] for v in rr)
        out.update({band+"_fixed_den":den,band+"_success":sum(v["success"] for v in rr),
                    band+"_gt_rank":sum(v["rank_sum"] for v in rr)/nr if nr else None,band+"_rank_den":nr})
    return out,rows


def speed(path):
    if not path.is_file():return {}
    p=read(path);c=p["clean"];segments=p["profile"]["segments"]
    return dict(median_ms=c["median_ms"],p95_ms=c["p95_ms"],infer_reserved_gib=c["peak_reserved"],infer_allocated_gib=c["peak_allocated"],
                speed_samples=c["n"],perf_identity=p["identity"],**{k+"_ms":v["median"] for k,v in segments.items()})


def baseline_stage(folder,entry,task,base):
    if not entry or entry["status"] not in ("measured","reused","resumed"):
        return False
    from ..evaluation.baselines import BASELINES, baseline_key, tree_valid
    if "native_baselines" not in base:
        return False  # Legacy runs cannot establish same-protocol baseline identity.
    name = folder.parent.name
    key = baseline_key(base, name, task, base["native_baselines"]["configs"][BASELINES[name]])
    if entry["identity"] != key or entry["scope"] != base["cohort"] or not tree_valid(folder,key):
        raise ValueError(f"baseline identity, file integrity or scope mismatch: {folder}")
    if task=="development":
        details=read(folder/"eval.json")
        if (details["scope"],details["identity"],details["label"],details["side"])!=(base["cohort"],key,name,1216):
            raise ValueError(f"baseline evaluation identity mismatch {folder}")
    elif not timing_valid(folder, key, timing_settings(base)):
        raise ValueError(f"baseline device, timing protocol or sample mismatch {folder}")
    return True


def group_evidence(stage, group, cfg, lineage, base):
    """Bind every metric used for the current model to its committed R1216 weights."""
    pointer = stage/"last.json"
    dev, perf = stage/"dev", stage/"speed/perf.json"
    if not pointer.exists():
        if (dev/"eval.json").exists() or perf.exists():
            raise ValueError(f"evaluation or timing has no committed checkpoint: {stage}")
        return None, {}, {}
    last = read(pointer)
    stage_id = checkpoint_digest([lineage, cfg, group])
    if last["identity"]!=stage_id or sha(stage/last["path"])!=last["sha256"]:
        raise ValueError(f"checkpoint group or digest mismatch: {stage}")
    dev_id = group_eval_key(stage_id,group,1216,last["sha256"],base["cohort"],eval_signature(base))
    marker = stage/"stage.json"
    if marker.is_file():
        done = read(marker)
        if (done["identity"],done["result"]["dev"],done["result"]["checkpoint"])!=(stage_id,dev_id,last):
            raise ValueError(f"stage receipt is for a different group or checkpoint: {stage}")
    coverage = {}
    ledger = dev/"pair_coverage.json"
    if ledger.is_file():
        record = read(ledger)
        if (record["identity"],record["label"],record["scope"],record["side"])!=(dev_id,group,base["cohort"],1216):
            raise ValueError(f"coverage identity mismatch: {stage}")
        coverage = {(r["domain"],r["scene"],r["pair_id"],r["direction"]):r for r in record["pairs"]}
        expected = {(d,s,i,"0to1") for d,pairs in base["samples"].items() for s,i in pairs}
        if set(coverage)!=expected or len(coverage)!=len(record["pairs"]):
            raise ValueError(f"coverage IDs mismatch: {stage}")
    evaluation = None
    if (dev/"eval.json").is_file() and (not coverage or record["status"]=="complete"):
        ev = read(dev/"eval.json")
        if (ev["identity"],ev["label"],ev["side"],ev["scope"])!=(dev_id,group,1216,base["cohort"]):
            raise ValueError(f"evaluation belongs to a different group or checkpoint: {stage}")
        evaluation = eval_data(dev, group, base["samples"])
    if perf.exists() and not timing_valid(perf.parent,checkpoint_digest([stage_id,last["sha256"]]),timing_settings(base)):
        raise ValueError(f"timing belongs to a different group, checkpoint or device: {stage}")
    return evaluation, speed(perf), coverage


def entropy_summary(root):
    folder=root/"frozen_routes";summed={}
    for first in sorted((folder/"K6/pairs").glob("*.grid.npz")):
        second=folder/"K12/pairs"/first.name
        if not second.is_file():continue
        with np.load(first) as x,np.load(second) as y:
            if not np.array_equal(x["source"],y["source"]) or not np.array_equal(x["target"],y["target"]):
                raise ValueError("MD K6 / K12 geometry mismatch")
            w=1216//8;t=x["target"].astype(np.int64)
            target_block=(t//w//4)*(w//4)+(t%w)//4
            block_pair=x["source_block"]*(w//4)**2+target_block
            for lo,hi in ((0,.5),(.5,.75),(.75,.9),(.9,1.)):
                for name,is_lt in (("LT",True),("Other",False)):
                    keep=(x["entropy"]>=lo)&((x["entropy"]<hi) if hi<1 else (x["entropy"]<=hi))&(((x["flags"]&1)>0)==is_lt)
                    before,after=[(z["flags"]&32)>0 for z in (x,y)]
                    h6,h12=[((z["flags"]&2)>0)&((z["flags"]&4)>0) for z in (x,y)]
                    p6,p12=x["block"],y["block"]
                    counts=dict(den=int(keep.sum()),block_pair_den=len(np.unique(block_pair[keep])),
                        correct_blocks_k6=len(np.unique(block_pair[keep&p6])),correct_blocks_k12=len(np.unique(block_pair[keep&p12])),
                        correct_blocks_added=len(np.unique(block_pair[keep&~p6&p12])),halo_edges_k6=int((keep&h6).sum()),
                        halo_edges_k12=int((keep&h12).sum()),halo_added=int((keep&~h6&h12).sum()),success_k6=int((keep&before).sum()),
                        success_k12=int((keep&after).sum()),rescued=int((keep&~before&after).sum()),lost=int((keep&before&~after).sum()))
                    item=summed.setdefault((name,lo,hi),dict(band=name,entropy_low=lo,entropy_high=hi,pairs=0))
                    item["pairs"]+=1
                    for k,v in counts.items():item[k]=item.get(k,0)+v
    result=list(summed.values())
    for row in result:row["net"]=row["rescued"]-row["lost"]
    csvfile(root/"entropy_mechanism_summary.csv",result,("band","entropy_low","entropy_high","den"))
    return result


def train_data(root,group,budget):
    out={};stats=[];routing=[];all_ids=[];total_s=wall=formal_wall=0.
    for side,start,end in ((1024,0,budget[0]),(1216,budget[0],sum(budget))):
        d=root/"groups"/group/f"R{side}"
        if not (d/"last.json").exists():continue
        last=read(d/"last.json")
        if sha(d/last["path"])!=last["sha256"]:raise ValueError("committed checkpoint checksum mismatch")
        updates=[read(d/"updates"/f"{step:06d}.json") for step in range(start+1,last["step"]+1)]
        if any(x["cursor"]!=16*x["step"] or len(x["pair_ids"])!=16 for x in updates):raise ValueError("invalid exposure")
        if not updates:continue
        for x in updates:
            all_ids.extend(x["pair_ids"])
            keys=("route_den","route_hits","predicted_halo_hits","retained_gt","gt_blocks","injected_blocks","missing_blocks","topm_predicted_hits","injected_hypotheses","predicted_union_blocks","post_injection_blocks","edges","raw_edges","deduplicated_edges")
            m=x["metrics"]
            predicted=m["gt_blocks"]-m["missing_blocks"]
            routing.append(dict(group=group,side=side,step=x["step"],gt_injection_probability=x["injection"],
                predicted_gt_blocks=predicted,gt_blocks_after_injection=predicted+m["injected_blocks"],
                **{k:m.get(k) for k in keys}))
        duration=sum(x["seconds"] for x in updates);total_s+=duration
        wall+=read(d/"wall.json")["seconds"] if (d/"wall.json").exists() else 0.
        for completed in (d/"formal/attempts").glob("*/result.json"):
            formal_wall+=max(0.,completed.stat().st_mtime-(completed.parent/"job.json").stat().st_mtime)
        actual=sorted({x["micro"] for x in updates})
        mem=[x["memory"] for x in updates]
        out.update({f"micro_R{side}":",".join(map(str,actual)),f"updates_R{side}":len(updates),f"s_step_R{side}":duration/len(updates),
            f"pairs_s_R{side}":16*len(updates)/duration,f"reserved_R{side}":max(x["reserved_gib"] for x in mem),
            f"min_free_R{side}":min(x["min_free_gib"] for x in mem),f"allocated_R{side}":max(x["allocated_gib"] for x in mem),
            f"process_R{side}":max(x["peak_process_gib"] for x in mem),f"head_only_R{side}":sum(x["phase"]=="head_only" for x in updates)})
        totals={k:sum(x["texture"].get(k,0) for x in updates) for k in updates[0]["texture"]}
        if totals["after"]-totals["before"]!=totals["gained"]-totals["lost"]:raise ValueError("unbalanced LT changes")
        rr=dict(model=group,res=side,first_visit=16*start,last_visit=last["cursor"]-1,frequency=8,**totals)
        for k,den,kout in (("before","den","before_fraction"),("after","den","after_fraction"),("triggered","visits","trigger_rate"),
                           ("area","pixels","all_views_coverage"),("area","selected_pixels","selected_view_coverage")):
            rr[kout]=totals[k]/totals[den] if totals[den] else None
        rr["gradient_projection_share"]=None
        stats.append(rr)
        out["checkpoint_sha"]=last["sha256"]
    out.update(exposures=len(all_ids),unique_physical_pairs=len(set(all_ids)),visit_order_sha=digest(all_ids),
               net_train_s=total_s,train_plus_validation_wall_s=formal_wall,probe_train_eval_wall_s=wall,
               initial_sha=read(root/"groups"/group/"initial.json")["sha256"] if (root/"groups"/group/"initial.json").is_file() else None)
    return out,stats,routing


def rebuild(root):
    root=Path(root).resolve();cfg=read(root/"resolved_config.json");args=cfg["arguments"];mode=args["mode"]
    ident=read(root/"identity.json");active=read(root/"active_execution.json") if (root/"active_execution.json").is_file() else ident
    base=active["details"]["base"];expected=base["samples"];scope=base["cohort"]
    inputs=root/"reference_inputs";inputs.mkdir(exist_ok=True)
    sources={"historical.csv":Path(args["v2_report"])/"final_comparison.csv",
        "1029_pairs.csv":Path(args["repo_root"])/"experiments/ccs_slim_v2_repro_audit/reports/1029_pairs.csv",
        "historical_reproduction.json":Path(args["diag_run_dir"])/"baseline_reproduction.json",
        "external.csv":Path(args["diag_run_dir"])/"external_baselines.csv",
        "old_sweep.csv":Path(args["diag_run_dir"])/"sweep_k_thr.csv"}
    for n,p in sources.items():
        q=inputs/n
        if not q.exists() and p.is_file():shutil.copyfile(p,q)
    if sha(inputs/"1029_pairs.csv")!=ident["details"]["old_1029"]:raise ValueError("historical 1029 changed")
    rows=[dict(r,historical_origin=r.get("origin"),origin="imported",scope="historical") for r in csvrows(inputs/"historical.csv")]
    if (inputs/"external.csv").exists():
        rows += [dict(r,model=r["method"],origin="external_archive",scope="historical") for r in csvrows(inputs/"external.csv") if r["method"] in ("JamMa","SURE")]
    rows.append(dict(model="Phase B external (36)",origin="historical_background",scope="old_36",historical_reported_pairs=36,
                     missing_reason="Phase B lacks verifiable same-protocol pair records in the archived diagnosis"))
    if (root/"external_current.json").is_file():
        rows.extend(dict(v,model=v.get("method",k),origin="current_external",scope=scope) for k,v in read(root/"external_current.json").items())
    old_eval=root/"engineering_replay/before_fp16_freeze/eval_baselines_unified/P4_v2/development"
    if (old_eval/"eval.json").exists():
        prior,_=eval_data(old_eval,"P4_v2_before_kernel_freeze",expected)
        prior.update(origin="superseded_smoke_forward",scope="archived_smoke",missing_reason="pre-registry Triton tuning drift across processes")
        rows.append(prior)
    if checkpoint_digest(ident["details"])!=ident["identity"] or checkpoint_digest(active["details"])!=active["identity"]:
        raise ValueError("run identity checksum mismatch")
    if cfg["groups"]!=active["details"]["groups"] or (active is not ident and active["checkpoint_lineage"]!=ident["identity"]):
        raise ValueError("resolved model configuration or checkpoint lineage mismatch")
    sets={};current={};texture=[];routing=[];pair_status={}
    unified=read(root/"eval_baselines_unified/stage.json") if (root/"eval_baselines_unified/stage.json").exists() else {}
    for name in ("P4_v2","P3_v1","P1"):
        folder=root/"eval_baselines_unified"/name
        measured=dict(model=name,origin="same_machine_baseline",scope=scope,checkpoint_sha=base["checkpoint"][{"P4_v2":"p4_v2","P3_v1":"P3","P1":"P1"}[name]])
        entry = unified.get(name+"/development", {})
        ledger = folder/"development/pair_coverage.json"
        if ledger.is_file() and entry.get("status") in ("running","measured","resumed","reused"):
            coverage_record = read(ledger)
            if coverage_record["identity"]==entry["identity"]:
                pair_status[name] = {(r["domain"],r["scene"],r["pair_id"],r["direction"]):r for r in coverage_record["pairs"]}
                measured["over_budget_pairs"] = sum(r["status"]=="edge_budget_exceeded" for r in coverage_record["pairs"])
        if baseline_stage(folder/"development",entry,"development",base):
            z,sets[name]=eval_data(folder/"development",name,expected);measured.update(z)
        elif name!="P1":measured["missing_reason"]="unified baseline unavailable"
        if baseline_stage(folder/"speed",unified.get(name+"/speed"),"speed",base):measured.update(speed(folder/"speed/perf.json"))
        rows.append(measured);current[name]=measured
    for u in sorted((root/"frozen_routes").glob("*/eval.json")):
        if u.parent.name in ("K6","K12"):continue
        z,_=eval_data(u.parent,"P4_"+u.parent.name,expected)
        rows.append(dict(z,origin="same_frozen_weight",checkpoint_sha=base["checkpoint"]["p4_v2"],**speed(u.parent/"speed/perf.json")))
    for group in args["models"]:
        d=root/"groups"/group
        z,stats,rt=train_data(root,group,BUDGET[mode]);texture.extend(stats);routing.extend(rt)
        evaluation, timing, pair_status[group] = group_evidence(d/"R1216",group,cfg["groups"][group],ident["identity"],base)
        if evaluation is not None:
            ev,sets[group]=evaluation;z.update(ev)
        if pair_status[group]:
            z["over_budget_pairs"]=sum(r["status"]=="edge_budget_exceeded" for r in pair_status[group].values())
        z.update(timing);z.update(model=group,origin="current_training",scope=scope)
        rows.append(z);current[group]=z
    ledgers=[current[g] for g in args["models"] if current[g].get("exposures")==sum(BUDGET[mode])*16]
    if len({r["initial_sha"] for r in ledgers})>1 or len({r["visit_order_sha"] for r in ledgers})>1:
        raise ValueError("training groups differ in initialization or exposure sequence")
    for row in rows:
        if row.get("scope")==scope:
            row.update(mode=mode,eval_precision="float16",solver_sha=base["solver"],manifest_sha=digest(base["manifest"]),
                       device=base["hardware"]["uuid"],eval_aggregation="equal_scene",active_R1216=1200,
                       fp16_kernel_sha=base["forward"].get("fp16_kernel_sha"),run_id=root.name,code_identity=active["identity"])
    csvfile(root/"texture_supervision.csv",texture);csvfile(root/"training_routes.csv",routing)
    from ..data.texture_dropout import parameters
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as update_digest
    aug_visits=[]
    for group in args["models"]:
        enabled=cfg["groups"][group]["texdrop"]
        for path in sorted((root/"groups"/group).glob("R*/updates/*.json")):
            update=read(path)
            if update["step"]>read(path.parents[1]/"last.json")["step"]:continue
            keys=[];triggered=0
            for j,uid in enumerate(update["pair_ids"],start=update["cursor"]-16):
                params=parameters(266,j) if enabled else {}
                keys.append(int(hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:15],16))
                triggered+=bool(params)
                if enabled and j%8==0:
                    aug_visits.append(dict(model=group,side=update["resolution"],step=update["step"],visit=j,pair_id=uid,
                                           trigger=bool(params),views=list(params),parameters=params))
            if update_digest(keys)!=update["augmentation_sha"] or triggered!=update["texture"]["triggered"]:
                raise ValueError("augmentation replay differs from committed worker output")
    csvfile(root/"augmentation_visits.csv",aug_visits,("model","side","visit","pair_id","trigger","views","parameters"))
    mechanism=entropy_summary(root)
    orders=order_controls(root,sets,scope)
    matrices,geometry=migrations(root,sets,inputs/"1029_pairs.csv",scope)
    order_summary=[]
    for contrast in sorted({r["comparison"] for r in orders}):
        for domain in ("tp","md"):
            for scene in sorted({r["scene"] for r in orders if r["comparison"]==contrast and r["domain"]==domain}):
                seg=[r for r in orders if (r["comparison"],r["domain"],r["scene"])==(contrast,domain,scene)]
                values=[r["delta_points"] for r in seg if r["permutation"]>=0]
                original=next(r["delta_points"] for r in seg if r["permutation"]==-1)
                order_summary.append(dict(comparison=contrast,domain=domain,scene=scene,n_permutations=len(values),original=original,
                      mean=float(np.mean(values)),std=float(np.std(values,ddof=1)),minimum=min(values),maximum=max(values),
                      positive=sum(x>0 for x in values),solver_seed=66))
    csvfile(root/"order_summary.csv",order_summary)
    resources=[];per_pair=[]
    for group in args["models"]:
        for side in (1024,1216):
            stage=root/"groups"/group/f"R{side}"
            if not (stage/"probe/trials.json").is_file():continue
            for micro,trial in read(stage/"probe/trials.json").items():
                m=trial.get("memory") or {}
                resources.append(dict(model=group,side=side,scope="probe",micro=int(micro),status=trial["status"],expected_gib=trial.get("expected"),
                      free_before_gib=trial.get("free"),pairs_s=trial.get("pairs_s"),peak_reserved=m.get("reserved_gib"),
                      peak_allocated=m.get("allocated_gib"),peak_process=m.get("peak_process_gib"),min_free=m.get("min_free_gib"),reason=trial.get("reason") or trial.get("error")))
            if (stage/"stage.json").is_file():
                attempts=[read(p) for p in (stage/"formal/attempts").glob("*/result.json")]
                memories=[r["memory"] for r in attempts if r["status"]=="PASS" and r.get("memory")]
                resources.append(dict(model=group,side=side,scope="formal_and_validation",status="PASS",micro=current[group].get(f"micro_R{side}"),
                       peak_reserved=max(m["reserved_gib"] for m in memories),peak_allocated=max(m["allocated_gib"] for m in memories),
                       peak_process=max(m["peak_process_gib"] for m in memories),min_free=min(m["min_free_gib"] for m in memories)))
    csvfile(root/"resources.csv",resources)
    route_sets=dict(sets)
    for ev in sorted((root/"frozen_routes").glob("*/eval.json")):
        subset={}
        for f in (ev.parent/"pairs").glob("*.json"):
            r=read(f)["payload"]["row"]
            key=("md" if "lt" in r else "tp",r["scene_id"],r["pair_id"],r["direction"])
            subset[key]=r,f
        route_sets["frozen_"+ev.parent.name]=subset
    for label,items in route_sets.items():
        for (domain,scene,uid,direction),(r,f) in items.items():
            if not r.get("route"):continue
            per_pair.append(dict(model=label,domain=domain,scene=scene,pair_id=uid,direction=direction,resolution=r["resolution"],
                                 route_kind="predicted_no_GT",n_matches=r["n_matches"],**r["route"]))
    csvfile(root/"routing_costs.csv",per_pair)
    coverage=[]
    for label,folder in [(g,root/"groups"/g/"R1216/dev") for g in args["models"]]+[(g,root/"eval_baselines_unified"/g/"development") for g in ("P4_v2","P3_v1")]:
        for domain,items in expected.items():
            for scene,uid in items:
                key=(domain,scene,uid,"0to1")
                observed=pair_status.get(label,{}).get(key,{})
                if key in sets.get(label,{}):
                    row=sets[label][key][0]
                    observed=dict(status=row["solver_status"],matches=row["n_matches"])
                coverage.append(dict(model=label,domain=domain,scene=scene,pair_id=uid,direction="0to1",
                    status=observed.get("status","missing"),matches=observed.get("matches"),
                    reason=observed.get("reason") if observed else "matching pair receipt unavailable"))
    csvfile(root/"coverage_status.csv",coverage)
    diffs=[];cis={}
    for new,old in COMPARISONS:
        if new not in args["models"]:continue
        z=dict(comparison=f"{new}-{old}",new=new,reference=old,scope=scope)
        for label,model in (("new",new),("reference",old)):
            for t in (x for x in texture if x["model"]==model):
                z[f"{label}_LT_change_R{t['res']}"]=t["after"]-t["before"]
                z[f"{label}_LT_den_R{t['res']}"]=t["den"]
        if new.endswith("_texdrop"):
            z["texture_mechanism"]=("NOT_EVALUATED" if scope=="smoke" else
                "measured exposure increased" if all(z.get(f"new_LT_change_R{s}",0)>0 for s in (1024,1216)) else "no attribution to increased effective LT")
        if new not in sets or old not in sets:z["method_decision"]="INSUFFICIENT_EVIDENCE"
        else:
            for k in ("tp_auc10","md_auc10","tp_1012_auc10","tp_1026_auc10","tp_1029_auc10","median_ms","mean_deduplicated_edges","infer_reserved_gib"):
                a,b=current[new].get(k),current[old].get(k)
                z[k+"_delta"]=a-b if a is not None and b is not None else None
            if scope=="smoke":z["method_decision"]="NOT_EVALUATED"
            else:
                ci=interval(sets[new],sets[old]);cis[z["comparison"]]=ci
                z.update(ci_low=ci["low"],ci_high=ci["high"])
                if old == "P4_v2":
                    z["method_decision"] = "REFERENCE_ONLY"
                else:
                    passed=z["tp_auc10_delta"]>0 and z["md_auc10_delta"]>=-.5
                    z["method_decision"]=("CANDIDATE_UNCERTAIN" if ci["low"]<=0 else "CANDIDATE") if passed else "NO_GO"
        diffs.append(z)
    csvfile(root/"contrasts.csv",diffs);write(root/"paired_intervals.json",cis)
    equivalents=[]
    metric_keys=("tp_auc5","tp_auc10","tp_auc20","md_auc5","md_auc10","md_auc20","tp_1012_auc10","tp_1026_auc10",
                 "tp_1029_auc10","lt_pct","other_pct","halo_pct","lt_precision_pct","lt_epe_px","tp_epi_consist",
                 "tp_cov_32px","tp_cov1_32px","md_mean_matches","tp_mean_matches","md_failures","tp_failures",
                 "mean_deduplicated_edges","median_ms","p95_ms","infer_reserved_gib")
    for g in args["models"]:
        for ref in ("P4_v2","P3_v1","P1"):
            for k in metric_keys:
                x,y=current[g].get(k),current[ref].get(k)
                if x is not None and y is not None:equivalents.append(dict(model=g,reference=ref,scope=scope,metric=k,new_value=x,reference_value=y,delta=x-y))
    csvfile(root/"baseline_metric_deltas.csv",equivalents)
    decisions=[]
    p1=current.get("P1",{});p4=current.get("P4_v2",{})
    for g in args["models"]:
        x=current[g];decision=dict(model=g,precision="NOT_EVALUATED",deployment="NOT_EVALUATED",sealed_eligible=False)
        if mode in ("medium","full"):
            complete=all(n in sets for n in (g,"P4_v2","P3_v1")) and x["exposures"]==sum(BUDGET[mode])*16
            if complete:
                ci=interval(sets[g],sets["P4_v2"])
                gain=x["tp_auc10"]-p4["tp_auc10"];md=x["md_auc10"]-p4["md_auc10"];accuracy=gain>0 and md>=-.5
                measured=all(x.get(k) is not None and p1.get(k) is not None for k in ("median_ms","infer_reserved_gib"))
                deploy=measured and accuracy and x["median_ms"]<=1.1*p1["median_ms"] and x["infer_reserved_gib"]<=.4*p1["infer_reserved_gib"]
                tag="CANDIDATE_UNCERTAIN" if ci["low"]<=0 else "CANDIDATE"
                decision.update(precision=tag if accuracy else "NO_GO",deployment=(tag if deploy else "NO_GO") if measured else "INSUFFICIENT_EVIDENCE",
                    tp_vs_p4=gain,md_vs_p4=md,interval=ci,sealed_eligible=bool(deploy and ci["low"]>0),
                    tp_vs_p3=x["tp_auc10"]-current["P3_v1"]["tp_auc10"],md_vs_p3=x["md_auc10"]-current["P3_v1"]["md_auc10"],
                    checkpoint=x["checkpoint_sha"],code=digest(base["code"]),solver=base["solver"])
            else:decision.update(precision="INSUFFICIENT_EVIDENCE",deployment="INSUFFICIENT_EVIDENCE")
        decisions.append(decision)
    sealed={k:"NOT_RUN" for k in ("Texture-Poor 14 test","MegaDepth-1500","ScanNet-1500")}
    gate=dict(mode=mode,scope=scope,science="NOT_EVALUATED" if mode=="smoke" else "DEVELOPMENT_ONLY",contrasts=diffs,
              decisions=decisions,sealed=sealed,allow_automatic_sealed=False,coverage={d:len(v) for d,v in expected.items()})
    if mode=="short":
        by={r["comparison"]:r.get("method_decision","") for r in diffs}
        b=by.get("adaptive-fixed8","");c=by.get("adaptive_texdrop-adaptive","")
        gate["next_manual_decision"]="short fixed8_texdrop (D)" if c.startswith("CANDIDATE") and not b.startswith("CANDIDATE") else "review eligible contrasts" if b.startswith("CANDIDATE") or c.startswith("CANDIDATE") else "no supported combined extension"
    write(root/"gate_receipt.json",gate)
    program="bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh"
    handoff={}
    for m,groups in (("short","fixed8,adaptive,adaptive_texdrop"),("medium","adaptive,adaptive_texdrop"),("full","adaptive,adaptive_texdrop")):
        cmd=f"{program} --mode {m} --gpu 0 --models {groups} --vram-cap-gib 44.0 --run-id v3_{m}_01"
        handoff[m]=dict(manual_launch=f"tmux new-session -d -s ccs_v3_{m} '{cmd}'",attach=f"tmux attach -t ccs_v3_{m}",
                         resume=cmd+" --resume-pipeline",per_model_exposures=sum(BUDGET[m])*16)
    write(root/"handoff.json",dict(repo=args["repo_root"],commands=handoff,stop_after=mode,
          medium_full_selection="choose groups from complete Short contrasts; examples compare B and C"))
    if active is not ident:
        write(root/"execution_provenance.json",dict(checkpoint_lineage=ident["identity"],active_execution=active["identity"],
              original_forward=ident["details"]["base"]["forward"],current_forward=base["forward"],
              revision_files=sorted(p.name for p in (root/"execution_revisions").glob("*.json"))))
    if (inputs/"old_sweep.csv").is_file():
        deploy_rows=[dict(r,origin="imported_deployment_reference",model="P4_v2_K6_thr0.2",scope="historical") for r in csvrows(inputs/"old_sweep.csv")
                     if str(r.get("k"))=="6" and r.get("thr") in (".2","0.2") and r.get("model","p4_v2")=="p4_v2" and not r.get("top_n") and r.get("residual","1")=="1"]
        if deploy_rows:rows.append(deploy_rows[0])
    csvfile(root/"final_comparison.csv",rows)
    cols=["model","origin","scope","md_pairs","tp_pairs","md_auc5","md_auc10","md_auc20","tp_auc5","tp_auc10","tp_auc20","median_ms","infer_reserved_gib"]
    overview=table(rows,cols)
    (root/"final_comparison.md").write_text("# CCS-SLiM v3 开发集对照\n\n"+overview+"\n\n"+table(diffs,["comparison","tp_auc10_delta","md_auc10_delta","mean_deduplicated_edges_delta","median_ms_delta","method_decision"])+"\n")
    trainrows=[current[g] for g in args["models"]]
    perfcols=["model","backbone_ms","ccfi_ms","bbr_routing_dedup_ms","bbr_sparse_logits_softmax_ms","lhg_disambiguation_ms","fine_rru_ms","other_postprocess_ms","median_ms"]
    report=["# CCS-SLiM v3 研究报告",f"{mode} / {root.name}。干净 Dev 覆盖 MD {len(expected['md'])} 对、TP {len(expected['tp'])} 对。主指标为场景等权 AUC@10（0–100）。",
            "Smoke 只检验软件接线，科学结果未评估。" if scope=="smoke" else "本轮以配对原始顺序、确定性 FP16 前向和固定 solver seed 66 计主表，区间仅适用于三个固定场景。",
            "## 训练与资源",table(trainrows,["model","updates_R1024","updates_R1216","micro_R1024","micro_R1216","s_step_R1024","s_step_R1216","pairs_s_R1024","pairs_s_R1216","net_train_s","train_plus_validation_wall_s","probe_train_eval_wall_s","reserved_R1024","reserved_R1216","min_free_R1024","min_free_R1216"]),
            "净训练含正式更新的数据等待与反传。阶段墙钟另含探档、提交和开发验证。训练用原生 BF16 CUDA 反传；验证、测速和缓存复算遵循补丁的确定性 FP16 前向。",
            "## 原生 LHG 与路由","逐对生产前向使用一次行 LSE 和一次列 LSE。Top-5 使用行内 z 分数的边 logits 加 0.25 倍块分数；训练沿用 GT 注入退火。完整稀疏边集在残差写回后归一化。MD 诊断的额外旧排名归一化在 matcher 计时外。",table(trainrows,perfcols),
            "七段单位为 ms，中位数来自独立插桩前向。LHG 段包含最后的全边 DS。原生 P1 粗匹配在 sparse 段另有子项；其他段保留未归属时间。干净延迟按整网单独计时。",
            table(mechanism,["band","entropy_low","entropy_high","den","correct_blocks_added","halo_added","success_k6","success_k12","rescued","lost","net"]),
            "MD 机制计数来自冻结同权重的 K6 和 K12 两次前向，评估关闭 GT 注入。训练阶段的预测块命中和注入后保留数分别见 training_routes.csv。",
            "## 固定分母的有效监督",table(texture,["model","res","sampled","before","after","den","gained","lost","trigger_rate","selected_view_coverage"]),
            "源侧每八次逻辑访问抽样一次。训练噪声与平坦区的反向变化计入 lost。历史梯度投影份额约 2.96%，本次未复测。","## 位姿、排列与 1029",overview,
            table(diffs,["comparison","tp_auc10_delta","md_auc10_delta","tp_1012_auc10_delta","tp_1026_auc10_delta","tp_1029_auc10_delta","method_decision"]),
            "order_sensitivity.csv 保留固定求解种子下的原顺序和每次排列。1029_migration.csv 按相同方向与 ID 列出各个迁移格和救回、丢失 ID；1029_geometry.csv 给出全部和旧双超固定列表的实际覆盖、几何分子和两端网格覆盖。",
            table([r for r in order_summary if r["scene"]=="scene_equal" and r["domain"]=="tp"],["comparison","n_permutations","original","mean","std","minimum","maximum","positive"]),
            table([r for r in geometry if r["comparison"]=="adaptive-P4_v2"],["cohort","model","observed","expected","eligible_epi_points","matches_evaluable","epi_pooled","epi_cov0_pair_mean","epi_cov1_pair_mean","final_successes","rescued","lost"]),
            "## 历史与边界","历史 P4 存在 OUTPUT_DIFFERENCES。配对差值使用本次同协议、同覆盖的基线。外部缺项及其来源见主 CSV，历史小样本单独登记。三个封存域均为 NOT_RUN。",
            "R1216 保留两次原生 RRU 运算的激活。推理采用合法训练访问 0 校准的原生 Triton 内核配置；两次分辨率与各组共享该配置。首次 Smoke 的未固定选核复评另列，详细执行身份见 identity.json、active_execution.json 和 execution_repair.json。" if (root/"execution_repair.json").exists() else "推理的 Triton 配置哈希保存在前向身份中。",
            f"本轮每模型预算 {sum(BUDGET[mode])*16:,} 对。历史 128k 与 Full 256k 的结果分别报告。","## 手动启动命令",(EXP/"README.md").read_text() if (EXP/"README.md").exists() else "见 v3 入口 --help。"]
    (root/"FINAL_RESEARCH_REPORT.md").write_text("\n\n".join(report)+"\n")
    neg=["# 负结果与测量边界",f"当前科学状态 {gate['science']}。", "历史复现出现模型输出漂移；原始 OpenCV 点序敏感性单列。"]
    if scope=="smoke":neg.append("两对 MD 的性能中位与 P95 仅用于调试。1029 的两对只能验证矩阵与固定 ID 交集的接线。")
    if (root/"execution_repair.json").exists():
        neg.append("R1216 的原始 RRU 梯度重计算失败，未提交该更新。改为保留激活后重新探档；独立诊断重放不计正式曝光。另一次恢复发现 FP16 内核自动选档使新进程坐标不同，前次复评已归档并退出主对照。")
    neg.extend(f"{r['comparison']} {r['method_decision']}" for r in diffs)
    neg.extend(f"{r['model']}：{r.get('reason')}" for r in rows if r.get("status")=="SKIPPED")
    (root/"NEGATIVE_RESULTS.md").write_text("\n\n".join(neg)+"\n")
    write(root/"analysis_sources.json",{str(p.relative_to(EXP)):sha(p) for p in (Path(__file__),EXP/"evaluation/comparisons.py")})
    return gate


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);rebuild(p.parse_args().run)
