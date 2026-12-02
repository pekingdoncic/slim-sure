"""Read only development and efficiency artifacts. Never infer cell outcomes from averages."""
import csv
import json
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np
from ..common import DEV, EXP, HISTORY, OLD, digest, maybe, read, sha

LABELS={"p0":"P0","p1":"P1","p2":"P2","p3_v2":"P3_v2","p4_v2":"P4_v2","p3_route_ctrl":"p3_route_ctrl"}
SPLITS=dict(md="megadepth_dev_pairs",tp="texturepoor_val_pairs")


def expected():
    return {d:{(str(r["scene"]),str(r["pair_id"])) for r in read(OLD/"manifests"/(m+".json"))}
            for d,m in SPLITS.items()}


def measurement(path,issues=None):
    try:
        return maybe(path)
    except (ValueError,OSError) as exc:
        if issues is not None:
            issues.append(f"unreadable {path}: {exc}")
        return {}


def jsonlines(path,issues=None):
    if path.is_file():
        with path.open() as fp:
            for line in fp:
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    if issues is None:
                        raise
                    issues.append(f"incomplete record in {path}: {exc}")
                    return


def history_layout(path):
    path=Path(path)
    if path.is_file():
        parent=path.parent.parent if path.parent.name=="final" else path.parent
    else:
        parent=path
    if path.is_file() and path.suffix==".json" and path.name not in ("progress.json","model_freeze.json"):
        pointer=read(path)
        if "report_dir" in pointer:
            parent=(path.parent/pointer["report_dir"]).resolve()
            run=pointer.get("run_id") or maybe(parent/"progress.json").get("run_id",parent.name)
            output=(path.parent/pointer["output_root"]).resolve()
            return parent,run,output
    progress=measurement(parent/"progress.json")
    run=progress.get("run_id",parent.name)
    output=parent.parents[2]/"outputs"/"medium" if len(parent.parents)>=3 else parent/"outputs"
    if (parent/"outputs").is_dir():
        output=parent/"outputs"
    if not progress and path.is_file() and path.suffix==".csv" and path.name!="final_comparison.csv":
        with path.open() as fp:
            ids={r["run_id"] for r in csv.DictReader(fp) if r.get("run_id") and "md_dev_auc10" in r}
        if len(ids)==1:
            run=ids.pop()
    return parent,run,output


@lru_cache(maxsize=1)
def legacy_source():
    # Old identity includes manifests. Use their recorded hashes without opening sealed rows.
    frozen=read(OLD/"manifests/hashes.json")
    root=OLD.parents[1]
    paths=[OLD/"protocol_pro5000.md"]
    for folder in ("configs","models","losses","data","utils","training","evaluation","tests","scripts","manifests"):
        paths.extend(p for p in (OLD/folder).rglob("*") if p.is_file() and p.suffix in {".py",".sh",".yaml",".ini",".json"})
    for folder in ("src","configs","utils"):
        paths.extend((root/folder).rglob("*.py"))
    return digest({str(p.relative_to(root)):frozen[p.stem]["sha256"] if p.parent==OLD/"manifests" and p.stem in frozen
                   else sha(p) for p in sorted(paths)})


def baseline_identity(path):
    report,run,output=history_layout(path)
    hashes={}
    if Path(path).is_file():
        hashes["override"]=sha(path)
    for name in ("model_freeze.json","progress.json","calibration/texture_R1216.json","final/ablation_results.csv"):
        f=report/name
        if f.is_file():
            hashes[name]=sha(f)
    for label in ("P0","P1","P2","P3","P4"):
        root=output/label/run
        for domain in DEV:
            stage=root/"R1216"
            f=stage/"selected"/(domain+".json")
            if not f.is_file():
                f=stage/"after"/(domain+".json")
            if f.is_file():
                hashes[label+"/"+domain]=sha(f)
                info=measurement(f)
                target=stage/info["pair_records"] if "pair_records" in info else f.parent/(domain+"_pairs.jsonl")
                if target.resolve().is_relative_to(stage.resolve()) and target.is_file():
                    hashes[label+"/"+domain+"_pairs"]=sha(target)
        for name in ("efficiency/R1216/benchmark.json","efficiency/R1216/samples.json","R1216/checkpoint_best.ckpt"):
            if (root/name).is_file():
                hashes[label+"/"+name]=sha(root/name)
    return digest(hashes)


def historical_config(path):
    report,run,outputs=history_layout(path)
    freeze=measurement(report/"model_freeze.json")
    ck=outputs/"P3"/run/"R1216/checkpoint_best.ckpt"
    chosen=freeze.get("models",{}).get("P3",{})
    if ck.is_file() and sha(ck)==chosen.get("sha256") and freeze.get("identity") and freeze.get("source")==legacy_source():
        return ck,chosen["sha256"],freeze["identity"]
    return None


def aggregation_reference(report):
    path=report/"final/ablation_results.csv"
    if not path.is_file():
        return {}
    with path.open() as f:
        return {r["model"]:r for r in csv.DictReader(f)}


def auc100(value,scale=100):
    if value is None:
        return None
    if float(scale) not in (1.,100.):
        return None
    return float(value)*100/float(scale)


def scaled(x):
    return None if x is None else x*100.


def duration(stages):
    valid=[s for s in stages if s.get("started") and s.get("ended")]
    return sum((datetime.fromisoformat(s["ended"])-datetime.fromisoformat(s["started"])).total_seconds()
               for s in valid) if valid else None


def read_model(label,root,meta,wanted):
    row=dict(meta,model=label,md_pairs=0,tp_pairs=0,md_complete=False,tp_complete=False,speed_complete=False)
    why=[]; scenes={}; pairfiles={}; sources={}
    row["budget_verified"]=row.get("budget")==0 and label=="P0"
    if not row.get("checkpoint_verified"):
        why.append("selected checkpoint identity absent or unverified")
    train_logs=[]
    precisions=[]
    for side in (1024,1216):
        stage=root/f"R{side}"
        time=0.; micros=set(); mem=[]; allocated=[]; process=[]; cnt=0; last={}
        for item in jsonlines(stage/"training.jsonl",why):
            cnt+=1
            time+=item["seconds_per_step"]
            micros.add(item["micro_batch"])
            if item.get("memory",{}).get("reserved_gib") is not None:
                mem.append(item["memory"]["reserved_gib"])
            for key,observations in (("allocated_gib",allocated),("peak_process_gib",process)):
                v=item.get("memory",{}).get(key)
                if v is not None:
                    observations.append(v)
            last=item
        summary=measurement(stage/"training_summary.json",why)
        if summary:
            precisions.append(summary.get("precision"))
            coverage=summary.get("coverage",{})
            for k in ("visits","visited_rows","unique_pairs"):
                row[k]=coverage.get(k)
            cfg=summary.get("config",{})
            if all(k in cfg for k in ("seed_model","seed_sampler","seed_augmentation","seed_fine")):
                row["seeds"]="/".join(str(cfg[k]) for k in ("seed_model","seed_sampler","seed_augmentation","seed_fine"))
            if cfg.get("refine_iters"):
                row["rru"]=cfg["refine_iters"]
            row[f"train_{side}_updates"]=cnt if (stage/"training.jsonl").is_file() else None
            if side==1216 and row.get("budget"):
                row["budget_verified"]=(coverage.get("visits")==row["budget"] and
                                        summary.get("step")==row["budget"]//16 and summary.get("status")=="PASS")
        if cnt:
            row.update({f"micro_R{side}":"/".join(map(str,sorted(micros))),f"train_R{side}_s_step":time/cnt,
                        f"train_R{side}_pairs_s":16*cnt/time if time else None,f"train_R{side}_reserved_gib":max(mem) if mem else None})
            row[f"train_R{side}_allocated_gib"]=max(allocated) if allocated else None
            row[f"train_R{side}_process_gib"]=max(process) if process else None
            train_logs.append(time)
            row["committed_exposures"]=last.get("coverage",{}).get("visits")
    if precisions and all(precisions):
        row["train_precision"]="/".join(precisions)
    row["training_compute_s"]=sum(train_logs) if train_logs else None
    peaks=[row[f"train_R{s}_reserved_gib"] for s in (1024,1216) if row.get(f"train_R{s}_reserved_gib") is not None]
    row["training_peak_reserved_gib"]=max(peaks) if peaks else None
    for kind in ("allocated","process"):
        values=[row.get(f"train_R{s}_{kind}_gib") for s in (1024,1216)]
        row[f"training_peak_{kind}_gib"]=max((v for v in values if v is not None),default=None)
    stage=root/"R1216"
    for dom,domain in zip(("md","tp"),DEV):
        preferred=stage/"selected"/(domain+".json")
        path=preferred if preferred.exists() else stage/"after"/(domain+".json")
        v=measurement(path,why)
        if not(v.get("status")=="PASS" and v.get("domain")==domain and v.get("split") in ("dev","quick")
               and v.get("side")==1216 and v.get("run_id")==row.get("run_id")):
            why.append(f"{domain}: {v.get('reason','missing matching development JSON')}")
            continue
        row["resolution"]=v["side"]
        row[dom+"_split"]=v["split"]
        sources[dom]=str(path)
        records=stage/v["pair_records"] if "pair_records" in v else path.parent/(domain+"_pairs.jsonl")
        if not records.resolve().is_relative_to(stage.resolve()):
            raise ValueError("development pair records outside selected stage")
        pair_issues=[]
        ids=[(str(r["scene"]),str(r["pair_id"])) for r in jsonlines(records,pair_issues) if "scene" in r and "pair_id" in r]
        why.extend(pair_issues)
        pairfiles[dom]=str(records) if records.is_file() else None
        if records.is_file():
            sources[dom+"_pairs_sha"]=sha(records)
        row[dom+"_cohort"]=digest(sorted(ids)) if ids else None
        row[dom+"_pairs"]=len(ids)
        row[dom+"_complete"]=(not pair_issues and v["split"]=="dev" and len(ids)==len(wanted[dom]) and set(ids)==wanted[dom]
                              and v.get("global_metrics",{}).get("pairs")==len(ids) and
                              (dom!="md" or v.get("mechanism_status")=="PASS"))
        if not row[dom+"_complete"]:
            why.append(f"{domain} coverage {len(ids)}/{len(wanted[dom])}")
        if v.get("eval_precision"):
            row["eval_precision"]=v["eval_precision"]
        ag=row.get(dom+"_aggregation","scene_equal")
        row[dom+"_aggregation"]=ag
        for t in (5,10,20):
            name=f"auc@{t}"
            row[f"{dom}_auc{t}"]=auc100(v.get(ag,{}).get(name),v.get("auc_scale",100))
            for scope in ("global_metrics","scene_equal"):
                row[f"{dom}_{scope}_auc{t}"]=auc100(v.get(scope,{}).get(name),v.get("auc_scale",100))
        scenes[dom]=v.get("per_scene",{})
        if dom=="md":
            macro=v.get("scene_equal",{})
            for key,out in (("lt_recall","lt_pct"),("other_recall","other_pct"),("lt_pool_rate","pool_pct"),
                            ("lt_halo_recall","halo_pct"),("lt_precision","lt_precision_pct")):
                row[out]=scaled(macro.get(key))
            for key,out in (("lt_rank","gt_rank"),("lt_margin","margin"),("lt_epe","lt_epe_px")):
                row[out]=macro.get(key)
            pooled=v.get("global_metrics",{})
            row["lt_pooled_pct"]=scaled(pooled.get("lt_recall"))
            row["other_pooled_pct"]=scaled(pooled.get("other_recall"))
            counts=pooled.get("lt_counts",{})
            for key,out in (("den","lt_fixed_den"),("in_pool","gt_rank_den"),("margin_count","margin_den"),
                            ("valid_children","lt_child_den")):
                row[out]=counts.get(key)
            row.update(v.get("delta",{}))
            row["delta_sat_pct"]=scaled(row.get("delta_saturation_ratio"))
    path=root/"efficiency/R1216/benchmark.json"
    bench=measurement(path,why)
    if bench.get("status")=="PASS" and bench.get("side")==1216 and bench.get("run_id")==row.get("run_id"):
        samples=list(measurement(path.parent/"samples.json",why))
        # Timing repeats, dimensions and actual sequence identify the cohort.
        sequence=[(s["pair_id"],s["repeat"]) for s in samples]
        protocol=(bench.get("precision"),bench.get("batch"),bench.get("warmup"),bench.get("repeats"))
        timing=bench.get("timing_ms",{}).get("Total",{})
        row.update(params=bench.get("params"),median_ms=timing.get("median"),p95_ms=timing.get("p95"),
                   infer_allocated_gib=bench.get("peak_allocated_gib"),infer_reserved_gib=bench.get("peak_reserved_gib"),
                   gpu_uuid=bench.get("driver",{}).get("uuid"),cohort_sha=digest(sequence) if sequence else None,
                   speed_protocol=str(protocol),speed_resolution=bench["side"],speed_rru=bench.get("refine_iters",row.get("rru")),
                   speed_complete=(protocol==("float16",1,30,3) and len(sequence)==300 and len(set(sequence))==300
                                   and len(set(p for p,_ in sequence))==100))
        sources["benchmark"]=str(path)
    else:
        why.append("missing R1216 efficiency measurement")
    row["missing_reason"]=" | ".join(why)
    return row,scenes,pairfiles,sources


def historical(path, wanted, solver_hash):
    report,run,output=history_layout(path)
    freeze=measurement(report/"model_freeze.json")
    state=measurement(report/"progress.json")
    result={}
    for name in ("P0","P1","P2","P3","P4"):
        label=name+"_v1" if name in ("P3","P4") else name
        root=output/name/run
        m=freeze.get("models",{}).get(name,{})
        ck=root/"R1216/checkpoint_best.ckpt" if name!="P0" else (OLD.parents[1]/"ckpt/megadepth_19epochs.ckpt")
        calibration=report/"calibration/texture_R1216.json"
        recorded=bool(m.get("sha256") and freeze.get("identity") and freeze.get("identity")==state.get("identity"))
        ck_status=("verified_file" if sha(ck)==m.get("sha256") else "mismatch") if ck.is_file() else (
                   "historical_freeze_only" if recorded else "missing")
        stages=[v for v in state.get("stages",{}).values() if v.get("job",{}).get("model")==name]
        meta=dict(origin="imported",run_id=run,rru=4,baseline_report=str(path),
                  wall_scope="v1 recorded job intervals incl. engineering smoke and multi-resolution benchmarks",
                  budget=(16*sum(state["budgets"]) if name!="P0" and state.get("budgets") else 0 if name=="P0" else None),
                  eval_precision=m.get("precision"),checkpoint_sha=m.get("sha256"),
                  initial_sha=freeze.get("models",{}).get("P0",{}).get("sha256"),
                  checkpoint_verified=ck_status in ("verified_file","historical_freeze_only"),checkpoint_identity_source=ck_status,
                  manifest_sha=freeze.get("manifests"),texture_sha=sha(calibration) if calibration.is_file() else None,
                  solver_sha=solver_hash if freeze.get("source")==legacy_source() and freeze.get("identity")==state.get("identity") else None,
                  train_plus_eval_wall_s=duration(stages),training_stage_wall_s=duration([s for s in stages if s.get("job",{}).get("action")=="train"]))
        result[label]=read_model(label,root,meta,wanted)
        row=result[label][0]
        if ck_status=="historical_freeze_only":
            row["missing_reason"]+=" | checkpoint absent locally; identity recorded in historical freeze"
    ref=aggregation_reference(report)
    if Path(path).is_file() and Path(path).suffix==".csv" and Path(path).name!="final_comparison.csv":
        with Path(path).open() as fp:
            candidates=list(csv.DictReader(fp))
        ref.update({r["model"]:r for r in candidates if r.get("model") and
                   any(k in r for k in ("md_dev_auc10","tp_dev_auc10"))})
    for label,(row,_,_,sources) in result.items():
        name=label.removesuffix("_v1")
        evidence=ref.get(name,{})
        if evidence.get("run_id",run)==run:
            for d in ("md","tp"):
                value=evidence.get(d+"_dev_auc10")
                if value in (None,""):
                    continue
                reference=auc100(value,evidence.get("auc_scale",100))
                scopes=[scope for scope in ("scene_equal","global_metrics") if row.get(f"{d}_{scope}_auc10") is not None]
                if not scopes:
                    row[d+"_auc10"]=reference
                    row["missing_reason"]+=f" | {d} AUC@10 from labeled development summary only"
                    continue
                matches=[scope for scope in scopes if reference is not None and abs(row[f"{d}_{scope}_auc10"]-reference)<1e-5]
                scope=matches[0] if matches else "unknown"
                row[d+"_aggregation"]=scope
                for t in (5,10,20):
                    row[f"{d}_auc{t}"]=row.get(f"{d}_{scope}_auc{t}")
                if not matches:
                    row["missing_reason"]+=f" | {d} summary aggregation cannot be reconciled"
                sources[d+"_aggregation_evidence"]=str(path if Path(path).is_file() else report/"final/ablation_results.csv")
            if not row.get("md_pairs"):
                for k,target in (("lt_recall","lt_pct"),("other_recall","other_pct"),("lt_pool_rate","pool_pct")):
                    if evidence.get(k) not in ("",None):
                        row[target]=scaled(float(evidence[k]))
    return result
