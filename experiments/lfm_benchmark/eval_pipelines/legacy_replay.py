"""Exact historical branch. All GT and all source/solver reads are limited to the registered smoke cohort."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from access_policy import HISTORY, PLAN, registered
from adapters.import_legacy_cache import MODELS, PROTOCOL, convert, legacy
from common import BASE, ROOT, config, digest, dump, inside, read_json, sha, table
from eval_pipelines.geometry import category, diagnostics, order_for
from eval_pipelines.metrics import aggregate, migration, paired_bootstrap
from eval_pipelines.eval_tp300 import solver,summarize

def exact_source():
    record=read_json(registered(ROOT,HISTORY+"/identity.json"))
    if (record["mode"],record["count"],record["opencv"],record["numpy"],record["protocol_sha256"])!=("smoke",9,cv2.__version__,np.__version__,PROTOCOL):
        raise ValueError("historical OpenCV/NumPy/cohort mismatch")
    sources=record["source_sha256"]
    for p in ("utils/metrics.py","experiments/ccs_slim_tp300_probe/tpcompute.py","experiments/ccs_slim_tp300_probe/tpbase.py",
              "experiments/ccs_slim_v3_prosac_probe/science.py","experiments/ccs_slim_v3_prosac_probe/archive.py"):
        if sha(registered(ROOT,p))!=sources[p]: raise ValueError("historical source changed "+p)
    sys.path.insert(0,str(registered(ROOT,"experiments/ccs_slim_tp300_probe")))
    import tpcompute
    return tpcompute,record

def delta(x,y):
    if x is None or y is None: return None
    return float(x-y)

def replay(out,access):
    from eval_pipelines.evaluate import cpu_only
    import h5py
    with cpu_only() as sentinel:
        origin,prior=exact_source()
        rows=access.select(access.manifest["rows"])
        conversions=convert(out,access)
        converted={(v["model"],v["id"]):v for v in conversions}
        allresults=[]; differences=[]; aggregated={}; manifests=[]; expected_sources={}
        pair_data=[]
        for model in MODELS:
            model_rows=[]
            for r in rows:
                item=converted[model,r["id"]]
                if item["status"]!="REFERENCE_ONLY": raise ValueError("missing historical input "+str(item))
                a,meta,path=legacy(access,r,model)
                converted_path=inside(out/item["converted"])
                expected_sources[str(converted_path)]=sha(converted_path)
                with h5py.File(converted_path,"r") as cache:
                    for key in ("p","q","score","native_index"): a[key]=cache[key][()]
                if origin.sc.ordered_sha(a["p"],a["q"],a["score"])!=meta["native_sha"]: raise ValueError("native point array hash differs")
                original_records={(rec["method"].lower(),rec["perm"]):rec for rec in meta["records"]}
                cam={k:a[k] for k in ("wh","K0","K1","T_0to1")}
                geometric=diagnostics(a["p"],a["q"],cam)
                protocols=("r0","r5","u0","u5","u_score","m10k_space") if model=="S832" else ("r0","u5")
                manifests.append(dict(id=r["id"],model=model,source=str(path.relative_to(ROOT)),source_sha256=meta["artifact_sha"],
                                      original_array_h5=item["converted"],h5_sha256=expected_sources[str(converted_path)],keys=["p","q","score","native_index"]))
                for protocol in protocols:
                    backend,cap=solver(protocol)
                    for trial in range(5 if protocol in ("r5","u5") else 1):
                        order,order_seed=order_for(protocol,trial,r,a["p"],a["score"],a["native_index"])
                        p,q=a["p"][order],a["q"][order]
                        order_sha=origin.fingerprint(order)
                        ordered_sha=origin.sc.ordered_sha(p,q,a["score"][order],order)
                        call=origin.highsolve if cap==10000 else origin.sc.solve_ordered
                        started=time.perf_counter()
                        value,_=call(origin.sc.Method(protocol,backend,"registered",trial),cam,p,q)
                        elapsed=1000*(time.perf_counter()-started)
                        if value["reason"] and "OpenCV(" in value["reason"]: raise RuntimeError(value["reason"])
                        outcome=dict(id=r["id"],legacy_id=r["legacy_id"],scene=r["scene"],model=model,trial=trial,protocol=protocol,
                                     order_sha=order_sha,ordered_sha=ordered_sha,order_seed=order_seed,backend=backend,seed=66,cap=cap,
                                     solve_ms=elapsed,category=category(len(p),value["rotation_deg"],value["translation_deg"]),**geometric,**value)
                        model_rows.append(outcome)
                        old=original_records.get((protocol,trial))
                        if old:
                            if (old["permutation_sha"],old["ordered_sha"],old["solver"],old["maxIters"],old["seed"])!=(order_sha,ordered_sha,backend,cap,66):
                                raise ValueError("historical point order or solver identity mismatch")
                            dr=delta(value["rotation_deg"],old["rotation_deg"]); dt=delta(value["translation_deg"],old["translation_deg"])
                            ok=(value["status"]==old["status"] and (value["rotation_deg"] is None)==(old["rotation_deg"] is None)
                                and (value["translation_deg"] is None)==(old["translation_deg"] is None)
                                and all(abs(v)<=1e-7 for v in (dr,dt) if v is not None))
                            differences.append(dict(model=model,id=r["id"],protocol=protocol,trial=trial,verified=ok,rotation_delta=dr,
                                                    translation_delta=dt,archived_status=old["status"],actual_status=value["status"],order_sha=order_sha))
                        if model=="S832" and protocol=="r0":
                            pair_data.append(dict(outcome,wh0=r["wh"][0],wh1=r["wh"][1],raw_count=None,valid_count=len(a["p"]),
                                  archive_forward_and_remap_ms=meta["audit"]["ms"],archive_peak_reserved_gib=meta["audit"]["peak_reserved_gib"],
                                  current_forward_ms=None,hdf5=item["converted"],h5_sha256=expected_sources[str(converted_path)]))
            allresults.extend(model_rows)
            aggregated[model]={p:summarize([x for x in model_rows if x["protocol"]==p],rows) for p in sorted({x["protocol"] for x in model_rows})}
        changed=[p for p,v in expected_sources.items() if sha(inside(p))!=v]
        if changed: raise ValueError("historical conversion changed during evaluation")
        spec=dict(source="archived original-precision forward arrays",protocol=PROTOCOL,models=MODELS,manifest=access.manifest["sha256"],
                  content=manifests,solver_source=prior["source_sha256"],opencv=cv2.__version__,opencv_build=digest(cv2.getBuildInformation()),
                  numpy=np.__version__,config=config("protocols"),implementation={name:sha(inside(BASE/"eval_pipelines"/name)) for name in ("legacy_replay.py","geometry.py","metrics.py","eval_tp300.py")},
                  cameras="K0/K1/T_0to1 inside the digest-checked per-pair source NPZ",candidate_rule="historical shared mask and duplicated fx0,fy1",failure="fixed denominator")
        eh=digest(spec); dest=inside(out/"legacy_evaluations"/eh)
        dump(dest/"identity.json",spec); dump(dest/"metrics.json",aggregated)
        table(dest/"solver_trials.csv",allresults,list(allresults[0]))
        table(dest/"pairs.csv",pair_data,list(pair_data[0]))
        table(out/"replay_diff.csv",differences,["model","id","protocol","trial","verified","rotation_delta","translation_delta"])
        def arm(model,protocol):
            return {r["id"]:[x["pose_deg"] for x in allresults if (x["model"],x["id"],x["protocol"])==(model,r["id"],protocol)] for r in rows}
        def categories(model):
            return {x["id"]:x["category"] for x in allresults if x["model"]==model and x["protocol"]=="r0"}
        comparisons=[]
        for variant in ("P16","P8","F8"):
            interval=paired_bootstrap(arm("S832","u5"),arm(variant,"u5"),rows)
            shifts=migration(categories(variant),categories("S832"))
            comparisons.append(dict(left="S832",right=variant,protocol="u5",interval=interval,descriptive_only=True,
                                    R0_rescued=sum(i["rescued"] for i in shifts.values()),R0_lost=sum(i["lost"] for i in shifts.values()),R0_categories=shifts))
        dump(dest/"paired_development.json",comparisons)
        result=dict(status="VERIFIED" if all(x["verified"] for x in differences) else "DRIFT",eval_hash=eh,directory=str(dest.relative_to(out)),
                    source="HISTORICAL_REFERENCE",comparisons=len(differences),discrepancies=sum(not x["verified"] for x in differences),
                    max_rotation_delta=max(abs(x["rotation_delta"]) for x in differences if x["rotation_delta"] is not None),
                    max_translation_delta=max(abs(x["translation_delta"]) for x in differences if x["translation_delta"] is not None),
                    models=list(MODELS),pairs_per_model=len(rows),model_loads=0,forward_calls=0,model_import_attempts=sentinel.attempts,
                    unchanged_hdf5=len(expected_sources),gpu_visible="",original_bytes_unchanged=True)
        dump(out/"legacy_replay.json",result)
        return result
