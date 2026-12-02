import json
import torch
from tqdm import tqdm
from experiments.lowtex_pro5000_hr_aug.evaluation.datasets import records, load_record
from experiments.lowtex_pro5000_hr_aug.evaluation.pose import aggregate, pair_metrics
from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload, matched_original, capped_indices
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import threshold
from ..common import DEV, atomic_path, digest, write
from .grid import metrics


@torch.no_grad()
def evaluate(model,args,side,domain,split,directory,calibration,precision,guard,limit=None,keep_grids=False):
    old = model.training
    model.eval()
    result = directory/f"{domain}.json"
    try:
        if split == "test":
            from ..training.sealed import require_sealed
            require_sealed(args)
        rows = records(args,domain,split)
        if limit:
            rows = rows[:limit]
        if not rows:
            raise ValueError(f"empty {domain} split")
        point_gt = domain=="megadepth" and split!="test"
        mechanism = "PASS" if point_gt else "NOT_APPLICABLE"
        try:
            thr = threshold(calibration,side) if point_gt else None
        except FileNotFoundError:
            point_gt,thr,mechanism = False,None,"BLOCKED_MISSING_TRAIN_CALIBRATION"
        output,capped = [],[]
        with atomic_path(directory/f"{domain}_pairs.jsonl") as tmp, tmp.open("w") as fp:
            for r in tqdm(rows,desc=f"{model.cfg['model']} R{side} {domain} {split}",mininterval=2):
                guard.check()
                d,meta = load_record(args,domain,split,r,side,point_gt=point_gt)
                d = upload(d)
                d["audit_pair_id"] = r["pair_id"]
                with torch.autocast("cuda",dtype=getattr(torch,precision)):
                    model(d,diagnostics=point_gt)
                p,q,live_ids = matched_original(d,meta["plans"],return_ids=True)
                row = pair_metrics(meta,p,q)
                if len(p)>1000:
                    selected=capped_indices(d,live_ids)
                    subset=pair_metrics(meta,p[selected],q[selected])
                else:
                    subset=dict(row)
                capped.append(subset)
                row["capped_1000"]=subset
                row["physical_pair"] = json.dumps([r["scene"],meta["physical_pair"]])
                row["raw_matches"] = len(d["fine_coord_0"])
                if point_gt:
                    grid = None
                    if keep_grids and side == 1216 and "keys" in d:
                        name = "grids/"+digest([r["scene"], r["pair_id"]])+".npz"
                        grid = directory/name
                        row["grid_file"] = name
                    row.update(metrics(d,model,thr,meta["plans"][1],grid))
                if "keys" in d:
                    row["edges"] = d["keys"].numel()
                    row["routing"] = d["route_stats"]
                fp.write(json.dumps(row,allow_nan=False)+"\n")
                output.append(row)
                del d
        res = dict(status="PASS",domain=domain,split=split,side=side,model=model.cfg["model"],mechanism_status=mechanism,
                   run_id=args.run_id,unique_physical_pairs=len({r["physical_pair"] for r in output}),
                   repeated_rows=len(output)-len({r["physical_pair"] for r in output}),
                   capped_1000=aggregate(capped,domain=="hpatches"),**aggregate(output,domain=="hpatches"))
        delta_rows = [r["routing"] for r in output if "delta_count" in r.get("routing", {})]
        if delta_rows:
            den = sum(r["delta_count"] for r in delta_rows)
            mag = sum(r["delta_abs_sum"] for r in delta_rows)
            sat = sum(r["delta_saturated"] for r in delta_rows)
            res["delta"] = dict(delta_count=den, delta_abs_sum=mag, delta_saturated=sat,
                                delta_abs_mean=mag/den if den else None,
                                delta_saturation_ratio=sat/den if den else None)
        res["eval_precision"] = precision
        res["auc_scale"] = 100
        res["coverage"] = "full_dev" if split=="dev" and limit is None else "sealed" if split=="test" else "subset"
        res["aggregation"] = {"pose":"scene_equal", "recall":"pair_mean_then_scene_mean"}
    except FileNotFoundError as exc:
        res = dict(status="BLOCKED",domain=domain,split=split,side=side,reason=str(exc),run_id=args.run_id)
    finally:
        model.train(old)
    write(result,res)
    macro = res.get("scene_equal", {})
    def fmt(value, scale=1):
        return "N/A" if value is None else f"{value*scale:.3f}"
    stat = res.get("delta", {})
    print(f"{model.cfg['model']} R{side} {domain}/{split} n={res.get('global_metrics',{}).get('pairs',0)} "
          f"MD@10={fmt(macro.get('auc@10') if domain=='megadepth' else None)} "
          f"TP@10={fmt(macro.get('auc@10') if domain=='texturepoor' else None)} "
          f"LT Recall%={fmt(macro.get('lt_recall'),100)} Halo Recall%={fmt(macro.get('lt_halo_recall'),100)} "
          f"Delta Sat%={fmt(stat.get('delta_saturation_ratio'),100)} latency=N/A (separate FP16 benchmark)", flush=True)
    return res



def double_dev(model, args, side, directory, calibration, precision, guard, quick=False, probe=False):
    split = "quick" if quick or args.mode == "smoke" else "dev"
    keep = directory.name in ("after", "nominated_full_dev") and model.cfg["model"] == "p3_v2"
    return {dom:evaluate(model,args,side,dom,split,directory,calibration,precision,guard,
                         limit=1 if probe else None,keep_grids=keep) for dom in DEV}
