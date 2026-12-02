from collections import defaultdict
from time import perf_counter
import numpy as np
import torch
from tqdm import tqdm
from experiments.lowtex_pro5000_hr_aug.evaluation.efficiency_benchmark import distribution
from experiments.lowtex_pro5000_hr_aug.evaluation.datasets import records, load_record
from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload, matched_original
from experiments.lowtex_pro5000_hr_aug.evaluation.pose import pair_metrics
from ..common import write


@torch.no_grad()
def benchmark(model,args,side,directory,calibration,precision,guard,smoke):
    cfg = model.cfg
    model.eval()
    selected = records(args,"megadepth","dev")
    take = min(len(selected), 2 if smoke else cfg["benchmark_pairs"])
    selected = [selected[i] for i in np.linspace(0,len(selected)-1,take,dtype=int)]
    warm,repeats = (1,1) if smoke else (cfg["benchmark_warmup"],cfg["benchmark_repeats"])
    timing = defaultdict(list)
    peak_a=peak_r=0.
    units = []
    for ix in range(warm):
        d,_ = load_record(args,"megadepth","dev",selected[ix%take],side,point_gt=False)
        with torch.autocast("cuda",dtype=getattr(torch,precision)):
            model(dict(upload(d), audit_pair_id=selected[ix%take]["pair_id"]))
        guard.check()
    torch.cuda.synchronize()
    guard.reset_observations()
    for r in tqdm(selected,desc=f"benchmark {cfg['model']} R{side}"):
        for repeat in range(repeats):
            guard.check()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            d,meta = load_record(args,"megadepth","dev",r,side,point_gt=False)
            pre = (perf_counter()-start)*1000
            gpu = upload({k:v for k,v in d.items() if k.startswith(("image","mask","scale","valid_mask"))},True)
            gpu["audit_pair_id"] = r["pair_id"]
            torch.cuda.synchronize()
            transfer = perf_counter()
            stages = {}
            with torch.autocast("cuda",dtype=getattr(torch,precision)):
                model(gpu,diagnostics=False,times=stages)
            torch.cuda.synchronize()
            stop = perf_counter()
            p,q = matched_original(gpu,meta["plans"])
            result = pair_metrics(meta,p,q)
            wall = (perf_counter()-start)*1000
            stages.update(Total=(stop-transfer)*1000,read=meta["io_ms"],preprocess=max(0.,pre-meta["io_ms"]),
                          h2d=(transfer-start)*1000-pre,ransac=result["ransac_ms"],pipeline=wall)
            peak_a=max(peak_a,torch.cuda.max_memory_allocated()/1024**3)
            peak_r=max(peak_r,torch.cuda.max_memory_reserved()/1024**3)
            for k,v in stages.items():
                timing[k].append(v)
            units.append(dict(pair_id=r["pair_id"],repeat=repeat,timing_ms=stages))
            del gpu
    guard.poll()
    measured_driver=guard.snapshot()
    out = dict(status="PASS",model=cfg["model"],side=side,run_id=args.run_id,precision=precision,batch=1,
               warmup=warm,repeats=repeats,params=sum(p.numel() for p in model.parameters()),
               new_params=sum(p.numel() for n,p in model.named_parameters() if not n.startswith("core.")),
               pairs=take,refine_iters=cfg["refine_iters"],diagnostics=False,timing_ms={k:distribution(x) for k,x in timing.items()},peak_allocated_gib=peak_a,
               peak_reserved_gib=peak_r,driver=measured_driver,cohort="fixed equally spaced MegaDepth development rows",
               environment="shared GPU, synchronized stage boundaries",gpu_name=guard.name,gpu_uuid=guard.uuid,smoke_subset=smoke)
    write(directory/"benchmark.json",out)
    write(directory/"samples.json",units)
    print(f"{cfg['model']} R{side} median={out['timing_ms']['Total']['median']:.3f} ms FP16 batch=1 n={take} warmup={warm} repeats={repeats} synchronized",flush=True)
    return out
