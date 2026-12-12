"""Wait for each coarse model, refine on the registered GPU, then score both iterations on CPU."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import time
from server_guard import require_server
require_server()
from common import BASE,dump,inside,locked,read_json,rundir,safe_name
from eval_pipelines.fixed8_gpu_turn import gpu_turn
from fixed8_sfm_eval import summarize

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-id",type=safe_name,required=True)
    parser.add_argument("--domain",choices=["tp","eth"],required=True)
    parser.add_argument("--import-batch",type=int,choices=range(1,9),default=1)
    a=parser.parse_args()
    if a.import_batch>1 and a.domain!="tp":parser.error("CPU import reuse is registered for TP")
    out=rundir(a.run_id);work=inside(BASE/"work"/a.run_id);domain=a.domain
    req=read_json(out/"request.json");units=read_json(out/(domain+"_inputs.json"))["units"]
    sw=BASE/"work/benchmark_assets/software";collected=[[],[]]
    previous=out/(domain+"_refined_metrics.json")
    prior_count=read_json(previous)["scored_units"] if previous.is_file() else 0
    with locked(out/(domain+"_refinement_controller.lock")):
        for n,unit in enumerate(units):
            folder=inside(work/"df_geometry"/domain/unit["scene"]/unit.get("bag","scene"))
            while not (folder/"coarse_result.json").is_file():time.sleep(25)
            done=folder/"refined_result.json";models=folder/"refined_models.json"
            if not done.exists():
                if not models.exists():
                    targets = [folder]
                    if a.import_batch > 1:
                        for other in units[n+1:n+a.import_batch]:
                            candidate = inside(work/"df_geometry"/domain/other["scene"]/other.get("bag","scene"))
                            if not (candidate/"coarse_result.json").is_file():
                                break
                            if not (candidate/"refined_models.json").is_file():
                                targets.append(candidate)
                    if len(targets) > 1:
                        command = [str(sw/"refine-env/bin/python"),"-u",str(BASE/"fixed8_df_refine_batch.py"),"--run-id",a.run_id,"--units",*map(str,targets)]
                        log = out/"tp_refinement_batch.log"
                    else:
                        command = [str(sw/"refine-env/bin/python"),"-u",str(BASE/"fixed8_df_refine.py"),"--run-id",a.run_id,"--unit",str(folder)]
                        log = folder/"refinement_execution.log"
                    coarse_models=[read_json(target/"coarse_result.json") for target in targets]
                    needs_gpu=any(m.get("model") and m["points3D"] for m in coarse_models)
                    with (gpu_turn(out,req) if needs_gpu else nullcontext()), log.open("a") as fp:
                        call=subprocess.run(command,cwd=folder,stdout=fp,stderr=subprocess.STDOUT)
                    if call.returncode:raise RuntimeError(f"refinement failed for {folder}; see {log}")
                with (folder/"refinement_scoring.log").open("a") as fp:
                    call=subprocess.run([str(sw/"df-py39/bin/python"),"-u",str(BASE/"fixed8_df_refined_score.py"),str(work),str(folder)],
                        env={**os.environ,"CUDA_VISIBLE_DEVICES":""},cwd=folder,stdout=fp,stderr=subprocess.STDOUT)
                if call.returncode:raise RuntimeError(f"refined scoring failed for {folder}; see refinement_scoring.log")
            values=read_json(done)
            if len(values)!=2 or any(v["unit_digest"]!=read_json(folder/"df_input.json")["unit_digest"] for v in values):
                raise ValueError("refinement input mismatch")
            for i,s in enumerate(("refined_1","refined")):
                collected[i].append(values[i])
                if len(collected[i])>=prior_count:
                    summarize(out,domain,units,collected[i],stage=s)
            print(domain,n+1,len(units),unit["scene"],unit.get("bag",""),values[-1]["pipeline_outcome"],values[-1]["metrics"],flush=True)
if __name__=="__main__":main()
