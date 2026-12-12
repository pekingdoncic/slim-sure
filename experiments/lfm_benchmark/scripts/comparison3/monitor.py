"""Run the registered three-dataset comparison and publish a snapshot of actual receipts."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta

BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE))
from common import atomic, dump, locked, read_json, sandbox_env
from server_guard import require_server

PARENT=BASE/"results/comparison3_20261211_v1"
RUNS={"fixed8":"latest7_20261210T072524Z_311135","SLiM":"slim3_amp_20261211_v1","SURE":"sure3_20261211_v1"}
SOFT=BASE/"work/benchmark_assets/software"
SLIM_PY=Path.home()/"miniconda3/envs/slim-bw/bin/python"
SURE_PY=SOFT/"sure-env/bin/python"
TARGET={"tp":12907,"eth":9222,"inloc":14240}
LIMIT={"tp":840,"eth":13,"inloc":356}

def read(path):
    return read_json(path) if path.is_file() else {}

def state(out,domain):
    prog=read(out/(domain+"_progress.json"))
    geo=read(out/(domain+"_coarse_metrics.json"))
    last=read(out/(domain+"_refined_metrics.json"))
    loc=read(out/"inloc_localization_metrics.json") if domain=="inloc" else {}
    return dict(done=prog.get("done",0),cache=prog.get("state")=="cache_complete",
        coarse=geo.get("scored_units",0),refined=last.get("scored_units",0),queries=loc.get("queries",0),
        pnp=loc.get("pnp",0),metrics=last.get("macro_mean_pct",{}),coarse_metrics=geo.get("macro_mean_pct",{}))

def busy(path):
    if not path.exists():return False
    with path.open("r") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        return False

def stages_for(ds):
    if ds == "inloc":
        return ("matching", "loc")
    return ("matching", "coarse", "refine")

def finished(s,ds,stage):
    if stage=="matching":return s["cache"] and s["done"]==TARGET[ds]
    if stage=="coarse":return s["coarse"]==LIMIT[ds]
    if stage=="refine":return s["refined"]==LIMIT[ds]
    return s["queries"]==LIMIT[ds]

def progress_line(model, ds, record):
    ready = all(finished(record, ds, stage) for stage in stages_for(ds))
    if ds == "inloc":
        result = f"查询 {record['queries']:3}/{LIMIT[ds]}"
    else:
        result = f"粗重建 {record['coarse']:3}/{LIMIT[ds]}  计分 {record['refined']:3}/{LIMIT[ds]}"
    return (f"{model:6} {ds:5}  匹配 {record['done']:5}/{TARGET[ds]:5}  "
            f"{result}  {'完成' if ready else '待完成'}")

def schedule(model,ds,stage,s):
    rid=RUNS[model];out=BASE/"results"/rid
    args=["--run-id",rid,"--domain",ds]
    if stage=="matching":
        if model == "fixed8":
            return [str(SLIM_PY), "-u", str(BASE / "fixed8_multiview_benchmark.py"),
                    *args, "--phase", "run", "--checkpoint-after-pairs", "1400"]
        if model=="SURE" and not (BASE/"work/benchmark_assets/weights/sure/source.json").is_file():return None
        size=20 if not s["done"] else 1400
        return [str(SURE_PY if model=="SURE" else SLIM_PY),"-u",str(BASE/"published_benchmark.py"),*args,"--checkpoint-after-pairs",str(size)]
    if stage=="coarse":
        if not (out/(ds+"_binding.json")).exists():return None
        return [str(SLIM_PY),"-u",str(BASE/"fixed8_sfm_eval.py"),*args,"--workers","2" if ds=="tp" else "1"]
    if stage=="refine":
        if not s["coarse"]:return None
        return [str(SLIM_PY),"-u",str(BASE/"fixed8_refine_eval.py"),*args,"--import-batch","8" if ds=="tp" else "1"]
    if not (out/(ds+"_binding.json")).exists():return None
    return [str(SOFT/"loc-env/bin/python"),"-u",str(BASE/"fixed8_localization_eval.py"),*args]

def summary(records):
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
    lines=['# SURE、SLiM 和 fixed8 三数据集评测','',f'北京时间 {now}。匹配图对、几何结果和定位结果分别按落盘回执计数。','',
        '| 模型 | 数据集 | 图对匹配 | 粗重建 | 两轮精修或本地定位 | 实测指标 |','|---|---|---:|---:|---:|---|']
    for model,ds,s in records:
        m=s['metrics']
        if ds=='inloc':
            score=f"PnP {s['pnp']}/{s['queries']}" if s['queries'] else '待计分'
            n=str(s['queries'])+'/356';c='—'
        else:
            n=f"{s['refined']}/{LIMIT[ds]}";c=f"{s['coarse']}/{LIMIT[ds]}"
            if not m:score='待精修计分'
            elif ds == "tp":
                values = (m[f"auc@{t}"] for t in (3, 5, 10))
                score = "AUC@3°/5°/10° " + " / ".join(
                    f"{v:.6f}" if 0 < v < 0.01 else f"{v:.2f}" for v in values
                )
            else:
                score='，'.join(k+' '+' / '.join(f"{m[k+'@'+str(t)]:.2f}" for t in (.01,.02,.05)) for k in ('accuracy','completeness'))
            if m and s['refined']<LIMIT[ds]:score+='（已完成单元）'
        lines.append(f"| {model} | {dict(tp='Texture-Poor SfM',eth='ETH3D',inloc='InLoc')[ds]} | {s['done']}/{TARGET[ds]} | {c} | {n} | {score} |")
    lines+=['','Texture-Poor 按全部 840 个图包等权平均位姿 AUC，未建模的图包计零。ETH3D 按 13 个场景等权计算 1、2、5 cm 稀疏三角化准确率与完整率。InLoc 使用固定 NetVLAD top-40 的 356 张查询。PnP 计数衡量本地求解覆盖，阈值定位准确率需要隐藏真值。','',
        '各方法的原生前端使用不同输入配置。SLiM 使用发布的 1184 灰度 outdoor_test 与作者的 FP16 自动混合精度，SURE 使用发布的 1152 RGB outdoor 测试配置，fixed8 使用 1216 画布、1200 有效长边。DF-SfM 和 hloc 使用同一套冻结后端与数据。','']
    for name,rid in RUNS.items():lines.append(f'- {name} 的权重与逐项回执在 `../{rid}/`。')
    atomic(PARENT/'COMPARISON.md','\n'.join(lines)+'\n')

def main():
    require_server()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *RUNS], default="all")
    parser.add_argument("--domain", choices=["all", *TARGET], default="all")
    selection = parser.parse_args()
    last_printed = {}
    active={};errors={};failed={};last_launch={}
    with locked(PARENT/'controller.lock'):
        while True:
            current=time.monotonic(); records=[];statuses={}; complete=True
            selected_pending = False
            for model,rid in RUNS.items():
                out=BASE/'results'/rid
                for ds in TARGET:
                    s=state(out,ds);records.append((model,ds,s))
                    selected = selection.model in ("all", model) and selection.domain in ("all", ds)
                    if selected:
                        line = progress_line(model, ds, s)
                        if last_printed.get((model, ds)) != line:
                            print(line, flush=True)
                            last_printed[model, ds] = line
                    for stage in stages_for(ds):
                        key=f"{model}_{ds}_{stage}"
                        proc=active.get(key)
                        if proc is not None and proc.poll() is not None:
                            if proc.returncode:
                                errors[key]=errors.get(key,0)+1
                                failed[key]=dict(exit=proc.returncode,count=errors[key])
                            else:errors[key]=0;failed.pop(key,None)
                            active.pop(key);proc=None
                        if finished(s,ds,stage):statuses[key]='complete';continue
                        complete=False
                        if not selected:
                            statuses[key] = "not_selected"
                            continue
                        selected_pending = True
                        if proc is not None:statuses[key]='worker_started';continue
                        lockname={'matching':ds+'_run.lock','coarse':ds+'_coarse_consume.lock','refine':ds+'_refinement_controller.lock','loc':ds+'_localization.lock'}[stage]
                        if busy(out/lockname):statuses[key]='existing_worker';continue
                        retry=PARENT/(key+'.retry')
                        if retry.exists():
                            errors[key]=0;failed.pop(key,None);retry.unlink()
                        if errors.get(key,0)>=2:statuses[key]='needs_attention';continue
                        cmd=schedule(model,ds,stage,s)
                        if cmd is None:statuses[key]='waiting_for_inputs';continue
                        if current-last_launch.get(key,0)<25:statuses[key]='handoff';continue
                        env=sandbox_env(BASE/'work'/rid/'controller_runtime')
                        with (out/(ds+'_three_'+stage+'.log')).open('a') as log:
                            active[key]=subprocess.Popen(cmd,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT)
                        last_launch[key]=current;statuses[key]='worker_started'
            summary(records)
            status = "running" if selected_pending else "partial"
            if complete:
                status = "complete"
            dump(PARENT/'status.json',dict(status=status,runs=RUNS,stages=statuses,
                failures=failed,pids={k:v.pid for k,v in active.items()},results={m+'_'+d:s for m,d,s in records}))
            if "needs_attention" in statuses.values():
                raise SystemExit(f"阶段失败，请核对 {PARENT / 'status.json'} 及对应运行日志")
            if not selected_pending and not active:
                return
            time.sleep(15)

if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        if busy(PARENT / "controller.lock"):
            raise SystemExit(75)
        raise
