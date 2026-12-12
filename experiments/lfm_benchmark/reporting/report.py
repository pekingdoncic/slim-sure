"""Render only run ledgers and derived summary tables; the reporting process has no model or data reader."""
import csv
import json
from pathlib import Path
from common import BASE, atomic, digest, dump, inside, read_json, table
from eval_pipelines.evaluate import cpu_only

MANIFEST_SHA="75598ef6296b1ddd2f06507519704c74cecb02c6b93ab2c510d1b14329665828"
def optional(out,name,default):
    p=inside(out/name)
    return read_json(p) if p.is_file() else default

def csv_rows(p):
    p=inside(p)
    if not p.is_file(): return []
    with p.open(newline="") as f: return list(csv.DictReader(f))

def fmt(val,places=3):
    if val in ("",None): return "—"
    return f"{float(val):.{places}f}"

def triple(x):
    return " / ".join(fmt(v) for v in x)

def dataset_path(out,rel):
    from access_policy import relative
    return inside(out/relative(rel))

def render(out):
    manifest=read_json(out/"smoke_manifest.json")
    rows=manifest["rows"]
    if digest(rows)!=manifest["sha256"] or manifest["sha256"]!=MANIFEST_SHA: raise PermissionError("unverified reporting cohort")
    ids={r["id"] for r in rows}
    gp=optional(out,"gpu_pending.json",{})
    resume=optional(out,"resume_check.json",{})
    cached=optional(out,"cache_manifest.json",{})
    index=optional(out,"evaluation_index.json",{})
    old=optional(out,"legacy_replay.json",{})
    coord=optional(out,"coordinate_check.json",[])
    third=optional(out,"third_party.json",{})
    progress=optional(out,"progress.json",{"stages":[]})
    current={}; historical={}; current_pairs=[]; refpairs=[]; solver=[]
    for protocol,entry in index.items():
        folder=dataset_path(out,entry["path"])
        current[protocol]=read_json(folder/"metrics.json")
        batch=csv_rows(folder/"solver_trials.csv")
        if {r["id"] for r in batch}!=ids: raise ValueError("evaluation ledger has unexpected IDs")
        solver.extend(dict(r,source="CURRENT_GPU") for r in batch)
        if protocol=="r0": current_pairs=batch
    if old.get("directory"):
        folder=dataset_path(out,old["directory"])
        historical=read_json(folder/"metrics.json")
        refpairs=csv_rows(folder/"pairs.csv")
        items=csv_rows(folder/"solver_trials.csv")
        if {r["id"] for r in items}!=ids or {r["id"] for r in refpairs}!=ids: raise ValueError("archive ledger has unexpected IDs")
        solver.extend(dict(r,source="HISTORICAL_REFERENCE") for r in items)
    reports=[(r,"CURRENT_GPU") for r in current_pairs]+[(r,"HISTORICAL_REFERENCE") for r in refpairs]
    table(out/"pairs.csv",(dict(r,source=s) for r,s in reports),["source","id","legacy_id","scene","wh0","wh1","raw_count","valid_count","matches","sampson_good","sampson_valid","coverage0","coverage1","rotation_deg","translation_deg","status","solve_ms","forward_ms"])
    table(out/"solver_trials.csv",solver,["source","model","id","scene","protocol","trial","order_sha","matches","sampson_good","sampson_valid","coverage0","coverage1","rotation_deg","translation_deg","status","solve_ms"])
    for name,cols in (("bags",["dataset","scene","bag","registered_images","expected_images","status","auc3","auc5","auc10","acc","comp"]),
                      ("queries",["dataset","group","query","localized","rotation_deg","translation_m","status"])):
        table(out/(name+".csv"),[],cols)
    if not (out/"replay_diff.csv").exists(): table(out/"replay_diff.csv",[],["model","id","protocol","trial","rotation_delta","translation_delta","verified"])
    if not cached:
        cached=dict(status="NO_NEW_FORWARD_CACHE",model="s832",source="CURRENT_RUN",path=None,pairs=[],
                    historical_index=(old.get("directory","")+"/identity.json") if old else None)
        dump(out/"cache_manifest.json",cached)
    if not resume:
        resume=dict(status="PENDING_SERVER_GPU",controlled_exit=None,committed_pairs=0,reused_ids=[],original_shards_unchanged=None,
                    reason="缺少本轮真实 GPU 首分片；无法执行实际续跑。")
        dump(out/"resume_check.json",resume)
    required={"r0","u5","m10k_space"}
    zero=all(index.get(k,{}).get("forward_calls")==0 and index[k]["model_loads"]==0 and not index[k]["import_attempts"] for k in required if k in index) and required<=set(index)
    live_coord=len(coord)==9 and all(r["points_source"]=="current_gpu" and r["max_difference_px"]<=1e-3 for r in coord)
    core=(len(current_pairs)==9 and cached.get("path") and resume.get("controlled_exit")==86 and resume.get("original_shards_unchanged")
          and not resume.get("repeated_committed_ids") and len(resume.get("reused_ids",[]))>0 and live_coord and zero)
    core="PASS" if core else ("PENDING_SERVER_GPU" if gp or not current_pairs else "INCOMPLETE")
    checks={
      "STAGE_1A_CORE":core,"DUAL_GPU":resume.get("dual_gpu","DUAL_GPU_PENDING"),"LEGACY_REPLAY":old.get("status","NOT_VERIFIED"),
      "HLOC_INTEGRATION":third.get("hloc",{}).get("status","NOT_VERIFIED"),"DF_SFM_INTEGRATION":third.get("df_sfm",{}).get("status","NOT_VERIFIED")}
    counts=dict(current_gpu_pairs=len(current_pairs),current_forward_calls=resume.get("forward_calls",gp.get("forward_calls",0)),
                current_model_loads=gp.get("model_loads") if not current_pairs else None,
                replay_forward_calls=old.get("forward_calls"),pending_cache_evaluations=[k for k in sorted(required) if k not in current],
                controller_errors=sum(s["rc"] not in (0,75,86) for s in progress["stages"]))
    metrics=dict(stage=checks,counts=counts,current_gpu=current,historical_reference=historical,denominator="9 directed pairs; 3 per scene; equal weight for each scene",
                 seed=66,failures="failed geometry retains denominator; engineering errors stay separate",current_offline_verified=zero,formal="NOT_RUN")
    dump(out/"metrics.json",metrics)
    comparison=[]
    for src,models in (("CURRENT_GPU",{"S832":current}),("HISTORICAL_REFERENCE",historical)):
        for model,protocols in models.items():
            for k,m in protocols.items(): comparison.append(dict(source=src,model=model,protocol=k,auc5=m["mean"][0],auc10=m["mean"][1],auc20=m["mean"][2],eligible_for_ranking=False))
    table(out/"comparison.csv",comparison,["source","model","protocol","auc5","auc10","auc20","eligible_for_ranking"])
    def module(maturity,blocker,evidence,scope):
        return dict(maturity=maturity,blocker=blocker,evidence=evidence,input_scope=scope)
    modules={
      "access_policy":module("INTEGRATION_TESTED",None,["pytest_scope.log","access.jsonl","smoke_manifest.json"],"冻结九个 ID、合成拒绝测试"),
      "aachen_integrity":module("REAL_DATA_PASSED" if len(csv_rows(out/"aachen_integrity.csv"))==3 and all(r["status"]=="PASS" for r in csv_rows(out/"aachen_integrity.csv")) else "INTEGRATION_TESTED",None,["aachen_integrity.csv","aachen_files.csv"],"仅清单、解码"),
      "matrix":module("INTEGRATION_TESTED",None,["plan.csv","matrix.csv","pytest_scope.log"],"105 个静态任务"),
      "cache_io":module("REAL_DATA_PASSED" if current_pairs else "UNIT_TESTED",None,["pytest_cache_io.log","cache_manifest.json"],"原生索引、正反向、分片、合成崩溃"),
      "s832":module("REAL_DATA_PASSED" if current_pairs else "IMPLEMENTED",None if current_pairs else core,["coordinate_check.json","gpu_before.csv","run.log"],"可运行前向仅限已冻结九对"),
      "coordinates":module("REAL_DATA_PASSED" if coord else "UNIT_TESTED",None if live_coord else "PENDING_SERVER_GPU",["coordinate_check.json","coordinates","pytest_adapter.log"],"历史真实点/输入与本轮预处理；本轮 GPU 核验单列"),
      "geometry":module("REAL_DATA_PASSED" if old else "UNIT_TESTED",None,["pytest_geometry.log","replay_diff.csv"],"合成 MD/SN/HP；TP 历史 Smoke"),
      "legacy":module("REAL_DATA_PASSED" if old.get("status")=="VERIFIED" else "IMPLEMENTED",None if old.get("status")=="VERIFIED" else "NOT_VERIFIED",["legacy_conversion.csv","legacy_replay.json","replay_diff.csv"],"四组缓存各九对，原精度回放"),
      "hloc":module("UNIT_TESTED",checks["HLOC_INTEGRATION"],["pytest_bridges.log","third_party.json"],"合成跨对索引与 HDF5 文件"),
      "df_sfm":module("UNIT_TESTED",checks["DF_SFM_INTEGRATION"],["pytest_bridges.log","third_party.json"],"合成 bag、方向、原生及重数量化"),
      "resume":module("REAL_DATA_PASSED" if core=="PASS" else "UNIT_TESTED",None if core=="PASS" else core,["resume_check.json","pytest_cache_io.log"],"本轮新前向与合成分片分别验收"),
      "report":module("INTEGRATION_TESTED",None,["BENCHMARK_REPORT.md","metrics.json"],"本轮已归档账本")
    }
    dump(out/"module_status.json",dict(checks=checks,modules=modules))
    lines=["# SMOKE_ONLY / 9 PAIRS / NOT FOR PAPER RANKING",f"运行 `{out.name}`。核心状态 **{core}**。","## 服务器与输入"]
    idn=read_json(out/"identity.json")
    lines+= [f"主机 `{idn['host']}`，仓库提交 `{idn['commit']}`，解释器 `{idn['interpreter']}`。"]
    for r in csv_rows(out/"aachen_integrity.csv"):
        lines.append(f"- {r['group']} 有效 {r['valid']} / {r['expected']}，重复 {r['duplicates']}，缺失 {r['missing']}，零字节 {r['zero']}，解码失败 {r['decode_failed']}。")
    lines+=["设备、空闲显存、计算进程和软件构建见 [环境](environment.json) 与 [依赖复核](dependency_checks.json)。",
            "## 本轮 GPU 和原始记录",f"本轮完成 {len(current_pairs)} / 9 对新前向。恢复验收 {resume['status']}。"]
    if not current_pairs: lines+=["GPU 已有计算进程。本轮纯前向延迟、显存峰值、过滤前点数、实际 rank 产量和中断后跳过数均待测。"]
    lines+=["## 九对逐对记录","来源用 CURRENT_GPU 或 HISTORICAL_REFERENCE 标识。原始总数缺失时以 — 表示。Sampson 为通过点数 / 有效分母，两端覆盖按 32 px 网格计。",
            "|来源|有向 ID|场景|原图 0 / 1|原始 / 有效点|Sampson|覆盖 0 / 1|R0 旋转 / 平移 °|状态|R0 求解 ms|",
            "|---|---|---|---|---:|---:|---|---|---|---:|"]
    for r,s in reports:
        lines.append(f"|{s}|{r['legacy_id']}|{r['scene']}|{r['wh0']} / {r['wh1']}|{r.get('raw_count') or '—'} / {r['matches']}|{r['sampson_good']} / {r['sampson_valid']}|{fmt(r['coverage0'])} / {fmt(r['coverage1'])}|{fmt(r['rotation_deg'])} / {fmt(r['translation_deg'])}|{r['category']}|{fmt(r['solve_ms'])}|")
    if not reports:
        for r in rows: lines.append(f"|待验|{r['legacy_id']}|{r['scene']}|{r['wh'][0]} / {r['wh'][1]}|—|—|—|—|待验|—|")
    for source,protocols in (("本轮 GPU 匹配",current),("历史 S832 原精度缓存",historical.get("S832",{}))):
        lines+=["## "+source,"AUC@5° / 10° / 20°，0–100 分制。每次先在各场景固定三对上计分，再对三景等权。"]
        if not protocols: lines.append("无可用的本轮匹配缓存。")
        for k,m in protocols.items():
            lines.append(f"- {k}　{triple(m['mean'])}，几何失败 {m['geometry_failures']} / {m['solver_trials']}。")
        if "u5" in protocols:
            u=protocols["u5"]
            lines+=["### U5 五次原始成绩","|排列|AUC@5° / 10° / 20°|","|---|---|"]+[f"|{v['trial']}|{triple(v['mean'])}|" for v in u["trials"]]
            lines+=[f"样本标准差 {triple(u['sd'])}，最小 {triple(u['minimum'])}，最大 {triple(u['maximum'])}。"]
    lines+=["## 回放、坐标和文件定位"]
    if old:
        lines+=[f"历史四组缓存按相同方向共核对 {old['comparisons']} 条已有求解记录，差异 {old['discrepancies']} 条。历史评测模型加载 {old['model_loads']} 次、前向 {old['forward_calls']} 次，{old['unchanged_hdf5']} 个 HDF5 摘要保持一致。",
                "历史坐标保留归档的 float64 和有效点顺序，过滤前索引缺失。逐对原始数组键为 `p`、`q`、`score`、`native_index`。",
                f"[历史数组路径、逐文件 SHA-256 和协议](./{old['directory']}/identity.json) · [六种协议逐对明细](./{old['directory']}/solver_trials.csv) · [场景及五次排列统计](./{old['directory']}/metrics.json) · [场景内配对重采样](./{old['directory']}/paired_development.json)"]
    if cached.get("path"): lines.append(f"本轮原始点位于 `{cached['path']}` 的有向 ID 组，文件 SHA-256 `{cached['sha256']}`。")
    for c in coord:
        if c.get("figure"): lines.append(f"- 场景 {c['legacy_id'].split('/')[0]} 的有效域和匹配点，来源 {c['points_source']}。[检查图]({c['figure']})")
    lines+=["## 待验项目与执行边界"]+[f"- {k}　{v}" for k,v in checks.items()]
    lines+=["正式 MD、SN、TP14 及其余正式任务均为 NOT_RUN。105 格与 P0 的 30 项只做静态登记。Aachen 本轮仅执行完整性检查。三场景九对只用于验收工程。",
            "历史分支沿用原源码的焦距组合和共享掩码；统一分支使用两端四个焦距及各候选独立掩码。历史数值与新前向结果分开存档。",
            "文献来源及冲突见 [文献登记](../../configs/literature_results.yaml)。本次无用于论文排名的成绩。",
            "空闲 GPU 获准后可续验本轮新前向、实际中断恢复及三种缓存复算。第三方官方入口需在相应源码与依赖就绪后核实。",
            "[逐对 CSV](pairs.csv) · [求解明细](solver_trials.csv) · [回放差值](replay_diff.csv) · [数据访问与保护路径核验](scope_receipt.json)"]
    # Preserve contiguous Markdown table rows and separate all other blocks.
    body=""
    for i,line in enumerate(lines):
        prev=lines[i-1] if i else ""
        sep="\n" if ((line.startswith("|") and prev.startswith("|")) or (line.startswith("- ") and prev.startswith("- "))) else "\n\n"
        body+=("" if not i else sep)+line
    atomic(out/"BENCHMARK_REPORT.md",body+"\n")
    return dict(checks=checks,counts=counts,report="BENCHMARK_REPORT.md")

def report(out,access):
    with cpu_only() as guard:
        result=render(out)
        result.update(model_loads=0,forward_calls=0,model_import_attempts=guard.attempts)
        dump(out/"report_receipt.json",result)
        return result
