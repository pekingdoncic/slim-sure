"""Validate the completed Smoke and build its engineering receipt independently of tqdm output."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

from experiments.ccs_slim_v2_diag.diag.protocol import read,write,sha
from experiments.ccs_slim_v3.training.options import EXP
from experiments.ccs_slim_v3.training.summarize_results import number,table


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def main(root):
    root=root.resolve();audit=EXP/"audit"
    state=read(root/"run.json");receipt=read(root/"gate_receipt.json")
    assert state["phase"]=="COMPLETE" and state["mode"]=="smoke" and receipt["science"]=="NOT_EVALUATED"
    assert set(receipt["sealed"].values())=={"NOT_RUN"}
    run=read(root/"identity.json");active=read(root/"active_execution.json") if (root/"active_execution.json").exists() else run
    base=active["details"]["base"];hw=base["hardware"]
    repo=Path(active["details"]["path"]["repo_root"])
    assert all(sha(p)==h for p,h in read(root/"data_hashes.json").items())
    assert all(sha(repo/p)==h for p,h in base["code"].items())
    assert sha(active["details"]["path"]["weights"])==base["weights"]
    assert sha(repo/"utils/metrics.py")==base["solver"]
    assert sha(EXP/"configs/fp16_kernels.json")==base["forward"]["fp16_kernel_sha"]
    structured=(root/"train.log").read_bytes()
    assert b"\r" not in structured and b"\x1b" not in structured
    assert all(isinstance(json.loads(line),dict) for line in structured.splitlines())
    assert {d:len(items) for d,items in base["samples"].items()}=={"md":2,"tp":6}
    groups=("fixed8","adaptive","adaptive_texdrop");visits={};augs={};committed={}
    for group in groups:
        allrows=[]
        for side,start in ((1024,0),(1216,10)):
            folder=root/"groups"/group/f"R{side}"
            pointer=read(folder/"last.json")
            assert pointer["step"]==start+10 and pointer["cursor"]==16*(start+10)
            assert sha(folder/pointer["path"])==pointer["sha256"]
            segment=[read(folder/"updates"/f"{i:06d}.json") for i in range(start+1,start+11)]
            assert [r["step"] for r in segment]==list(range(start+1,start+11))
            assert [r["cursor"] for r in segment]==[16*i for i in range(start+1,start+11)]
            assert all(len(r["pair_ids"])==16 for r in segment)
            assert all(r["phase"]==("head_only" if r["step"]<=3 else "end_to_end") for r in segment)
            tr=read(folder/"probe/trials.json")
            assert set(tr)=={"2","4","8","16"}
            eligible=[r for r in tr.values() if r["status"]=="PASS"]
            expected=max(eligible,key=lambda r:r["pairs_s"])
            assert read(folder/"probe/selected.json")["selected"]==expected["micro"]
            for t in eligible:
                m=t["memory"];assert m["reserved_gib"]<=40 and m["min_free_gib"]>=10 and m["peak_process_gib"]<=44
                assert [v["phase"] for v in t["phases"]]==["head_only","end_to_end"] and t["phases"][1]["optimizer_state"]>0
            for r in segment:
                m=r["memory"];assert m["reserved_gib"]<=40 and m["min_free_gib"]>=10 and m["peak_process_gib"]<=44
            allrows.extend(segment)
        visits[group]=[i for r in allrows for i in r["pair_ids"]]
        augs[group]=[r["augmentation_sha"] for r in allrows]
        committed[group]=len(allrows)
    assert visits[groups[0]]==visits[groups[1]]==visits[groups[2]] and len(visits[groups[0]])==320
    assert augs[groups[0]]==augs[groups[1]] and augs[groups[1]]!=augs[groups[2]]
    assert len({read(root/"groups"/g/"initial.json")["sha256"] for g in groups})==1
    comparison=rows(root/"final_comparison.csv")
    perf=[r for r in comparison if r["origin"]=="current_training"]
    stages=("backbone_ms","ccfi_ms","bbr_routing_dedup_ms","bbr_sparse_logits_softmax_ms","lhg_disambiguation_ms","fine_rru_ms","other_postprocess_ms")
    assert len(perf)==3 and all(r["md_pairs"]=="2" and r["tp_pairs"]=="6" and all(float(r[k])>0 for k in stages) for r in perf)
    audit_v2=read(root/"v2_audit/audit.json")
    assert len(audit_v2["pairs"])==8 and all(all(r["checks"].values()) and r["counts"]["full_dual_softmax"]==1 for r in audit_v2["pairs"])
    assert len(audit_v2["independent"]["rows"])==8 and all(r["cached_pose_equal"] and all(r["hashes"].values()) for r in audit_v2["independent"]["rows"])
    backwards=read(root/"v2_audit/training_backward.json")
    assert len(backwards["rows"])==2 and all(r["counts"]=={"forward":1,"backward":0} for r in backwards["rows"])
    clinical=rows(root/"routing_costs.csv");routes={}
    for name in ("frozen_adaptive","frozen_random_0"):
        routes[name]={(r["domain"],r["pair_id"],r["direction"]):tuple(r[k] for k in ("d0_high","d0_eligible","d1_high","d1_eligible")) for r in clinical if r["model"]==name}
    assert len(routes["frozen_adaptive"])==8 and routes["frozen_adaptive"]==routes["frozen_random_0"]
    mat=rows(root/"1029_migration.csv");orders=rows(root/"order_sensitivity.csv")
    for c in ("adaptive-fixed8","adaptive_texdrop-adaptive","adaptive-P4_v2"):
        for scope,den in (("all_100",100),("old_P4_both_fail_93",93)):
            cells=[r for r in mat if r["comparison"]==c and r["cohort"]==scope]
            assert len(cells)==36 and len({(r["reference_class"],r["new_class"]) for r in cells})==36
            assert int(cells[0]["expected"])==den and sum(int(r["count"]) for r in cells)==int(cells[0]["observed"])
            assert all(int(row["count"])==len(json.loads(row["pair_ids"])) for row in cells)
        assert {int(r["permutation"]) for r in orders if r["comparison"]==c and r["scene"]=="scene_equal"}=={-1,0,1}
    assert {int(r["solver_seed"]) for r in orders}=={66}
    tex=rows(root/"texture_supervision.csv")
    assert len(tex)==6
    for row in tex:
        assert int(row["sampled"])==20 and int(row["den"])>0 and int(row["after"])-int(row["before"])==int(row["gained"])-int(row["lost"])
        if row["model"]!="adaptive_texdrop":assert int(row["triggered"])==int(row["gained"])==int(row["lost"])==0
    cache=read(root/"cache_acceptance/acceptance.json");assert cache["status"]=="PASS"
    assert all(r["identity"]==read(root/"eval_baselines_unified/stage.json")[k]["identity"] for k,r in cache["results"]["exact"].items())
    for name in ("P1","P3_v1","P4_v2"):
        speed=read(root/"eval_baselines_unified"/name/"speed/perf.json")
        settings=speed["settings"]
        assert (settings["warm"],settings["repeats"],settings["batch"],settings["res"],settings["fp16"])==(1,1,1,1216,True)
        assert settings["ids"]==base["samples"]["md"] and settings["gpu"]["uuid"]==hw["uuid"]
        assert settings["forward"]==base["forward"] and speed["clean"]["n"]==2
    replay_dir=root/"engineering_replay"
    real_replay=read(replay_dir/"step11_equal_micro.json")
    from .check_step_replay import REPLAY_LIMITS, validate_replay
    validate_replay(real_replay)
    assert real_replay["step"]==11 and real_replay["cursor"]==176 and real_replay["rng_cpu_equal"] and real_replay["rng_cuda_equal"]
    assert real_replay["micro"][0]==real_replay["micro"][1]
    assert len(real_replay["pair_ids"])==16
    protected=(audit/"before.protected").read_bytes()==(audit/"after.protected").read_bytes()
    status=(audit/"supplement_before.status").read_bytes()==(audit/"after.status").read_bytes()
    assert status
    external_writes=None
    if not protected:
        from .protected_observation import verify
        external_writes=verify(root)
    required=["FINAL_RESEARCH_REPORT.md","NEGATIVE_RESULTS.md","final_comparison.csv","final_comparison.md","order_sensitivity.csv",
              "1029_migration.csv","1029_geometry.csv","resources.csv","routing_costs.csv","gate_receipt.json"]
    evidence={p:sha(root/p) for p in required}
    commands=[];allcmd=[]
    import importlib.metadata as metadata
    import importlib.util
    versions={}
    for pkg in ("torch","triton","mamba-ssm","causal-conv1d","opencv-python","opencv-python-headless","numpy","timm","kornia","scipy"):
        try:versions[pkg]=metadata.version(pkg)
        except metadata.PackageNotFoundError:continue
    registry=read(EXP/"configs/fp16_kernels.json")
    loaded_sources={}
    for name in registry["kernels"]:
        module=name.rsplit(".",1)[0];spec=importlib.util.find_spec(module)
        if spec and spec.origin:loaded_sources[module]=dict(path=spec.origin,sha256=sha(spec.origin))
    for module in ("causal_conv1d_cuda","selective_scan_cuda"):
        spec=importlib.util.find_spec(module)
        if spec and spec.origin:loaded_sources[module]=dict(path=spec.origin,sha256=sha(spec.origin))
    write(root/"native_runtime.json",dict(hardware=hw,packages=versions,compiled_forward_sources=loaded_sources,
        backbone="src.backbone.convmamba.ConvVMamba",git_head=(audit/"before.head").read_text().strip()))
    checked=("compile","syntax","help","pytest","config_short","config_medium","config_full","smoke",
             "native_training_trace","actual_transition_replay","baseline_cache","external_inventory","summary_rebuild","git_status")
    for d in sorted(audit.glob("20*T*Z")):
        for key in checked:
            file=d/(key+".json")
            if file.is_file():allcmd.append(dict(name=key,attempt=d.name,**read(file)))
    for key in checked:
        cmd=next(v for v in reversed(allcmd) if v["name"]==key)
        assert cmd["exit"]==0;commands.append(cmd)
    lasttest=next(x for x in commands if x["name"]=="pytest")
    testline=Path(lasttest["log"]).read_text().strip().splitlines()[-1]
    stage_state=dict(mode="smoke",run=root.name,status="PASS",science="NOT_EVALUATED",hardware=hw,steps=committed,
        formal_exposures=sum(map(len,visits.values())),scope=receipt["coverage"],sealed=receipt["sealed"],preexisting_worktree_preserved=status,
        protected_metadata_unchanged=protected,protected_write_attribution=external_writes,
        artifacts=evidence,commands=commands,prior_attempts=allcmd,pytest=testline,
        cached_pose_atol_deg=1e-7,independent_ordered_outputs="exact sha256",real_committed_replay=real_replay,replay_limits=REPLAY_LIMITS,
        sealed_access_evidence="whitelisted development and legal training entry paths, ordered pair receipts, no sealed entry invoked")
    write(root/"software_receipt.json",stage_state)
    cmdset=[dict(check=x["name"],exit=x["exit"],seconds=round(x["seconds"],2),attempt=x["attempt"]) for x in commands]
    report=["# CCS-SLiM v3 服务器工程验收",f"**PASS**　{testline}。Smoke 共 60 次正式优化更新、960 对正式曝光。科学门禁 NOT_EVALUATED。",
        f"设备 {hw['name']}，UUID {hw['uuid']}，驱动 {hw['driver']}，PyTorch {hw['torch']}，CUDA {hw['cuda']}，OpenCV {hw['opencv']}。BF16 训练，确定性 FP16 推理。",
        table(cmdset,["check","exit","seconds","attempt"]),
        "稀疏 DS 在同边集与最终 logits 上与小图 masked-dense 前向、梯度容差分别为 atol=rtol=2e−6。受控 RRU 保留激活与重计算的两次输出逐位相同，梯度容差 rtol=1e−3、atol=2e−4。固定预算与随机配额、图层和真实 Conv-Mamba 梯度、BN 冻结、两次 RRU、真实灰度增强与几何、同分母 Sobel 和中断重放均已检查。",
        "8/8 对的原生 v2 与 v3 K16 边集、Top-M、概率、有序坐标、置信度和位姿一致。独立进程逐位比较有序输出，归档匹配以 seed 66、1e−7° 容差重放。两个真实训练访问分别测得前向 1 次全边 DS、反传重算 0 次。",
        "R1216 最初在 RRU 梯度重计算时出现张量元数据冲突。已保留两次原生 RRU 运算的中间激活，重新探档并从原 R1024 最后提交恢复。FP16 自动选核曾造成跨进程坐标漂移，现按合法训练访问 0 冻结 Triton 配置。旧输出归档在 engineering_replay/before_fp16_freeze，测评与测速均按新前向身份重做。",
        "实际资源、逐步曝光和 CUDA Event 算子明细见资源表、阶段 records 与 v2_audit。Smoke 使用固定 2 个 MD 和 6 个 TP 对，1029 表同步列出相对 100/93 的真实覆盖。",
        "补充任务开始时已有的工作树改动保留。封存域全为 NOT_RUN。Short、Medium、Full 已验证 CLI 解析与预算。"]
    if protected:
        report.append("原受保护目录的文件名、大小和 mtime 汇总与起点一致。")
    else:
        writers=external_writes["last"]["writers"]
        report.append("受保护目录的整体元数据哈希发生变化。两份旧 v2 运行遥测由本任务开始前已在运行的独立进程持续更新。两次观察期间，这两份文件的 mtime 均继续前移，其余受保护文件的元数据清单一致。原始哈希、修改目录及进程来源保存在 protected_writes.json。")
        report.append(table([dict(file=k,pid=v["pid"],script=Path(v["source"]).name) for k,v in sorted(writers.items())],["file","pid","script"]))
    if real_replay:
        report.append(f"真实第 11 步重放的模型 max_abs={real_replay['state']['max_abs']:.6g}，相对 L2={real_replay['state']['relative_l2']:.6g}；AdamW 状态相对 L2={real_replay['optimizer']['relative_l2']:.6g}。逻辑样本、增强参数和学习率逐项匹配。")
    content="\n\n".join(report)+"\n"
    trace=[dict(side=x["side"],visit=x["logical_visit"],pair=x["pair_id"],rru_storage=x["rru_storage"],
                DS_forward=x["counts"]["forward"],DS_backward=x["counts"]["backward"]) for x in backwards["rows"]]
    content+="\n原生 BF16 训练追踪使用独立的合法访问，先预热同一图像对。各次 RRU 的实际激活策略记录如下。\n\n"+table(trace,list(trace[0]))+"\n"
    (EXP/"test_report.md").write_text(content);(root/"test_report.md").write_text(content)
    print(json.dumps(dict(test=testline,pairs=receipt["coverage"],steps=committed,protected=protected),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);main(p.parse_args().folder)
