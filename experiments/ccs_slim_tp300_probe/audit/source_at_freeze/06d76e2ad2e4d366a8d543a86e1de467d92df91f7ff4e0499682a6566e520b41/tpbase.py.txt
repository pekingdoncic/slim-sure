"""Frozen TP validation cohort, input receipts and transactional artifacts."""
import csv
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
E = ROOT / "experiments"
V3 = E / "ccs_slim_v3/reports/medium/v3_medium_fixed8_01"
SHORT = E / "ccs_slim_v3/reports/short/v3_short_01"
V2 = E / "ccs_slim_v2/reports/medium/v2_medium_01"
DG = E / "ccs_slim_v2_diag/reports/full/20261202T142647713575Z_523e631f"
LEG = E / "ccs_slim_v3_prosac_probe"
PRO = LEG / "reports/full/20261204T082243576605Z"
MAN = E / "lowtex_pro5000_hr_aug/manifests/texturepoor_val_pairs.json"
sys.path.insert(0, str(LEG))
import science as sc
from archive import digest, sha, fingerprint

MODELS = ("F8","P8","P6","P16","P6_01")
SCENES = ("1012","1026","1029")
DIRS = {"F8": V3/"groups/fixed8/R1216/dev", "P8": V3/"frozen_routes/K8",
        "P16": V3/"frozen_routes/K16", "P6": DG/"pairs/p4_v2/k6_t0.2_nall_r1/tp",
        "P6_01": DG/"pairs/p4_v2/k6_t0.1_nall_r1/tp"}
IDS = dict(zip(MODELS, ("480b9122fd13ce5559104bf9421959875a035c87cd4bd497e53bd6ed96f772e6",
 "592700e6b1e7120ac2c6400313f8eae66d4d0c493ddc2c0fbf6b0068716b01c1",
 "357f38ab4f82eadaa3b1ee6035f21106349930731ffc7454c42d62ad3f5a4146",
 "b8b643cd09ba8caab5fc1f8adf12c5445ed5859ac3e66b3036196332e1ec4b32",
 "a18504e54f9f48fa3996a1bce59de92c0df66296293e249435ef459a2b79347f")))
F8SHA="f6ca1256fdc8cc280cbe18535ead9c34a8577cba8d6630e5a80115dc7b1a2f93"
P4SHA="ec54385c30f97686dfc32226156ad52eec539008c1279d5ad3d640f122cbe4c8"
OFFSHA="bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132"

def check(ok, why):
    if not ok:
        raise ValueError(why)

def read(p):
    return json.loads(Path(p).read_text())

def atomic(p, emit, binary=False):
    p=Path(p)
    check(p.resolve().is_relative_to(BASE), str(p))
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+".partial."+str(os.getpid()))
    try:
        with tmp.open("wb" if binary else "w", **({} if binary else {"encoding":"utf8","newline":""})) as f:
            emit(f)
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)

def note(p,s):
    atomic(p,lambda f:f.write(s))

def dump(p,obj):
    atomic(p,lambda f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(",",":")))

def csvout(p,rows,fields=()):
    cols=list(dict.fromkeys([*fields,*(k for r in rows for k in r)]))
    def emit(f):
        w=csv.DictWriter(f,cols)
        w.writeheader()
        w.writerows(rows)
    atomic(p,emit)

def csvin(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))

def npout(p,d):
    atomic(p,lambda f:np.savez_compressed(f,**d),True)

def loadnp(p):
    with np.load(p,allow_pickle=False) as z:
        return dict(z)

def runcheck():
    check(socket.gethostname().split(".")[0]=="ai-px","wrong host")
    check(Path(subprocess.check_output(["git","rev-parse","--show-toplevel"],cwd=ROOT,text=True).strip())==ROOT==Path("/home/gpudev02/project/slim-sure_work"),"wrong repository")
    check(os.environ.get("PYTHONDONTWRITEBYTECODE")=="1","bytecode isolation")

def cohort(mode):
    check(sha(MAN)=="dcc6d6af9d485c6b5476f3d1e41941dd03a763e39c31cee30ca97b6083178c94","TP manifest SHA")
    rows=read(MAN)
    check(len(rows)==300 and len({r["pair_id"] for r in rows})==300,"coverage")
    ids=set()
    for s in SCENES:
        sub=[r for r in rows if str(r["scene"])==s]
        check(len(sub)==100,"scene coverage")
        ids.update(sub[i]["pair_id"] for i in (0,49,99))
    return [r for r in rows if mode=="full" or r["pair_id"] in ids]

def meta(r):
    return dict(scene=str(r["scene"]),pair_id=r["pair_id"],wh=[r["wh0"],r["wh1"]],**{k:r[k] for k in ("K0","K1","T_0to1")})

def pairkey(r):
    return digest([str(r["scene"]),r["pair_id"],"0to1"])

def paths(out,m,r):
    p=Path(out)/"raw"/m/pairkey(r)
    return p.with_suffix(".npz"),p.with_suffix(".json")

def receipt(m,r):
    s,pid=str(r["scene"]),r["pair_id"]
    dg=m.startswith("P6")
    ident=IDS[m]
    p=(DIRS[m] if dg else DIRS[m]/"pairs")/((digest([s,pid]) if dg else digest(["tp",s,pid,"0to1"]))+".json")
    j=read(p)
    u=j["payload"]
    check(j["identity"]==ident and j["digest"]==digest(u),f"{m}/{pid}: forward identity or receipt digest")
    row=u["row"]
    mm=u["meta"] if dg else row["meta"]
    expect=meta(r)
    for k in expect:
        check(np.array_equal(mm[k],expect[k]),f"{m}/{pid}: manifest {k}")
    if dg:
        check(row["effective_k"]==6 and row["effective_thr"]==(.2 if m=="P6" else .1),f"{m} actual route")
    else:
        check(row["resolution"]==1216 and row["direction"]=="0to1",f"{m} coordinate protocol")
    blob=p.with_suffix(".npz")
    blobsha=u["blob"] if dg else u["files"][blob.name]
    check(sha(blob)==blobsha,f"{m}/{pid}: blob SHA")
    return p,blob,blobsha,row

PROTOCOL="""# TP Dev 冻结协议 v1
唯一选型指标：1012、1026、1029 各 100 对原生方向和顺序；每次排列先算场景 AUC，再等权平均，最后平均五次 U5。目标 20/100。Smoke 各场景第 1、50、100 对，仅验收。
F8 是 medium 最终 8000 步；P8/P6/P16 与单列 P6_01 是同一冻结 P4 提名权重，实际 K 和阈值由原始回执验证，禁止跨 K 截断。A 全部 R1216 有效长边1200、右底补齐、严格 FP16/eval/B1、LHG、RRU-2、无 Top-N。
原图像素，原生相机归一化和 recoverPose，OpenCV 单线程、每次 seed 66，阈值0.5、置信度0.99999。R0/R5 经典 RANSAC，U0/U5 USAC_PROSAC，上限1000；五排列复用 prosac-probe-v1 的 TP、scene、pair_id、0to1、编号0…4，与模型无关。R0 先逐对审计；旧 P8 B…B_p4 对齐。角度绝对容差1e-7度。少于5点或几何失败固定分母，误差无穷。系统异常中止标 INCOMPLETE；不作为几何失败。
F8−P8、P8−P16、P6−P16、F8−P16 主比较 U5；组内 R5−R0、U0−R0、U5−R5、U5−R0。场景内有放回、臂与排列共用样本索引，PCG64(66)，3000次百分位95%区间。记录五次样本SD、极值。
S832 官方 outdoor 配置+官方权重，R832，两个粗特征图各自特征范数 > 0.30×最大范数，保留原生 fallback，原有 coarse 匹配阈值独立。采集候选数。36 对历史只作附录。外部独立环境原图导出，主环境统一求解。
冻结 P4 候选 P8、P6、P16、P6_01 按 U5 选最高（完全同分按以上顺序），排除新训 F8。S832 为 B。≤10度双角成功，另一方>45度或失败单列。oracle 取两支逐对逐排列较低最大角，仅诊断。FUSE：各支自身分数降序、原序索引破平局；左图32px行列网格轮转；从 A 起两支交替，耗尽继续；两端距离均≤2px才抑制，无上限。FUSE 空间排序在每格保留融合原序，绝不跨模型比分。USAC_PROSAC 空间单次。MAGSAC 做 M1k 与 M10k 对照，五相同随机排列及空间单次。几何真值只用于事后评价。
TP14 test、MegaDepth-1500、ScanNet-1500 均 NOT_RUN。资源上限44GiB整卡预留10GiB。计时和MD仅辅助；训练不启动。"""
def freeze(out,mode,external):
    rows=cohort(mode)
    src={str(p.relative_to(ROOT)):sha(p) for p in [BASE/"tpbase.py",BASE/"tpcompute.py",BASE/"tpmodel.py",BASE/"tpreport.py",BASE/"tpforward_cache.py",BASE/"tprun.py",BASE/"scripts/run_tp300_probe.sh",LEG/"science.py", LEG/"archive.py",ROOT/"utils/metrics.py",ROOT/"src/slim.py",ROOT/"configs/cfg_outdoor_test.py",E/"ccs_slim_v2_diag/diag/native.py",E/"ccs_slim_v2_diag/diag/scan_engine.py",E/"ccs_slim_v3/evaluation/development.py",E/"lowtex_pro5000_hr_aug/data/pad32_adapter.py",E/"lowtex_pro5000_hr_aug/evaluation/eval_hr.py"]}
    protocol=PROTOCOL+"\n\n数值入口 SHA-256："+digest({k:v for k,v in src.items() if k.endswith(("tpcompute.py","tpmodel.py","science.py","metrics.py","src/slim.py","pad32_adapter.py"))})+"\n"
    ph=hashlib.sha256(protocol.encode()).hexdigest()
    fptr=read(V3/"groups/fixed8/R1216/last.json")
    shortlist=read(SHORT/"groups/fixed8/R1216/last.json")
    pptr=read(V2/"selection.json")["p4_v2"]
    weights={"F8":V3/"groups/fixed8/R1216"/fptr["path"],"P4":Path(pptr["path"]),"S832":ROOT/"ckpt/megadepth_19epochs.ckpt"}
    check([sha(p) for p in weights.values()]==[F8SHA,P4SHA,OFFSHA],"checkpoint SHA")
    v3=read(V3/"identity.json")["details"]; dg=read(DG/"identity.json")
    check(v3["base"]["checkpoint"]["p4_v2"]==dg["checkpoint_sha"]["p4_v2"]==P4SHA and v3["base"]["weights"]==dg["weights_sha"]==OFFSHA,"archive checkpoints")
    check(v3["groups"]["fixed8"]["lhg"] and v3["base"]["forward"]["precision"]=="float16" and v3["base"]["forward"]["active_long_side"]==1200,"forward protocol")
    for m in ("P8","P16","F8"):
        check(read(DIRS[m]/"eval.json")["identity"]==IDS[m],m)
    audit=[]
    for m in MODELS:
        for r in rows:
            p,b,h,row=receipt(m,r)
            audit.append(dict(model=m,scene=r["scene"],pair_id=r["pair_id"],direction="0to1",receipt=str(p.relative_to(ROOT)),receipt_sha=sha(p),npz_sha=h,forward_identity=IDS[m],n=row["n_matches"],weight_sha=F8SHA if m=="F8" else P4SHA,status="VERIFIED",protocol_sha256=ph))
    for m in ["S832","RoMa","LoMa"]:
        audit.append(dict(model=m,status=("FORWARD_REQUIRED" if m=="S832" else external[m]["status"]),protocol_sha256=ph))
    import cv2
    import torch
    frozen_checkpoint=torch.load(weights["P4"],map_location="cpu",weights_only=False)
    actual_step=int(frozen_checkpoint["step"])
    actual_batch=int(frozen_checkpoint["config"].get("effective_batch_size",16))
    check(actual_step==7000 and frozen_checkpoint["identity"]==pptr["identity"] and fptr["cursor"]==128000,"nominated step/cursor")
    del frozen_checkpoint
    extras=[E/"ccs_slim_v2_diag/diag/native.py",E/"ccs_slim_v3/training/worker.py",E/"ccs_slim_v3/evaluation/baselines.py",E/"ccs_slim_v3/evaluation/kernel_registry.py",V3/"v2_audit/independent_process.json",DG/"verification.json",E/"ccs_slim_v2_repro_audit/reports/acceptance.json",PRO/"pair_results.csv"]
    audited_entries={str(x.relative_to(ROOT)):sha(x) for x in extras}
    identity=dict(protocol_sha256=ph,host=socket.gethostname(),root=str(ROOT),git=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),manifest=str(MAN.relative_to(ROOT)),manifest_sha=sha(MAN),cohort_sha=digest([meta(r) for r in rows]),mode=mode,count=len(rows),source_sha256=src,opencv=cv2.__version__,numpy=np.__version__,weights={m:dict(path=str(p),sha256=h) for (m,p),h in zip(weights.items(),(F8SHA,P4SHA,OFFSHA))},F8_final=fptr,F8_short=shortlist,P4_nominated=dict(**pptr,step=actual_step,exposures=actual_step*actual_batch,trajectory_final_step=8000),audited_entries=audited_entries,effective_forward=v3["base"]["forward"],frozen_groups=IDS,medium_identity=read(V3/"identity.json")["identity"],short_identity=read(SHORT/"identity.json")["identity"],diag_identity=dg["identity"],prior_prosac=str(PRO),repro_audit=str(E/"ccs_slim_v2_repro_audit"),determinism_evidence=str(V3/"v2_audit/independent_process.json"),external=external,sealed={k:"NOT_RUN" for k in ("TP14 test","MegaDepth-1500","ScanNet-1500")})
    if (out/"identity.json").exists():
        old=read(out/"identity.json")
        check(all(old[k]==identity[k] for k in ("protocol_sha256","cohort_sha","weights","frozen_groups","opencv","numpy")),"resume identity mismatch")
    sys.path.insert(0,str(BASE/"audit"))
    from inputs import validate
    identity["unique_tp_images_verified"]=validate(out,rows,ph)
    note(out/"protocol_frozen.md",protocol)
    dump(out/"identity.json",identity)
    csvout(out/"cache_audit.csv",audit)
    return ph
