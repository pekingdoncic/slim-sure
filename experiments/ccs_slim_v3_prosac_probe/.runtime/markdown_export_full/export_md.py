"""Export the already verified full report. No model inference or new pose solver calls."""
from collections import Counter
import base64
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parent))
from md_raw import cell,header,render_pair,require,table_row,verify_pair
from md_summary import generate
from archive import BASE
from summaries import summarize
from verify import independent_auc

RUN=BASE/"reports/full/20261204T082243576605Z"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def stream_sha(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def file_sha(p):
    with p.open("rb") as f:return stream_sha(f)


def embedded(r):
    cfg=None;idx=0
    with (r/"PROSAC_CEILING_REPORT.html").open("rb") as stream:
        for line in stream:
            if line.startswith(b'<script id="experiment"'):
                cfg=json.loads(line.split(b">",1)[1].rsplit(b"</script>",1)[0])
            if not line.startswith(b'<script id="p'):continue
            tag,rest=line.split(b">",1)
            m=re.fullmatch(rb'<script id="(p[0-9]+)" type="application/octet-stream"',tag)
            require(m is not None and cfg is not None,"unexpected HTML payload")
            name=m[1].decode();info=cfg["items"][idx];idx+=1
            require(info["block"]==name,"HTML pair index order")
            compressed=base64.b64decode(rest.rsplit(b"</script>",1)[0],validate=True)
            require(compressed==(r/"payloads"/(name+".gz")).read_bytes(),"HTML and source pair differ")
            block=json.loads(gzip.decompress(compressed))
            require((info["model"],info["dataset"],info["pair_id"],info["direction"],info["uid"])==
                tuple(block["data"][k] for k in ("model","dataset","pair_id","direction","uid")),"pair identity")
            yield name,block
    require(cfg and idx==len(cfg["items"]),"incomplete HTML payload stream")


def index(path,items,ledger_path,protocol):
    with path.open("w",encoding="utf8",newline="\n") as f:
        f.write("# 完整开发集原始数据\n\n[阅读中文实验总结](SUMMARY.md)\n\n")
        f.write("本文件直接列出全部 10,008 条逐对逐方法的原始求解记录。按图像对查阅下列分卷，可读取实际送入求解器的全部原生匹配、精确排列和两阶段内点掩码。所有表格和数值都保存在 Markdown 文件内。\n\n")
        f.write("## 字段与读取方式\n\n")
        f.write("- 每个分卷保留一份两端原图坐标、缓存分数、原生索引、有效域、原图尺寸、相机内参、GT 相对位姿及逐点平方 Sampson 误差。精度由对应列的 dtype 指定，浮点文本可逐字节还原。\n")
        f.write("- 每个方法保留求解器、实际排序、随机状态、留点比例、估计与恢复后内点数、两项角度、失败原因、耗时及各输入哈希。缺失的角度或掩码以空值表示。每个分卷同时包含该方法的完整数值索引序列。前缀截断后，序列中的行号就是保留下来的点。\n")
        f.write("- 方法数组的 `offset` 从零开始。`indices` 连接原生表和按秩排列的两个掩码。五个噪声种子的预测值与有效标记按原生行号对齐。每个数组均给出 dtype、shape 和原始字节的 SHA-256。\n")
        f.write("- A 为原生经典重放，B、B_p1 至 B_p4 为五次预登记随机顺序，C 为缓存分数降序，D 为 GT 平方 Sampson 误差升序。C/D 的 75% 和 50% 行保留同一顺序前缀，MAGSAC 单列。带噪 GT 行用于假设排序相关性为 0.70 的敏感性实验。\n\n")
        f.write("## 按场景查找原生匹配分卷\n\n")
        for dom in ("md","tp"):
            selected=[r for r in items if r["dataset"]==dom]
            for scene in sorted({r["scene"] for r in selected}):
                f.write(f"### {dom.upper()} · {scene}\n\n")
                header(f,["图像对（打开原始匹配）","方向","原生匹配条数","方法记录","无有效位姿","A / B / C / D 位姿误差（°）"])
                for r in selected:
                    if r["scene"]!=scene:continue
                    # Pair IDs and paths come from the frozen Dev manifest.
                    rowlink=f"[{r['pair_id']}]({r['path']})"
                    table_row(f,[rowlink,r["direction"],r["matches"],r["methods"],r["failed"],r["pose"]])
                f.write("\n")
        f.write("## 逐对逐方法完整账本\n\n角度单位为度，耗时单位为秒。失败行保留原始状态和原因。误差、时间和哈希按原始账本输出。\n\n")
        with ledger_path.open(encoding="utf8",newline="") as stream:
            data=csv.DictReader(stream);header(f,data.fieldnames)
            for r in data:table_row(f,[r[k] for k in data.fieldnames])


def verify_index(path,ledger_path,items):
    references=set();seen=0
    with path.open(encoding="utf8") as f, ledger_path.open(encoding="utf8",newline="") as g:
        for line in f:
            references.update(re.findall(r'\]\((pairs/[^)]+\.md)\)',line))
            if line.startswith("## 逐对逐方法完整账本"):break
        require(references=={i["path"] for i in items},"Markdown pair links")
        for line in f:
            if line.startswith("| dataset |"):break
        else:raise ValueError("raw ledger table absent")
        next(f)
        for row in csv.DictReader(g):
            require(next(f)=="| "+" | ".join(cell(v) for v in row.values())+" |\n","raw ledger table disagreement")
            seen+=1
        require(not f.read().strip(),"trailing ledger records")
    return seen


def validate_metrics(proto,truth,rows):
    measured=summarize(proto,rows,independent_auc);maxdiff=0.
    for kind in ("coverage","migration"):
        require(measured[kind]==truth[kind],kind+" readback")
    for kind in ("main","deltas"):
        require(len(measured[kind])==len(truth[kind]),"table lengths")
        for x,y in zip(measured[kind],truth[kind]):
            for k,v in x.items():
                if k.startswith("auc@") and v is not None:
                    gap=abs(v-y[k]);maxdiff=max(maxdiff,gap)
                    require(gap<=proto["auc_atol"],"AUC disagreement")
                else:require(v==y[k],"row/denominator mismatch "+k)
    return maxdiff


def publish(r):
    t=time.monotonic()
    p=read(r/"protocol.json");v=read(r/"verification.json");s=read(r/"summary.json")
    require(p["run_id"]==r.name and p["mode"]=="full" and p["stop"]=="all planned methods completed" and v["status"]=="PASS","full run not certified")
    require((v["pairs"],v["raw_matches"],v["method_rows"])==(556,2456627,10008),"unexpected source totals")
    dest=r/"markdown";bundle=r/"FULL_MARKDOWN.zip"
    require(not dest.exists() and not bundle.exists(),"official Markdown output already exists")
    stage=r/".markdown_export_in_progress";stage.mkdir(exist_ok=True)
    stagezip=r/".FULL_MARKDOWN.in_progress.zip"
    items=[];allrows=[];total_masks=0;total_points=0;failed=0
    with (r/"pair_results.csv").open(encoding="utf8",newline="") as f:
        ledger=csv.DictReader(f)
        for name,block in embedded(r):
            d=block["data"];rel=Path("pairs")/d["dataset"]/d["scene"]/(name+".md")
            require((stage/rel).resolve().is_relative_to(stage.resolve()),"pair path")
            out=stage/rel
            if not out.is_file():
                tmp=out.with_suffix(".writing");render_pair(tmp,block,"../../../RAW_DATA.md");tmp.replace(out)
            result,n,m=verify_pair(out,block)
            total_points+=n;total_masks+=m
            for row in result:
                src=next(ledger)
                require(all(val==("" if row.get(k) is None else str(row[k])) for k,val in src.items()),"Markdown vs source CSV values")
            allrows.extend(result)
            lost=sum(x["status"]!="ok" for x in result);failed+=lost
            heads={x["method"]:x["pose_deg"] for x in result if x["method"] in ("A","B","C","D")}
            items.append(dict(dataset=d["dataset"],scene=d["scene"],pair_id=d["pair_id"],direction=d["direction"],methods=len(result),
                path=rel.as_posix(),matches=n,failed=lost,pose=" / ".join("—" if heads[m] is None else f"{heads[m]:.4f}" for m in ("A","B","C","D"))))
            if len(items)%50==0:print("verified pairs",len(items),"matches",total_points,"elapsed",round(time.monotonic()-t,1),flush=True)
        require(next(ledger,None) is None,"source ledger has trailing rows")
    require((len(items),total_points,len(allrows),failed,total_masks)==(v["pairs"],v["raw_matches"],v["method_rows"],v["failed_rows"],v["mask_arrays"]),"export totals")
    maxdiff=validate_metrics(p,s["statistics"],allrows)
    audit=dict(pairs=len(items),matches=total_points,rows=len(allrows),masks=total_masks,failed=failed,maxdiff=maxdiff)
    index(stage/"RAW_DATA.md",items,r/"pair_results.csv",p)
    require(verify_index(stage/"RAW_DATA.md",r/"pair_results.csv",items)==len(allrows),"Markdown ledger length")
    generate(stage/"SUMMARY.md",p,s,v,allrows,audit)
    paths=sorted(stage.rglob("*.md"));require(len(paths)==len(items)+2,"Markdown file count")
    hashes={f.relative_to(stage).as_posix():file_sha(f) for f in paths}
    print("zip write",len(paths),sum(f.stat().st_size for f in paths),flush=True)
    with zipfile.ZipFile(stagezip,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as zf:
        for name in ["SUMMARY.md","RAW_DATA.md",*(k for k in hashes if k.startswith("pairs/"))]:zf.write(stage/name,name)
    with zipfile.ZipFile(stagezip) as zf:
        require(set(zf.namelist())==set(hashes) and len(zf.namelist())==len(hashes),"ZIP members")
        for name,expected in hashes.items():
            with zf.open(name) as z:require(stream_sha(z)==expected,"ZIP readback "+name)
    size=sum(f.stat().st_size for f in paths);zipsha=file_sha(stagezip)
    stage.rename(dest);stagezip.rename(bundle)
    print(json.dumps(dict(audit,files=len(paths),markdown_bytes=size,zip_bytes=bundle.stat().st_size,zip_sha256=zipsha,
        root=str(dest),summary=str(dest/"SUMMARY.md"),raw=str(dest/"RAW_DATA.md"),bundle=str(bundle),elapsed_s=time.monotonic()-t),ensure_ascii=False),flush=True)


if __name__=="__main__":
    require("PROSAC_WRITE_GUARD" in os.environ and os.environ["CUDA_VISIBLE_DEVICES"]=="","server CPU isolation required")
    with (Path(__file__).parent/"export.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        publish(RUN)
