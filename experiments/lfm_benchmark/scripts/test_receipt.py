"""Summarize the actual command ledger; preserve independent receipts for each run."""
import csv
import re
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
require_server()
from common import BASE,atomic,inside,read_json,rundir

def create(out):
    rows=list(csv.reader(inside(out/"commands.tsv").open(),delimiter="\t"))
    ident=read_json(out/"identity.json")
    metrics=read_json(out/"metrics.json")
    scope=read_json(out/"scope_receipt.json")
    lines=["# 服务器实测验收记录","",f"运行 `{out.name}`，主机 `{ident['host']}`，解释器 `{ident['interpreter']}`。",
           "","|命令标签|开始 UTC|结束 UTC|退出码|测试回执|","|---|---|---|---:|---|"]
    for name,t0,t1,rc,command in rows:
        p=inside(out/(name+".log"))
        log=p.read_text(errors="replace") if p.is_file() else ""
        count=", ".join(re.findall(r"\b\d+ (?:passed|skipped|failed|errors?)\b",log))
        lines.append(f"|{name}|{t0}|{t1}|{rc}|{count or '—'}|")
    lines+=["","## 精确命令","",*["- `"+r[4].replace("|","\\|")+"`" for r in rows],
            "","## 状态与证据","",*["- "+k+"　"+v for k,v in metrics["stage"].items()],
            "",f"受保护代码 Git 状态一致 {scope['protected_git_equal']}，逐项复核 {scope['checked_reference_files']} 个历史入口，变化 {len(scope['changed_reference_sources'])}。",
            "", "分阶段日志、实际时间和退出码见 [命令明细](commands.tsv)。GPU 调度或缺本轮缓存的 75 表示资源待验。运行详情见 [中文报告](BENCHMARK_REPORT.md)。"]
    atomic(out/"test_report.md","\n".join(lines)+"\n")
    return out/"test_report.md"

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True)
    out=rundir(p.parse_args().run_id)
    written=create(out)
    top=inside(BASE/"test_report.md")
    marker=f"## 运行 {out.name}"
    content=top.read_text() if top.exists() else "# 实测验收归档\n"
    detail=written.read_text().replace("# 服务器实测验收记录",marker,1)
    for target in ("commands.tsv","BENCHMARK_REPORT.md"):
        detail=detail.replace("]("+target+")","](results/"+out.name+"/"+target+")")
    if marker not in content:
        atomic(top,content.rstrip()+"\n\n"+detail)
    print(str(written))
