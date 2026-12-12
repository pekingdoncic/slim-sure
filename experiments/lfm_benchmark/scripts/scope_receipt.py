import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
ROOT=require_server()
from access_policy import registered
from common import BASE, atomic, digest, dump, inside, read_json, rundir, sha

PROTECTED=["train.py","test.py","src","configs",":(glob)experiments/lowtex_e2e_v1/**/*.py",":(glob)experiments/lowtex_pro5000_hr_aug/**/*.py",":(glob)experiments/ccs_slim_v[23]*/**/*.py"]
def protected():
    return subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"status","--porcelain=v1","--untracked-files=no","--",*PROTECTED],text=True)

def collect(out):
    now=protected()
    atomic(out/"protected_after.txt",now)
    previous=inside(out/"protected_before.txt").read_text()
    identity=read_json(out/"identity.json"); manifest=read_json(out/"smoke_manifest.json")
    if digest(manifest["rows"])!=manifest["sha256"]: raise ValueError("manifest changed")
    expected=identity["reference_source_sha256"]
    changed=[name for name,ref in expected.items() if sha(registered(ROOT,name))!=ref]
    commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()
    ids={r["id"] for r in manifest["rows"]}
    journal=inside(out/"access.jsonl")
    notes=[json.loads(s) for s in journal.read_text().splitlines()] if journal.is_file() else []
    invalid=[r for r in notes if r["id"] not in ids or r["split"]!="tp_dev_smoke9"]
    before=read_json(out/"input_hashes.json") if (out/"input_hashes.json").exists() else {}
    code={}
    for rel in ("*.py","adapters/*.py","eval_pipelines/*.py","reporting/*.py","scripts/*.py","scripts/*.sh","tests/*.py","configs/*.yaml"):
        for p in BASE.glob(rel): code[str(p.relative_to(BASE))]=sha(inside(p))
    provenance=dict(repo_commit=commit,reference_sha256=expected,benchmark_sha256=code,manifest_sha=manifest["sha256"],input_sha=before)
    dump(out/"code_identity.json",provenance)
    text=subprocess.check_output(["git","--no-optional-locks","-C",str(ROOT),"status","--short","--untracked-files=all","--","experiments/lfm_benchmark"],text=True)
    atomic(out/"benchmark_git_status.txt",text)
    result=dict(host=identity["host"],repo=str(ROOT),git_before=identity["commit"],git_after=commit,protected_git_equal=previous==now,
                checked_reference_files=len(expected),changed_reference_sources=changed,observed_ids=sorted({r["id"] for r in notes}),
                invalid_access_events=invalid,per_pid={str(pid):sorted({r["id"] for r in notes if r["pid"]==pid}) for pid in sorted({r["pid"] for r in notes})},
                authorized_count=len(ids),formal={"MegaDepth-1500":"NOT_RUN","ScanNet-1500":"NOT_RUN","TP14":"NOT_RUN"},
                scope="受限入口、逐对清单与访问日志、合成越界拒绝测试、代码路径 Git 状态及历史入口 SHA。目录级存在性及 Aachen 完整性为获准例外。未部署系统调用级全机追踪。",
                writes_relative_to="experiments/lfm_benchmark",submission="NOT_RUN",training="NOT_RUN",
                older_probe_inspection="仅冻结清单首对的存储契约定向检查；归档转换覆盖同一批九对。",
                benchmark_status_lines=len(text.splitlines()))
    dump(out/"scope_receipt.json",result)
    if changed or previous!=now or invalid or identity["commit"]!=commit: raise ValueError("scope verification differs; see scope_receipt.json")
    print({k:v for k,v in result.items() if k not in ("per_pid","observed_ids","scope")})

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--run-id",required=True);parser.add_argument("--initial",action="store_true")
    args=parser.parse_args();out=rundir(args.run_id)
    if args.initial:
        p=inside(out/"protected_before.txt")
        if not p.exists(): atomic(p,protected())
    else: collect(out)
