"""Produce standalone HTML and Markdown with the actual result ledger."""
import base64
import csv
from collections import Counter,defaultdict
from html import escape
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from archive import BASE,check,compact,read,write
from summaries import geo_rows,geometry,summarize
from verify import verify

TITLE="RRU-2 匹配可靠度排序与 PROSAC 位姿探针"
HTML="PROSAC_CEILING_REPORT.html"
MD="PROSAC_CEILING_REPORT.md"


def csvfile(path,rows,default):
    keys=list(dict.fromkeys([*default,*(k for row in rows for k in row)]))
    with path.open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:compact(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def plain(v):
    if v is None:return "—"
    if isinstance(v,(list,dict)):return compact(v)
    return str(v)


def num(v,n=3):
    return "—" if v is None else f"{v:.{n}f}"


class Document:
    def __init__(self,root):
        self.h=(root/HTML).open("w",encoding="utf8",newline="\n")
        self.m=(root/MD).open("w",encoding="utf8",newline="\n")
        self.slots={}
        self.h.write("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'"><title>RRU-2 PROSAC 探针</title>
<style>body{font:16px/1.55 system-ui,sans-serif;color:#152b36;margin:2rem auto;max-width:1280px;padding:0 1rem}h1,h2{color:#124659}h2{margin-top:2.3rem;border-bottom:2px solid #c8d9dd}h3{margin-top:1.6rem}.scroll{overflow:auto;max-height:66vh}table{border-collapse:collapse;font-size:.88rem}th,td{border:1px solid #b7c9d0;padding:.3rem .6rem;text-align:left;white-space:nowrap}th{background:#eef4f5;position:sticky;top:0}pre{white-space:pre-wrap;overflow-wrap:anywhere}label,button,select{margin:.35rem}button,select{font:inherit}details{margin:.6rem 0}</style></head><body>\n""")
    def heading(self,n,text):
        self.m.write("\n"+"#"*n+" "+text+"\n\n");self.h.write(f"<h{n}>{escape(text)}</h{n}>\n")
    def para(self,text):
        self.m.write(text+"\n\n");self.h.write("<p>"+escape(text)+"</p>\n")
    def table(self,fields,rows,labels=None):
        names=labels or fields
        md=lambda x:plain(x).replace("|","\\|").replace("\n"," ")
        self.m.write("| "+" | ".join(map(md,names))+" |\n| "+" | ".join("---" for _ in names)+" |\n")
        self.h.write('<div class="scroll"><table><thead><tr>'+''.join("<th>"+escape(str(v))+"</th>" for v in names)+'</tr></thead><tbody>\n')
        for row in rows:
            vals=[row.get(f) for f in fields]
            self.m.write("| "+" | ".join(md(v) for v in vals)+" |\n")
            self.h.write("<tr>"+''.join("<td>"+escape(plain(v))+"</td>" for v in vals)+"</tr>\n")
        self.h.write("</tbody></table></div>\n");self.m.write("\n")
    def slot(self,key):
        offsets=[]
        for f in (self.h,self.m):
            if f==self.h:f.write("<p>")
            f.flush();offsets.append((f.name,f.tell()))
            f.write(" "*1800)
            f.write("</p>\n" if f==self.h else "\n\n")
        self.slots[key]=offsets
    def fill(self,key,value):
        for target,at in self.slots[key]:
            txt=(escape(value) if target.endswith(".html") else value).encode()
            check(len(txt)<=1800,"metadata field length")
            with open(target,"r+b") as f:
                f.seek(at);f.write(txt.ljust(1800,b" "))


def finish(root,proto,items,rows,cache,cohorts):
    from probe import get_block
    t0=time.monotonic()
    stats=summarize(proto,rows);acc=defaultdict(Counter);fixed=set(proto["fixed_93"]); live=Counter()
    for item in items:
        block=get_block(root/"payloads"/(item["block"]+".gz"))
        geometry(block,acc,fixed);live[block["data"]["live_id_status"]]+=1
    geo=geo_rows(acc)
    exports=[dict(kind=k,**r) for k,items2 in {**stats,"geometry":geo}.items() for r in items2]
    csvfile(root/"prosac_ceiling.csv",exports,["kind","model","dataset","scene","method"])
    csvfile(root/"pair_results.csv",rows,["dataset","scene","pair_id","direction","model","method"])
    d=Document(root);mode=proto["mode"];scope=f"{len(items)}/{len(proto['plan'])} 个模型×图像对已执行；{len(rows)} 条方法记录"
    d.heading(1,TITLE)
    d.heading(2,"1　运行范围与结论")
    d.para(f"{mode} · {proto['run_id']} · {proto['host']} · OpenCV {proto['opencv']} · 低优先级 CPU worker {proto['workers']} · {scope}。")
    d.slot("timing")
    for model,m in proto["weights"].items():
        d.para(f"{model}，K={m['K']}，RRU={m['rru']}，R{m['side']}。权重 SHA-256 {m['weight_sha256']}。匹配归档身份 {m['eval_identity']}。")
    d.para("开发子集观察。" if mode=="quick" else "完整 Dev 方案，实际覆盖以下表为准。")
    d.para(f"停止原因 {proto['stop']}。求解预算 {proto['budget_s']} 秒。" if proto["budget_s"] is not None else f"停止原因 {proto['stop']}。")
    d.para("各场景覆盖。started 包括部分执行，common 要求 A/B/C/D 四组均已执行，求解失败仍计入执行。")
    d.table(["model","dataset","scene","planned","started","common","unrun","partial","failed_A","failed_B","failed_C","failed_D"],stats["coverage"])
    aa=[r for r in rows if r["method"]=="A"];bad=[r for r in aa if not r["replay_ok"]]
    d.para(f"原生基线重放 {len(aa)-len(bad)}/{len(aa)} 对状态及角度符合归档，绝对容差 1e-7°。")
    if bad:d.para("首个分歧 "+compact(bad[0]))
    for model,m in proto["weights"].items():
        rr=[r for r in stats["deltas"] if r["model"]==model and r["scene"]=="ALL"]
        for tag,meaning in (("C-A","部署可用的现有分数加 PROSAC"),("C-B","固定 PROSAC 后现有分数相对预登记随机顺序"),("D-C","GT 极线排序的额外诊断变化")):
            vv=[f"{r['dataset'].upper()} {num(r['auc@10'])} 分（{r['n']} 对）" for r in rr if r["comparison"]==tag]
            d.para(f"{model} {tag}，{meaning}。AUC@10 变化为 "+ "，".join(vv)+"。")
        x=next(r for r in rr if r["comparison"]=="D-C" and r["dataset"]=="tp")
        d.para(f"下一步依据为 TP 的 D−C {num(x['auc@10'])} 分、{x['n']} 对。"+
            ("样本上的 GT 排序提示可进一步验证排序信号。 " if (x["auc@10"] or 0)>0 else "当前 TP 对照没有显示正向 GT 排序增益。 ")+
            ("先用完整 Dev 的多组置换检验场景稳定性，再决定是否提取真实 RRU 特征。 " if mode=="quick" else "应依据逐场景一致性和随机置换波动决定是否采集真实 RRU 特征。 ")+
            "现有数据没有测量可靠度头的收益。")
    if not aa:d.para("预算内没有完成原生重放，所有实测分数均缺失。")
    if mode=="quick":
        d.para("完整 Dev 手动命令（在服务器项目根目录执行）")
        d.para("bash experiments/ccs_slim_v3_prosac_probe/scripts/run_prosac_probe.sh --mode full --models P4_K8 --workers 1")
    d.heading(2,"2　主结果与逐场景结果")
    d.para(f"{scope}。每场景先计算 AUC@5/10/20，再等权；范围 0–100，失败按无穷误差保留分母。ALL 为有样本场景的等权结果。主表按四组共同集合，差值按每一对照两端共同集合。每行 n 给出实际覆盖。")
    d.para("历史完整 Dev 参考（MD 256，TP 300）。"+ "；".join(f"{m} MD@10 {num(v['complete_dev']['md'])}、TP@10 {num(v['complete_dev']['tp'])}" for m,v in proto["weights"].items())+"。历史值只作背景。")
    d.para("A 原生经典重放，B 随机顺序对照，C 现有分数部署候选，D GT 诊断。失败数指无有效位姿；跨过 10° 门限单独计数。以下耗时是实际调用累计秒数，缓存命中保留原测量并在逐对表标出。")
    fields=["model","dataset","scene","method","n","auc@5","auc@10","auc@20","failed","sort_s","solve_s","total_s"]
    fmt=lambda r:{k:(num(v,4) if isinstance(v,float) else v) for k,v in r.items()}
    d.table(fields,[fmt(r) for r in stats["main"] if r["scene"]=="ALL"])
    d.heading(3,f"逐场景实测（{scope}）")
    d.table(fields,[fmt(r) for r in stats["main"] if r["scene"]!="ALL"])
    d.heading(3,f"配对差值（{scope}）")
    d.table(["model","dataset","scene","comparison","n","auc@5","auc@10","auc@20"],[fmt(r) for r in stats["deltas"]])
    d.para("D−C 和带噪 GT 只用于诊断，不能解释为预测头的可达收益或严格天花板。")
    if mode=="full":
        d.heading(3,"假设排序相关性为 0.70 的敏感性实验")
        d.para("每对五个固定噪声种子。目标与实际 ρ、并列数、不可计算原因见下方完整逐对表。MAGSAC 独立列示。C 和 D 的 100%、75%、50% 使用同一排序的前缀。")
    d.heading(2,"3　1029 与匹配空间覆盖")
    d.para(f"{scope}。旋转及平移方向误差均 ≤10° 记为成功。救回和丢失逐 ID 与 A 配对。all_100 与旧 P4 双超固定 93 对分别统计，n 为本次实际交集。")
    d.table(["model","cohort","method","n","success","rescued","rescued_ids","lost","lost_ids"],stats["migration"])
    d.para("极线合格条件为原图平方 Sampson ≤1 px²。q0/cells0、q1/cells1 为合格点占据的 32 px 网格数 / 可用格数，按两端分别汇总。occupied 为所有送入点的覆盖格数。top50/top100 使用实际可用点数，未追加点。")
    show=[]
    for r in geo:
        h=dict(r)
        for i in (0,1): h[f"比例{i}"]=num(r[f"q{i}"]/r[f"cells{i}"],5) if r[f"cells{i}"] else None
        show.append(h)
    d.table(["model","cohort","method","prefix","pairs","matches","qualified","q0","cells0","比例0","q1","cells1","比例1","occupied0","occupied1"],show)
    d.para("全匹配保留时，排列只改变高排名点的分布。MD/TP 的 all 行同时给出硬截断对空间覆盖的影响。")
    d.heading(2,"4　逐对求解原始记录")
    d.para(f"{scope}。角度单位 °，耗时单位秒。缺失掩码或失败角度显示为 —。A 的归档角度和逐项偏差在同一行。")
    allfields=list(dict.fromkeys([*["dataset","scene","pair_id","direction","model","method","solver","ordering","seed","retain","raw_n","sent_n","estimate_inliers","inliers","rotation_deg","translation_deg","pose_deg","status","reason"],*(k for r in rows for k in r)]))
    d.table(allfields,rows)
    d.heading(2,"5　逐匹配原始输入和实际排序")
    d.para("在同 run 的 PROSAC_CEILING_REPORT.html 选择模型、数据集、场景、图像对和方法。每页 50 点。导出按钮保存所选对的全部无损二进制数组（dtype、shape、base64）、实际保留索引、估计与恢复掩码、内参和 GT。只需此 HTML 和支持 DecompressionStream 的现代浏览器。")
    d.para(proto["coordinates"]+" "+proto["mask_alignment"]+" "+proto["score_source"])
    d.para("原生索引是归档 p/q/score 的原始行号，保留重复匹配。预过滤 live 索引按归档哈希可核验的情况分别记录。"+compact(dict(live)))
    d.para(proto["feature_status"]+"。归档仅提供最终匹配与细匹配分数。"+proto["epe_status"])
    d.h.write(''.join('<label>'+lab+' <select id="sel_'+k+'"></select></label>' for k,lab in [("model","模型"),("dataset","数据集"),("scene","场景"),("pair_id","图像对")]))
    d.h.write('<label>顺序 <select id="method"></select></label><button id="export">导出整对 JSON</button><details><summary>相机、GT 与来源</summary><pre id="pairmeta"></pre></details><details><summary>当前方法记录</summary><pre id="methodmeta"></pre></details><button id="prev">上一页</button><span id="range"></span><button id="next">下一页</button><div class="scroll"><table><thead><tr>')
    d.h.write(''.join('<th>'+x+'</th>' for x in "排名 原生索引 过滤前索引 x0 y0 x1 y1 缓存分数 Sampson² 有效Sampson 极线合格 双端原图有效 带噪预测误差 有效预测 估计掩码 recoverPose掩码".split())+'</tr></thead><tbody id="points"></tbody></table></div>\n')
    d.heading(2,"6　协议与报告回读自检")
    d.para(proto["sampling"]+" · "+proto["rng"]+" · maxIters 1000，confidence 0.99999。"+proto["threshold_normalized"]+"。")
    d.para(proto["random_rule"]+"。"+proto["sampson"]+"。"+proto["write_isolation"]+"。")
    d.slot("verification")
    cfg=dict(protocol=proto,items=items,statistics=stats)
    d.h.write('<script id="experiment" type="application/json">'+compact(cfg).replace("<","\\u003c")+'</script>\n')
    for it in items:
        ident=it["block"];encoded=base64.b64encode((root/"payloads"/(ident+".gz")).read_bytes()).decode()
        d.h.write(f'<script id="{ident}" type="application/octet-stream">{encoded}</script>\n')
    d.h.write("<script>\n"+(BASE/"viewer.js").read_text()+"\n</script></body></html>\n")
    d.h.close();d.m.close()
    pack=time.monotonic()-t0
    t1=time.monotonic()
    verdict=verify(root/HTML,cache,cohorts,rows)
    from standalone import verify_html_alone
    with tempfile.TemporaryDirectory(dir=root) as isolated:
        detached=Path(isolated)/HTML
        shutil.copyfile(root/HTML,detached)
        offline=verify_html_alone(detached)
    verdict["detached_html_only"]=offline
    browser=browser_test(root)
    verdict["browser"]=browser
    msg=(f"回读自检 PASS。核验 {verdict['pairs']} 对、{verdict['raw_matches']} 条原生匹配、{verdict['method_rows']} 条方法记录、{verdict['mask_arrays']} 个掩码。"
        f"坐标/分数 dtype、形状、原生顺序、有序输入哈希、失败数、1029 救回/丢失 ID 均一致。"
        f"从 HTML 角度独立积分与主表/差值最大差 {verdict['max_auc_delta']:.3g} 分。仅复制 HTML 至空目录，独立复算 AUC、失败与迁移均通过。外部资源引用 0。浏览器验证 {browser}。")
    d.fill("verification",msg)
    second=verify(root/HTML,cache,cohorts,rows)
    check(all(verdict[k]==v for k,v in second.items()),"final-published HTML readback")
    verify_s=time.monotonic()-t1
    boot=int(os.environ.get("PROSAC_SCRIPT_START_NS",time.time_ns()))/1e9
    total=time.time()-boot
    steps=proto["implementation_tests"]
    timing=(f"探针求解阶段墙钟 {proto['solve_wall_s']:.3f} s，方法内排序 {sum(x['sort_s'] for x in rows):.3f} s、求解 {sum(x['solve_s'] for x in rows):.3f} s；"
        f"报告打包 {pack:.3f} s，两次 HTML 回读及浏览器检查 {verify_s:.3f} s，脚本启动至核验完成并发布报告 {total:.3f} s。"
        f"实现与服务器归档核对 {steps.get('implementation_s','—')} s，CPU 单测 {steps.get('pytest_s','—')} s。")
    d.fill("timing",timing)
    for target,at in d.slots["timing"]:
        with open(target,"rb") as f:f.seek(at);check("脚本启动".encode() in f.read(1800),"final timing readback")
    proto.update(pack_s=pack,verify_s=verify_s,script_to_report_s=total)
    write(root/"protocol.json",proto);write(root/"verification.json",verdict)
    write(root/"summary.json",dict(statistics=stats,geometry=geo,pre_filter_ids=dict(live),timing=timing))


def browser_test(root):
    names=["chromium","chromium-browser","google-chrome","chrome-headless-shell","headless_shell"]
    exe=next((shutil.which(x) for x in names if shutil.which(x)),None)
    if not exe:
        return "未执行；未发现已安装的无头 Chromium，服务器浏览器/自动化工具预检亦为空"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        env=dict(os.environ,XDG_CONFIG_HOME=tmp,XDG_CACHE_HOME=tmp)
        cmd=[exe,"--headless","--disable-gpu","--disable-dev-shm-usage","--disable-background-networking","--no-first-run",
            "--host-resolver-rules=MAP * ~NOTFOUND","--user-data-dir="+tmp,"--dump-dom","--virtual-time-budget=30000",(root/HTML).as_uri()+"#selftest"]
        result=subprocess.run(cmd,capture_output=True,env=env,timeout=70)
        check(result.returncode==0 and b'data-probe-browser="PASS"' in result.stdout,"offline browser selection/pagination")
        return "PASS；离线选对与翻页"
