from collections import Counter,defaultdict
import statistics as st
from md_raw import header,table_row,require

MAIN=("A","B","C","D")
NAME={"A":"原生顺序＋经典 RANSAC","B":"预登记随机顺序＋PROSAC","C":"缓存分数降序＋PROSAC","D":"GT 极线误差升序＋PROSAC（诊断）"}


def f3(x):
    return f"{x:.3f}"


def triple(r):
    return " / ".join(f3(r["auc@"+str(t)]) for t in (5,10,20))


def display_table(f,heads,values):
    header(f,heads)
    for row in values:table_row(f,row)
    f.write("\n")


def generate(path,proto,z,verification,rows,check_result):
    stats=z["statistics"]
    main={(r["dataset"],r["scene"],r["method"]):r for r in stats["main"]}
    diff={(r["dataset"],r["scene"],r["comparison"]):r for r in stats["deltas"]}
    def metric(dom,m,scene="ALL"):return main[(dom,scene,m)]
    def delta(dom,tag):return diff[(dom,"ALL",tag)]["auc@10"]
    geo={(r["cohort"],r["method"],r["prefix"]):r for r in z["geometry"]}
    rr=[r for r in rows if r["method"]=="A"]
    passed=sum(r["replay_ok"] for r in rr);n=len(rr)
    max_r=max(abs(r["delta_rotation"]) for r in rr if r["delta_rotation"] is not None)
    max_t=max(abs(r["delta_translation"]) for r in rr if r["delta_translation"] is not None)
    weight=proto["weights"]["P4_K8"];lookup={r["method"]:r for r in verification["example"]}
    feature=proto["feature_status"]
    with path.open("w",encoding="utf8",newline="\n") as f:
        f.write("# P4_K8 匹配可靠度排序与 PROSAC · 完整开发集总结\n\n")
        f.write(f"**结论。** 在相同匹配点上，用缓存分数排序并切换到 PROSAC，MegaDepth 的 AUC@10 从 {f3(metric('md','A')['auc@10'])} 降至 {f3(metric('md','C')['auc@10'])}，Texture-Poor 从 {f3(metric('tp','A')['auc@10'])} 降至 {f3(metric('tp','C')['auc@10'])}。"
            "以位姿 AUC@10 为部署指标，建议保留原生经典 RANSAC。当前分数加 PROSAC 的优势是 CPU 求解更快。\n\n")
        f.write(f"本次分析来自服务器 `{proto['host']}` 的 `{proto['run_id']}`。冻结 P4_v2 权重，K=8、RRU-2、R1216。MD 覆盖 8 个场景 × 32 对，TP 覆盖 3 个场景 × 100 对。556 对各运行 18 项方法，合计 {len(rows):,} 条实际方法记录和 {verification['raw_matches']:,} 条原生匹配。开发集结果按场景等权，AUC 为 0–100 分。\n\n")
        f.write("## 现有分数的部署价值\n\n")
        display_table(f,["组别","方法","MD AUC@5 / 10 / 20","TP AUC@5 / 10 / 20","无有效位姿（MD / TP）","MD / TP 平均排序＋求解（ms/对）"],
            [(m,NAME[m],triple(metric("md",m)),triple(metric("tp",m)),
                f"{metric('md',m)['failed']} / {metric('tp',m)['failed']}",
                " / ".join(f"{1e3*metric(dom,m)['total_s']/metric(dom,m)['n']:.2f}" for dom in ("md","tp"))) for m in MAIN])
        display_table(f,["同一批配对的 AUC@10 差值","MD，256 对","TP，300 对"],
            [(label,f"{delta('md',tag):+.3f}",f"{delta('tp',tag):+.3f}") for tag,label in [
                ("C-A","C−A，缓存分数加 PROSAC 的总变化"),("C-B","C−B，同一 PROSAC，分数对第一个随机排列"),
                ("C-mean(B permutations)","C−五个预登记随机排列的平均值"),("D-C","D−C，GT 几何排序的额外变化，仅诊断")]])
        f.write(f"基线按 pair ID、方向、求解状态和两项原始角度回放，{passed}/{n} 对复现。旋转与平移方向误差的最大绝对偏差分别为 {max_r:g}° 和 {max_t:g}°。"
            "求解失败保留在 AUC 分母中，误差按无穷处理。能返回位姿也可能超过 10° 成功门限。\n\n")
        f.write("## 低纹理场景与 1029\n\n")
        display_table(f,["TP 场景","图像对","A@10","B@10","C@10","D@10","C−A"],[(scene,metric("tp","A",scene)["n"],
            *(f3(metric("tp",m,scene)["auc@10"]) for m in MAIN),f"{diff['tp',scene,'C-A']['auc@10']:+.3f}") for scene in ("1012","1026","1029")])
        f.write("旋转与平移方向误差均 ≤10° 算成功。下表按同一图像对对照 A，括号内给出对应 pair ID。\n\n")
        display_table(f,["1029 范围","方法","成功 / 对数","救回（ID）","丢失（ID）"],[
            ("全部 100 对" if r["cohort"]=="all_100" else "旧 P4 双超固定 93 对",r["method"],f"{r['success']} / {r['n']}",
             f"{r['rescued']}"+("（"+"、".join(r["rescued_ids"])+"）" if r["rescued_ids"] else ""),
             f"{r['lost']}"+("（"+"、".join(r["lost_ids"])+"）" if r["lost_ids"] else ""))
            for r in stats["migration"] if r["method"] in MAIN])
        f.write("固定 93 对上的匹配几何如下。合格条件是原图平方 Sampson 误差 ≤1 px²，覆盖率按各端已占据的 32 px 网格数除以全部网格数计算。\n\n")
        def geometry_row(m,prefix):
            g=geo["1029_fixed93",m,prefix]
            return m,prefix,f"{g['qualified']:,} / {g['matches']:,}",*(f"{g['q'+str(i)]:,}/{g['cells'+str(i)]:,}（{100*g['q'+str(i)]/g['cells'+str(i)]:.2f}%）" for i in (0,1))
        display_table(f,["组别","排名范围","合格匹配 / 实际匹配","图像 0 合格点覆盖","图像 1 合格点覆盖"],[geometry_row(m,k) for m in ("C","D") for k in ("all","top50","top100")])
        f.write("## 截断、替代求解器与假设排序相关性为 0.70 的敏感性实验\n\n")
        display_table(f,["方法","MD AUC@10","TP AUC@10","TP 全部送入点覆盖（图像 0 / 图像 1）"],
            [(label,f3(metric("md",m)["auc@10"]),f3(metric("tp",m)["auc@10"]),
              " / ".join(f"{100*geo['tp_all',m,'all']['occupied'+str(i)]/geo['tp_all',m,'all']['cells'+str(i)]:.2f}%" for i in (0,1))) for m,label in [
                ("C","分数排序，保留 100%"),("C_75","同一排序，保留 75%"),("C_50","同一排序，保留 50%"),("MAGSAC_C","相同分数顺序，MAGSAC 对照")]])
        noisy=[r for r in rows if r["ordering"]=="noisy_oracle_rho07"];rh=[r["rho"] for r in noisy if r["rho"] is not None]
        f.write(f"五个固定噪声种子合计 {len(noisy):,} 项，{len(rh):,} 项得到有效 Spearman ρ，中位数 {st.median(rh):.8f}，范围 {min(rh):.8f} 至 {max(rh):.8f}。"
            "以下为五次各自完成的 AUC@10 的平均与范围。\n\n")
        display_table(f,["排序","MD 均值（范围）","TP 均值（范围）"],[
            (label,*[f"{st.mean(a):.3f}（{min(a):.3f}–{max(a):.3f}）" for a in [[metric(dom,m)["auc@10"] for m in names] for dom in ("md","tp")]])
            for label,names in [("随机排列",["B","B_p1","B_p2","B_p3","B_p4"]),
            ("带噪 GT 几何排序",[s["name"] for s in proto["methods"] if s["ordering"]=="noisy_oracle_rho07"])]])
        f.write(f"**是否值得验证真实 RRU 特征。** GT 排序相对当前分数在 MD 和 TP 分别提高 {delta('md','D-C'):.3f} 分和 {delta('tp','D-C'):.3f} 分。"
            "这一结果支持做小规模的真实特征验证。建议在相同匹配和 PROSAC 上，将学习到的排序与原生方案、当前分数以及多次随机排序作配对对照。"
            f"归档状态为 `{feature}`。GT 与带噪 GT 的成绩只用于诊断，本次没有实测预测头收益。\n\n")
        f.write("## 一对原始结果\n\n")
        example=lookup["A"]["pair_id"]
        f.write(f"按预登记顺序选出的首个四组均完成的 1029 图像对为 `{example}`。\n\n")
        display_table(f,["方法","送入匹配数","估计 / 恢复后内点","旋转误差 °","平移方向误差 °","求解耗时 ms"],[
            (m,r["sent_n"],f"{r['estimate_inliers']} / {r['inliers']}",f"{r['rotation_deg']:.5f}",f"{r['translation_deg']:.5f}",f"{1000*r['solve_s']:.3f}") for m,r in lookup.items()])
        f.write("## 协议、回读核验与数据入口\n\n")
        f.write(f"OpenCV {proto['opencv']}，一个低优先级 CPU worker。原图阈值 0.5 px，置信度 0.99999，迭代上限 1000。每次调用前设置全局 seed 66，USAC 预设重载没有单独暴露内部随机状态。模型权重 SHA-256 为 `{weight['weight_sha256']}`。\n\n")
        f.write(f"全量求解阶段 {proto['solve_wall_s']:.3f} 秒，从启动脚本到原报告落盘 {proto['script_to_report_s']:.3f} 秒。共 {verification['failed_rows']} 条方法记录未返回有效位姿，所有失败及原因都保留。"
            f"Markdown 分卷回读核验了 {check_result['pairs']:,} 对、{check_result['matches']:,} 条匹配、{check_result['rows']:,} 行求解记录和 {check_result['masks']:,} 个已返回的掩码。"
            f"排序与输入哈希逐行一致；从 Markdown 原始角度复算 AUC 和配对差值，最大偏差 {check_result['maxdiff']:.3g} 分（容差 {proto['auc_atol']:.1g}）。\n\n".replace("；","。"))
        live=z["pre_filter_ids"]
        known=sum(v for k,v in live.items() if "hash only" not in k)
        f.write(f"所有 556 对都保留归档原生行号及实际排列。{known} 对的过滤前索引经历史哈希核实，其余 {556-known} 对保留可用的哈希。"
            "原始表保留完整数值，本总结的 AUC 四舍五入至三位小数。[逐对原始数据和所有匹配分卷](RAW_DATA.md)\n")
