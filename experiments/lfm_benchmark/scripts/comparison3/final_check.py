"""Cross-check raw per-unit receipts and frozen match identities before publishing final comparison."""
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import mean,median
import sys
import time

B=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(B))
from common import atomic,digest,dump,read_json,sha
from fixed8_benchmark import path_from
from server_guard import require_server
require_server()
J=B/'results/comparison3_20261211_v1'
from monitor import RUNS, TARGET as SIZES

def indices(o,d,ref):
    src=o/(d+'_inputs.json')
    assert sha(src)==read_json(ref/(d+'_schedule.json'))['file_sha256']
    archive=read_json(src);bind=read_json(o/(d+'_binding.json'))
    ident=bind['infer_hash']
    assert digest(bind['inference'])==ident and digest(archive)==bind['input_digest']
    assert bind['inference']['model']['weight_sha256']==read_json(o/'request.json')['weight_sha256']
    path=path_from(o,d,bind);idx=read_json(path/'index.json')
    assert idx['infer_hash']==ident and len(idx['pairs'])==len(archive['rows'])==SIZES[d]
    assert [(e['ordinal'],e['id']) for e in idx['pairs']]==[(e['ordinal'],e['id']) for e in archive['rows']]
    paths={p['file'] for p in idx['pairs']}
    for member in paths:
        shard=path/member
        receipt=read_json(shard.with_suffix('.commit.json'))
        assert receipt['infer_hash']==ident and receipt['file_sha256']==sha(shard)
    if out_method:=read_json(o/'request.json').get('method'):
        precision=bind['inference']['precision']
        if out_method=='slim_default_amp':assert precision['amp'] and precision['dtype']=='autocast_float16'
        if out_method=='sure_release':assert precision['dtype']=='float32'
    return archive['units'],ident,dict(pairs=len(idx['pairs']),shards=len(paths),index_sha256=sha(path/'index.json'),infer_hash=ident)

def geometry(out,work,d,units,ident):
    size=840 if d=='tp' else 13
    assert len(units)==size
    counted=Counter();results={}
    for label,j in [('coarse',None),('refined_1',0),('refined',1)]:
        name=out/(d+'_'+label+'_units.csv')
        with name.open() as f:rows=list(csv.DictReader(f))
        summary=read_json(out/(d+'_'+label+'_metrics.json'))
        assert len(rows)==summary['scored_units']==size
        for row,u in zip(rows,units):
            directory=work/'df_geometry'/d/u['scene']/u.get('bag','scene')
            raw=(read_json(directory/'coarse_result.json') if j is None else read_json(directory/'refined_result.json')[j])
            assert row['scene']==u['scene'] and row['bag']==u.get('bag','') and raw['unit_digest']==digest(u)
            assert raw['infer_hash']==ident and raw['images']==int(row['images']) and raw['points3D']==int(row['points3D'])
            assert raw['registered']==int(row['registered'])
            assert row['outcome'] == raw['outcome']
            if j==1:counted[raw['pipeline_outcome']]+=1
            if d=='eth':
                for metric in ('accuracy','completeness'):
                    for t in (.01,.02,.05):
                        k=f'{metric}@{t}'
                        assert abs(100*raw['metrics'][metric][k]-float(row[k]))<1e-6
            if d=='tp':
                for t in (3,5,10):
                    assert abs(100*raw['metrics']['aucs'][f'auc@{t}']-float(row[f'auc@{t}']))<1e-6
        metrics={k:mean(float(v[k]) for v in rows) for k in summary['macro_mean_pct']}
        assert all(abs(v-summary['macro_mean_pct'][k])<1e-6 for k,v in metrics.items())
        assert sum(int(v["registered"]) for v in rows) == summary["total_registered"]
        assert sum(int(v["points3D"]) for v in rows) == summary["total_points3D"]
        assert sum(v["outcome"] == "RECONSTRUCTED" for v in rows) == summary["reconstructed_units"]
        results[label]=dict(metrics=metrics,registered=summary['total_registered'],points=summary['total_points3D'],
                            reconstructed=summary['reconstructed_units'],csv_sha256=sha(name))
    return dict(units=size,outcomes=dict(counted),stages=results)

def localize(out,work,units,ident):
    with (out/'inloc_localization_queries.csv').open() as file:rows=list(csv.DictReader(file))
    published=read_json(out/'inloc_localization_metrics.json')
    assert len(units)==len(rows)==published['queries']==356
    poses={}
    for line in (out/'inloc_poses.txt').read_text().splitlines():
        name,*values=line.split();assert name not in poses and len(values)==7
        poses[name]=list(map(float,values));assert all(math.isfinite(v) for v in poses[name])
    solved=0;inliers=[]
    for i,(u,row) in enumerate(zip(units,rows)):
        item=read_json(work/'localization/inloc/poses'/f'query_{i:04d}.json')
        assert item['infer_hash']==ident and u['query']==item['query']==row['query']
        assert item['retrieved']==len(u['names'])==40
        assert item['ordinal'] == int(row['ordinal']) == i and row['infer_hash'] == ident
        for key in ('retrieved', 'scan_correspondences', 'image_matches', 'inliers'):
            assert int(row[key]) == item[key]
        assert row['pose_source'] == item['pose_source']
        assert row['solver_success'] == str(item['solver_success'])
        solved+=int(item['solver_success']);inliers.append(item['inliers'])
        if item['pose_qwxyz_txyz'] is not None:
            assert all(abs(a-b)<1e-9 for a,b in zip(poses[Path(item['query']).name],item['pose_qwxyz_txyz']))
    assert solved==published['pnp'] and len(poses)==356-published['no_pose'] and published['external_submission'] is False
    return dict(queries=356,pnp=solved,no_pose=published['no_pose'],median_inliers=median(inliers),
                poses_sha256=sha(out/'inloc_poses.txt'),benchmark_recall=None)

def audit(model,d):
    out=B/'results'/RUNS[model];work=B/'work'/RUNS[model];ref=B/'results'/RUNS['fixed8']
    u,h,cache=indices(out,d,ref)
    result=localize(out,work,u,h) if d=='inloc' else geometry(out,work,d,u,h)
    return dict(cache=cache,**result)

def shown_percentage(value):
    if 0 < abs(value) < 0.01:
        return f"{value:.6f}".rstrip("0").rstrip(".")
    return f"{value:.2f}"

def triplet(m,prefix,thresholds):
    return ' / '.join(shown_percentage(m[prefix+str(t)]) for t in thresholds)

def publish():
    results={m:{d:audit(m,d) for d in SIZES} for m in RUNS}
    for d in SIZES:assert len({v[d]['cache']['infer_hash'] for v in results.values()})==3
    dump(J/'cross_check.json',results)
    lines=['# SURE、SLiM 和 fixed8 正式评测','',
        '三个模型使用相同的图对、几何后端和评价分母。匹配、重建和定位的回执已逐项核对。','',
        '## Texture-Poor SfM','',
        '每列百分比依次为 AUC@3°、5°、10°，按 840 个图包等权平均。无粗模型的图包计零，两轮成功数按真实的神经前向和几何更新统计。','',
        '| 模型 | 粗重建 | 第一轮精修 | 第二轮精修 | 两轮成功 / 840 | 无粗模型 | 末轮注册相机 / 9,800 |','|---|---:|---:|---:|---:|---:|---:|']
    for m,t in results.items():
        stages=t['tp']['stages'];cells=[triplet(stages[s]['metrics'],'auc@',(3,5,10)) for s in ('coarse','refined_1','refined')]
        lines.append(f"| {m} | "+' | '.join(cells)+f" | {t['tp']['outcomes'].get('TWO_ROUNDS',0)} / 840 | {t['tp']['outcomes'].get('NO_COARSE_MODEL',0)} | {stages['refined']['registered']} / 9,800 |")
    lines+=['','## ETH3D','',
        '在 13 个已知相机位姿的场景上做稀疏三角化，按场景平均。每格阈值为 1、2、5 cm，单位为百分比。','',
        '| 模型 | 粗点云准确率 | 粗点云完整率 | 两轮精修准确率 | 两轮精修完整率 |','|---|---:|---:|---:|---:|']
    for m,t in results.items():
        stages=t['eth']['stages']; cells=[triplet(stages[s]['metrics'],k+'@',(.01,.02,.05)) for s in ('coarse','refined') for k in ('accuracy','completeness')]
        lines.append(f'| {m} | '+' | '.join(cells)+' |')
    lines+=['','## InLoc','','每张查询使用公开 NetVLAD top-40 建立 2D–3D 对应，在本地用 hloc 的 PnP RANSAC 求相机位姿。官方距离与角度阈值召回率需要隐藏真值。','',
        '| 模型 | 已处理查询 | PnP 成功 | 无位姿 | 内点数中位数（含失败） | 位姿文件 |','|---|---:|---:|---:|---:|---|']
    for m,t in results.items():
        v=t['inloc'];lines.append(f"| {m} | 356 | {v['pnp']} | {v['no_pose']} | {v['median_inliers']:g} | [预测位姿](../{RUNS[m]}/inloc_poses.txt) |")
    lines += ['', '本轮没有向外部提交查询位姿。三个模型使用相同的公开 kapture 扫描变换。来源标记的 DUC1/075 配准问题涉及 33 个已冻结图对和 15 张查询。[配准记录](../latest7_20261210T072524Z_311135/inloc_alignment_recovery.json)']
    lines+=['','## 模型与评测设置','',
        '- SURE 使用发布的 SURE.ckpt 和 1152 RGB outdoor 配置，保留作者的双向匹配与不确定性筛选。 [作者源码](https://github.com/LSC-ALAN/SURE/tree/f702f618ebcf1b13c7c4344e91e56d2131ffc197)',
        '- SLiM 使用作者发布的 megadepth_19epochs.ckpt，1184 灰度 outdoor_test 配置开启 FP16 自动混合精度与 4 次细化。先前的 FP32 诊断分片单独保存在 slim3_20261211_v1。 [作者源码](https://github.com/Band-127/SLiM/tree/8b34762c836e80f142d013d7e83e63d05efca1e3)',
        '- 自训练模型使用 CCS-SLiM v3 fixed8 R1216 第 8,000 步，1200 有效长边。该开发权重按指定名称单独记分，训练记录为 NO_GO，项目最终 Ours 尚未冻结。三种模型共享原图像素坐标、Texture-Poor 的 4 px 网格、ETH3D 的 8 px 网格以及相同的 DF-SfM 多视图权重。','',
        '逐图包、逐场景及逐查询结果、权重身份和缓存索引均可追溯到各运行目录。 [逐项核验](cross_check.json)']
    lines+=['','[三个数据集的详细测试方法](METHODS.md)']
    atomic(J/'FINAL_COMPARISON.md','\n'.join(lines)+'\n')

if __name__=='__main__':
    if '--probe' in sys.argv:
        for domain in ('tp','inloc'):
            v=audit('fixed8',domain);print(domain,v['cache']['pairs'],v.get('units',v.get('queries')))
    else:
        while not (J/'status.json').is_file() or read_json(J/'status.json')['status']!='complete':time.sleep(30)
        publish()
