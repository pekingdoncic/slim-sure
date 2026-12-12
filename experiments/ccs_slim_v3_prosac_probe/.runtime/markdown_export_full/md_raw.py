"""Human-readable, round-trip checked Markdown for one pair's exact solver inputs."""
import base64
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

POINT_COLS=[
    ("native_index","native_index",None),("pre_filter_live","pre_filter_live",None),
    ("x0","p",0),("y0","p",1),("x1","q",0),("y1","q",1),("score","score",None),
    ("sampson_px2","sampson_px2",None),("sampson_valid","sampson_valid",None),
    ("epi_pass","epi_pass",None),("original_domain_valid","original_domain_valid",None),
]


def require(ok,reason):
    if not ok:raise ValueError(reason)


def js(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def packed_array(obj):
    a=np.frombuffer(base64.b64decode(obj["b64"],validate=True),dtype=obj["dtype"])
    return a.reshape(obj["shape"])


def descriptor(a):
    return dict(dtype=a.dtype.str,shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())


def confirm(a,expected,context):
    require(descriptor(a)==expected,context+" dtype/shape/bytes")


def fingerprint(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype,a.shape)).encode()+a.tobytes()).hexdigest()


def input_sha(*arr):
    return hashlib.sha256(js([fingerprint(a) for a in arr]).encode()).hexdigest()


def fence(f,tag,text):
    f.write("openingtag\n".replace("openingtag","```"+tag)+text+"\n```\n\n")


def cell(v):
    if v is None or v=="":return "—"
    return str(v).replace("\\","\\\\").replace("|","\\|").replace("\r","").replace("\n","<br>")


def header(f,names):
    f.write("| "+" | ".join(names)+" |\n| "+" | ".join("---" for _ in names)+" |\n")


def table_row(f,values):
    f.write("| "+" | ".join(cell(v) for v in values)+" |\n")


def nums(a):
    if a.dtype.kind!="f" or np.isfinite(a).all():return a.tolist()
    return [float(v) if np.isfinite(v) else "bits="+v.tobytes().hex() for v in a]


def fromnums(seq,dtype):
    if np.dtype(dtype).kind=="f":
        seq=[np.frombuffer(bytes.fromhex(x[5:]),dtype=dtype)[0] if isinstance(x,str) else x for x in seq]
    return np.asarray(seq,dtype=dtype)


def render_pair(path,block,back):
    data=block["data"]; uid=data["pair_id"]
    raw={k:packed_array(v) for k,v in block["raw"].items()}
    columns=[(c,k,j) for c,k,j in POINT_COLS if k in raw]
    require({k for c,k,j in columns}==set(raw),"unexpected native array")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",encoding="utf8",newline="\n") as f:
        f.write(f"# {data['model']} · {data['dataset'].upper()} · {data['scene']} · {uid}\n\n[返回原始数据索引]({back})\n\n")
        f.write(f"方向 {data['direction']}，原生匹配 {len(raw['p']):,} 条，方法记录 {len(block['methods'])} 条。原图坐标和误差按可还原原始浮点数的精度输出。原生索引从 0 开始，重复点保留。\n\n")
        f.write("## 相机、GT 与归档身份\n\n`K0`、`K1` 为原图内参，`T_0to1` 将相机 0 坐标变换到相机 1，`wh` 为两端的宽和高。`pre_filter_live` 仅在历史哈希能够核实时提供。\n\n")
        fence(f,"json",js(data))
        f.write("## 逐匹配原始数值\n\n以下为制表符分列的全部匹配。`score` 是细匹配相似度的行、列 softmax 乘积。`sampson_px2` 为原图平方 Sampson 误差，`epi_pass` 标记 ≤1 px² 的合格点，布尔值以 0/1 表示。坐标、分数和原生索引的类型与形状记录如下。\n\n")
        fence(f,"json",js({"raw":{k:descriptor(a) for k,a in raw.items()},"columns":[c for c,k,j in columns]}))
        f.write("```tsv\n"+"\t".join(c for c,k,j in columns)+"\n")
        vals=[raw[k] if j is None else raw[k][:,j] for c,k,j in columns]
        fmts=["%.17g" if v.dtype.kind=="f" else "%d" for v in vals]
        if len(raw["p"]):np.savetxt(f,np.column_stack(vals),fmt=fmts,delimiter="\t")
        f.write("```\n\n## 逐方法求解记录与实际输入\n\n")
        f.write("每个方法先给出完整求解账本和数组定义。随后每行给出一个数组的起始偏移和连续值。`indices[j]` 是求解器第 j 个输入对应的原生行号，`estimate_mask[j]` 与 `recover_mask[j]` 分属本质矩阵估计和位姿恢复阶段。`predicted_error` 和 `prediction_valid` 按原生索引读取。`null` 表示该阶段没有返回数组。\n\n")
        for entry in block["methods"]:
            row=entry["row"]; f.write("### "+row["method"]+"\n\n")
            arrays={k:(packed_array(v) if v is not None else None) for k,v in entry.items() if k!="row"}
            fence(f,"json",js(dict(row=row,arrays={k:descriptor(a) if a is not None else None for k,a in arrays.items()})))
            f.write("```jsonl\n")
            for name,a in arrays.items():
                if a is None:continue
                require(a.ndim==1,"expected aligned 1-D method array")
                for start in range(0,len(a),128):
                    f.write(js({"array":name,"offset":start,"values":nums(a[start:start+128])})+"\n")
            f.write("```\n\n")


def iter_fences(path):
    tag=None; body=[]
    with path.open(encoding="utf8") as f:
        for line in f:
            if tag is not None:
                if line.rstrip("\n")=="```":
                    yield tag,"".join(body);tag=None;body=[]
                else:body.append(line)
            elif line.startswith("```"):tag=line[3:].strip()
    require(tag is None,"unterminated Markdown block")


def verify_pair(path,source):
    it=iter_fences(path)
    def take(name):
        tag,body=next(it)
        require(tag==name,"unexpected Markdown section "+tag)
        return body
    meta=json.loads(take("json"))
    require(meta==source["data"],"pair metadata")
    schema=json.loads(take("json"))
    column_names,values=take("tsv").split("\n",1)
    require(column_names.split("\t")==schema["columns"],"point table headers")
    cols={k:j for j,k in enumerate(schema["columns"])}
    tab=np.loadtxt(io.StringIO(values),delimiter="\t",ndmin=2) if values.strip() else np.empty((0,len(cols)))
    require(len(cols)==tab.shape[1],"point table width")
    raw={}
    for key,desc in schema["raw"].items():
        indexes=[cols[c] for c,k,j in POINT_COLS if k==key and c in cols]
        view=tab[:,indexes[0]] if len(desc["shape"])==1 else tab[:,indexes]
        a=np.ascontiguousarray(view,dtype=desc["dtype"]);confirm(a,desc,key)
        require(a.tobytes()==packed_array(source["raw"][key]).tobytes(),"source native bytes "+key)
        raw[key]=a
    require(raw.keys()==source["raw"].keys(),"native fields")
    require(input_sha(raw["p"],raw["q"],raw["score"],raw["native_index"])==meta["input_sha"],"native solver ledger")
    rows=[];n_masks=0
    for src in source["methods"]:
        desc=json.loads(take("json"));row=desc["row"]
        require(row==src["row"],"method scalar ledger")
        groups=desc["arrays"]
        require(set(groups)==set(src)-{"row"},"method array presence")
        arrays={k:np.empty(v["shape"],dtype=v["dtype"]) if v is not None else None for k,v in groups.items()}
        end={k:0 for k in arrays}
        for line in take("jsonl").splitlines():
            z=json.loads(line);k=z["array"];start=z["offset"];a=arrays[k];stop=start+len(z["values"])
            require(a is not None and start==end[k] and stop<=len(a),"numeric block offsets")
            a[start:stop]=fromnums(z["values"],a.dtype);end[k]=stop
        for k,a in arrays.items():
            if a is None:require(src[k] is None,"absent mask");continue
            require(end[k]==len(a),"truncated numeric block")
            confirm(a,groups[k],k)
            require(a.tobytes()==packed_array(src[k]).tobytes(),"source method bytes "+k)
        ix=arrays["indices"];p,q=raw["p"][ix],raw["q"][ix]
        require(len(ix)==row["sent_n"] and fingerprint(ix)==row["permutation_sha"],"rank hash")
        require(input_sha(p,q,raw["score"][ix],ix)==row["ordered_input_sha"],"ordered hash")
        if row["normalized_solver_sha"] is not None:
            def normalized(v,k):
                k=np.asarray(k)
                return (v-k[[0,1],[2,2]][None])/k[[0,1],[0,1]][None]
            require(input_sha(normalized(p,meta["meta"]["K0"]),normalized(q,meta["meta"]["K1"]))==row["normalized_solver_sha"],"OpenCV input hash")
        for k,field in (("estimate_mask","estimate_inliers"),("recover_mask","inliers")):
            mask=arrays[k]
            require((mask is None and row[field] is None) or (mask is not None and mask.shape==ix.shape and np.count_nonzero(mask)==row[field]),"mask/row alignment")
            n_masks+=mask is not None
        rows.append(row)
    require(next(it,None) is None,"unexpected terminal data")
    return rows,len(raw["p"]),n_masks
