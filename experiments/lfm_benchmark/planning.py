from collections import Counter
from common import config, table

ANCHORS={("LoFTR","tp"):"TP validation 9 bags",("LoFTR","eth"):"ETH single scene",
         ("Efficient LoFTR Full","md"):"MD alignment",("Efficient LoFTR Full","aachen"):"Aachen pipeline",
         ("Efficient LoFTR Full","inloc"):"InLoc pipeline"}

def matrix():
    spec=config("task_matrix")
    cols=spec["columns"]
    result=[]
    for method,values in spec["rows"].items():
        if len(values)!=len(cols):
            raise ValueError(method)
        for ds,intent in zip(cols,values):
            group={"锚":"anchor","齐":"ocv","补":"ours" if method=="Ours" else "external"}.get(intent,"")
            result.append(dict(method=method,dataset=ds,intent=intent,priority="p0" if group else ("p1" if intent.startswith("选") else ""),
                               group=group,scope=ANCHORS.get((method,ds),ds),execution="NOT_RUN",
                               evidence="plan_only",weights_status="PENDING_FREEZE" if method=="Ours" else "unverified"))
    selected=[r for r in result if r["priority"]=="p0"]
    if len({(r["method"],r["dataset"]) for r in result})!=105 or Counter(r["group"] for r in selected)!={"external":15,"ocv":3,"anchor":5,"ours":7}:
        raise ValueError("task matrix cardinality")
    return result,selected

def plan(out):
    all_rows,p0=matrix()
    for name,rows in (("matrix",all_rows),("plan",p0)):
        table(out/(name+".csv"),rows,rows[0].keys())
    return {"matrix":len(all_rows),"p0":len(p0),"groups":dict(Counter(r["group"] for r in p0))}
