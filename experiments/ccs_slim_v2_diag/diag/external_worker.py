"""Standalone worker launched by the method's interpreter, with no SLiM src on sys.path."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False));tmp.replace(path)


def main(task):
    req=json.loads(task.read_text());cfg=req["spec"];key=req["key"];repo=Path(cfg["repo"])
    sys.path[:0]=[str(repo),str(repo/"src"),str(repo/"demo")]
    import numpy as np
    import torch
    import torch.nn.functional as F
    weights=Path(cfg["weights"])
    if key=="jamma":
        from utlis import JamMa,cfg as native_cfg
        from src.utils.dataset import read_megadepth_color as reader
        model=JamMa(native_cfg,pretrained=str(weights)).eval().cuda()
    elif key=="sure":
        from src.config.default import get_cfg_defaults
        from src.sure import SURE
        from src.utils.misc import lower_config
        from src.utils.dataset import read_megadepth_color as reader
        conf=get_cfg_defaults()
        conf.merge_from_file(str(repo/"configs/sure/outdoor/sure_base.py"))
        model=SURE(lower_config(conf)["sure"])
        packet=torch.load(weights,map_location="cpu")
        model.load_state_dict(packet.get("state_dict",packet),strict=True);model.eval().cuda()
    else:
        from loma import LoMa
        from loma.loma import LoMaB
        # Resolve the native model and auxiliary weights against local, explicit files only.
        from urllib.parse import urlparse
        def local_weight(url,*args,**kw):
            name=kw.get("file_name") or Path(urlparse(url).path).name
            paths=([weights] if url==preset.weights_url else [])+[weights.parent/name,repo/"weights"/name]
            for f in paths:
                if f.is_file():return torch.load(f,map_location=kw.get("map_location","cpu"))
            raise FileNotFoundError("local LoMa component weight missing: "+name)
        preset=LoMaB()
        torch.hub.load_state_dict_from_url=local_weight
        model=LoMa(preset).eval().cuda()
    out=Path(req["output"])
    torch.cuda.empty_cache()
    for r in req["rows"]:
        data={};scales=[];pre=[]
        if key!="loma":
            for i,im in enumerate(r["images"]):
                ret=reader(im,1200,16,True)
                image,scale,mask=ret[:3]
                if mask is None:raise ValueError("external native reader did not return a valid mask")
                if mask.ndim==3:mask=mask[0]
                sx,sy=np.asarray(scale.cpu()).reshape(-1)[:2];scales.append(np.array([sx,sy]))
                valid=[round(r["sizes"][i][0]/sx),round(r["sizes"][i][1]/sy)]
                if image.ndim==3:image=image[None]
                data["imagec_"+str(i) if key=="jamma" else "image"+str(i)]=image.cuda()
                data["mask"+str(i)]=F.interpolate(mask[None,None].float(),scale_factor=.125,mode="nearest")[0].bool().cuda()
                pre.append(dict(original=r["sizes"][i],valid=valid,canvas=list(image.shape[-2:]),scale=[float(sx),float(sy)],crop=None))
        else:
            from PIL import Image
            # Supply RGB tensors already loaded into memory. The native detector/descriptor controls its internal resize.
            images=[]
            for im in r["images"]:
                with Image.open(im) as img:
                    a=np.asarray(img.convert("RGB")).copy()
                images.append(torch.from_numpy(a).permute(2,0,1)[None].float().cuda()/255)
            pre=[dict(original=s,internal_resize=str(model.cfg),crop=None) for s in r["sizes"]]
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.inference_mode():
            if key=="loma":p,q=model.match(*images)[:2];conf=None
            else:
                model(data)
        torch.cuda.synchronize();ms=1000*(time.perf_counter()-start)
        if key!="loma":
            p,q=[data[f"mkpts{i}_f"].detach().float().cpu().numpy()*scales[i] for i in (0,1)]
            conf=data.get("mconf")
            if conf is not None:conf=conf.detach().float().cpu().numpy().tolist()
        payload=dict(scene=r["scene"],pair_id=r["pair_id"],space="original_pixel",p=np.asarray(p).tolist(),q=np.asarray(q).tolist(),
                     confidence=conf,preprocess=pre,precision="native",latency_ms=ms,peak_gib=torch.cuda.max_memory_reserved()/1024**3)
        h=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        dump(out/(r["file"]+".json"),dict(identity=req["identity"],digest=h,payload=payload))


if __name__=="__main__":
    task=Path(sys.argv[1])
    try:
        main(task)
    except (ModuleNotFoundError,ImportError,FileNotFoundError) as e:
        dump(task.parent/"worker_status.json",dict(reason=str(e)));sys.exit(78)
    except Exception as e:
        traceback.print_exc();dump(task.parent/"worker_status.json",dict(reason=str(e)));sys.exit(1)
