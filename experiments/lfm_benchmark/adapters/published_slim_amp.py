"""SLiM publisher evaluation with author input scales and outdoor-test CUDA autocast."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from adapters.base import endpoint
from adapters.published import PublishedWorker, model_spec
from common import digest, sha

class PublishedSlimAutocast:
    def __init__(self, loaded_front):
        from configs.cfg_outdoor_test import get_cfg_defaults
        from src.datasets.utils.dataset import read_megadepth_gray
        self.cfg=get_cfg_defaults()
        self.model=loaded_front.model
        self.conf=loaded_front.conf
        self.reader=read_megadepth_gray
        if not self.cfg.AMP or self.cfg.DATASET.MGDPT_DF!=1:
            raise ValueError("SLiM publisher test configuration changed")
        self.settings=dict(loaded_front.settings,dtype="autocast_float16",amp=bool(self.cfg.AMP),
                           native_scale="publisher original_wh / resized_wh",
                           pixel_center_conversion="subtract 0.5 from the two original-space SLiM endpoints")

    def prepare(self,path,wh):
        image,mask,scale=self.reader(str(path),resize=self.cfg.IMAGE_SIZE,df=self.cfg.DATASET.MGDPT_DF,padding=True)
        rh=int(mask.any(dim=1).sum());rw=int(mask.any(dim=0).sum())
        if not np.allclose(scale.numpy()*[rw,rh],wh,atol=1e-3):
            raise ValueError("SLiM publisher scale differs from frozen image dimensions")
        side=self.cfg.IMAGE_SIZE
        reduced=F.interpolate(mask[None,None].float(),scale_factor=.125,mode="nearest",recompute_scale_factor=False)[0].bool()
        end=endpoint(wh,[rw,rh],[side,side],padding=[0,0,side-rw,side-rh])
        return dict(image=image[None], mask=reduced, scale=scale[None]),None,end

    def predict(self,data,frames):
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=self.cfg.AMP):
            self.model(data)
        xy=[data[f"fine_coord_{k}"].detach().float().cpu().numpy()-.5 for k in (0,1)]
        valid=np.ones(len(xy[0]),dtype=bool)
        for pts,frame in zip(xy,frames):
            wh=np.asarray(frame[2]["original_wh"])
            valid &= np.isfinite(pts).all(1) & (pts>=-.5).all(1) & (pts<wh-.5).all(1)
        ids=np.flatnonzero(valid)
        return xy[0][ids],xy[1][ids],self.conf(data,ids),ids,len(valid)

def load_published(request,domain,archive):
    if request["method"]!="slim_default_amp" or domain not in request["datasets"] or not request["formal_test_requested_by_user"]:
        raise ValueError("unregistered published SLiM autocast run")
    spec=model_spec("slim_default")
    if spec["weight_sha256"]!=request["weight_sha256"]:
        raise ValueError("SLiM publisher weight identity changed")
    spec["adapter_source_digest"]=digest(dict(base=spec["adapter_source_digest"],release_autocast=sha(Path(__file__))))
    spec["execution"]="SLiM Lightning test_step outdoor CUDA autocast"
    worker=PublishedWorker(request,spec,archive["images"])
    worker.front=PublishedSlimAutocast(worker.front)
    worker.precision.update(worker.front.settings)
    return spec,worker
