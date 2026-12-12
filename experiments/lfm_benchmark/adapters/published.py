"""Published SURE and SLiM front ends for the frozen multiview benchmark."""
from functools import lru_cache
from importlib import metadata
from pathlib import Path
import io
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from adapters.base import endpoint
from adapters.fixed8_formal import guard_gpu
from common import BASE, ROOT, digest, read_json, sha
from eval_pipelines.cache_io import COORD

ASSETS = BASE / "work/benchmark_assets"
SURE = ASSETS / "software/pinned/sure"
SLIM = ASSETS / "software/pinned/published_slim"
SLIM_REV = "8b34762c836e80f142d013d7e83e63d05efca1e3"
SLIM_SHA = "bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132"
SURE_REV = "f702f618ebcf1b13c7c4344e91e56d2131ffc197"


def model_spec(method):
    dependencies = [Path(__file__), BASE/"adapters/base.py", BASE/"eval_pipelines/cache_io.py"]
    if method == "slim_default":
        weight = ROOT/"ckpt/megadepth_19epochs.ckpt"
        expected = SLIM_SHA
        upstream = SLIM
        if read_json(SLIM/"publication.json")["revision"] != SLIM_REV:
            raise ValueError("unexpected SLiM source revision")
        dependencies.extend([
            ROOT/"experiments/lowtex_pro5000_hr_aug/data/pad32_adapter.py",
            ROOT/"experiments/lowtex_pro5000_hr_aug/data/dataset_adapter.py",
            ROOT/"experiments/lowtex_pro5000_hr_aug/evaluation/eval_hr.py",
            ROOT/"experiments/ccs_slim_v2_diag/diag/native.py"])
        sources = sorted(SLIM.rglob("*.py"))
    elif method == "sure_release":
        weight = ASSETS/"weights/sure/SURE.ckpt"
        info = read_json(weight.parent/"source.json")
        if info["revision"] != SURE_REV or info["bytes"] != 198341491:
            raise ValueError("unexpected official SURE release")
        expected = info["weight_sha256"]
        upstream = SURE
        sources = sorted((SURE/"src").rglob("*.py")) + sorted((SURE/"configs").rglob("*.py"))
    else:
        raise ValueError("unknown published matcher")
    if sha(weight) != expected:
        raise ValueError("checkpoint digest differs from its registration")
    return dict(cache_model=method, checkpoint=str(weight), weight_sha256=expected,
                revision=SURE_REV if method=="sure_release" else SLIM_REV,
                source_digest=digest({str(p.relative_to(upstream)):sha(p) for p in sources}),
                adapter_source_digest=digest({str(p.relative_to(ROOT)):sha(p) for p in dependencies}))


def load_state(model, path, *, local_lightning=False):
    # The SLiM checkpoint is the repo's registered training archive, including Lightning metadata.
    data = torch.load(path, map_location="cpu", weights_only=not local_lightning)
    state = data["state_dict"]
    expected = len(model.state_dict())
    result = model.load_state_dict(dict(state), strict=True)
    if result.missing_keys or result.unexpected_keys or len(state) != expected:
        raise ValueError("incomplete model load")
    return expected


class Slim:
    def __init__(self, spec):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(SLIM))
        from configs.cfg_outdoor_test import get_cfg_defaults
        from src.slim import SLiM
        from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import gray
        from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import ResizePlan
        from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import matched_original
        from experiments.ccs_slim_v2_diag.diag.native import confidence
        cfg = get_cfg_defaults()
        self.model = SLiM(cfg.MODEL).eval()
        loaded = load_state(self.model, spec["checkpoint"], local_lightning=True)
        self.settings = dict(preset="slim_default/outdoor_test", side=cfg.IMAGE_SIZE, norm_threshold=0.65,
            coarse_threshold=cfg.MODEL.COARSE_THRES, fine_threshold=cfg.MODEL.FINE_THRES,
            refinement_iterations=cfg.MODEL.REFINE_ITERS, max_matches=cfg.MODEL.MAX_FINE_MATCHES,
            confidence="product of fine row and column softmax", dtype="float32", tensors=loaded)
        self.gray, self.plan, self.original, self.conf = gray, ResizePlan, matched_original, confidence

    def prepare(self, path, wh):
        im = self.gray(path)
        if [im.shape[1],im.shape[0]] != list(wh):
            raise ValueError("SLiM decode dimensions differ from the inventory")
        pl = self.plan.make(im.shape,self.settings["side"])
        valid = pl.mask()
        fields = dict(image=pl.canvas(im)[None,None], mask=valid[::8,::8][None].contiguous(),
                      valid_mask=valid[None], scale=torch.ones((1,2)))
        end = endpoint(wh,[pl.rw,pl.rh],[pl.side,pl.side],padding=[0,0,pl.side-pl.rw,pl.side-pl.rh])
        return fields,pl,end

    def predict(self, data, frames):
        self.model(data)
        p,q,live = self.original(data,[frame[1] for frame in frames],return_ids=True)
        scores = self.conf(data,live)
        return p,q,scores,live,len(data["fine_coord_0"])


class Sure:
    def __init__(self, spec):
        sys.path.insert(0,str(SURE))
        from src.config.default import get_cfg_defaults
        from src.sure.sure import SURE as Network
        from src.utils.dataset import read_megadepth_color
        from src.utils.misc import lower_config
        cfg = get_cfg_defaults()
        cfg.merge_from_file(str(SURE/"configs/sure/outdoor/sure_base.py"))
        cfg.merge_from_file(str(SURE/"configs/data/megadepth_test_1500.py"))
        self.model = Network(config=lower_config(cfg)["sure"]).eval()
        loaded = load_state(self.model,spec["checkpoint"])
        self.read = read_megadepth_color
        self.settings = dict(preset="released outdoor evaluation",side=cfg.SURE.TEST_RES_W,df=cfg.DATASET.MGDPT_DF,
            topk=cfg.SURE.COARSE.TOPK,coarse_threshold=cfg.SURE.COARSE.MCONF_THR,
            bidirectional=cfg.SURE.FINE.BI_DIRECTIONAL_REFINE,confidence="published mconf after native uncertainty filtering",
            dtype="float32",tensors=loaded)
        if cfg.SURE.MP or cfg.SURE.TEST_RES_H != self.settings["side"]:
            raise ValueError("unexpected SURE release configuration")

    def prepare(self, path, wh):
        src = str(path)
        with Image.open(path) as im:
            if im.getexif().get(274,1) != 1 or im.mode not in ("RGB","L"):
                buf = io.BytesIO()
                ImageOps.exif_transpose(im).convert("RGB").save(buf,format="PNG")
                buf.seek(0)
                src = buf
        side=self.settings["side"]
        image,scale,mask,shape = self.read(src,side,self.settings["df"],padding=True)
        rh,rw = map(int,shape)
        if not np.allclose(scale.numpy()*[rw,rh],wh,atol=1e-3):
            raise ValueError("SURE scale differs from inventory")
        end = endpoint(wh,[rw,rh],[side,side],padding=[0,0,side-rw,side-rh],half_pixel=False)
        return dict(image=image,scale=scale[None],mask=mask[::8,::8][None].contiguous()),None,end

    def predict(self, data, frames):
        self.model(data)
        p,q,score = [data[k].detach().float().cpu().numpy() for k in ("mkpts0_f","mkpts1_f","mconf")]
        live=np.isfinite(score)
        for pts,frame in zip((p,q),frames):
            live &= np.isfinite(pts).all(1) & (pts >= -0.5).all(1) & (pts <= np.asarray(frame[2]["original_wh"])-0.5).all(1)
        return p[live],q[live],score[live],np.flatnonzero(live),len(score)


class PublishedWorker:
    def __init__(self, request, spec, inventory):
        device=guard_gpu(request)
        policy=request["shared_gpu_exception"]
        if os.environ.get("CUDA_VISIBLE_DEVICES")!=device["uuid"] or torch.cuda.device_count()!=1:
            raise RuntimeError("unexpected CUDA device")
        free,total=torch.cuda.mem_get_info()
        cap=min(policy["max_allocator_gib"]*2**30,free-policy["reserved_free_gib"]*2**30)
        if cap<6*2**30:
            raise RuntimeError("insufficient GPU headroom")
        torch.cuda.set_per_process_memory_fraction(cap/total)
        torch.set_num_threads(1); cv2.setNumThreads(1); cv2.ocl.setUseOpenCL(False)
        torch.manual_seed(66); np.random.seed(66)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.front = (Slim if spec["cache_model"]=="slim_default" else Sure)(spec)
        self.front.model.cuda().eval()
        self.inventory=inventory
        self.prepared=lru_cache(maxsize=24)(self.checked_frame)
        self.precision=dict(self.front.settings,batch=1,seed=66,coordinate_system=COORD)
        self.environment=dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
              cudnn=torch.backends.cudnn.version(),opencv=cv2.__version__,libraries={p:metadata.version(p) for p in ("numpy","triton","kornia","torchvision")})

    def checked_frame(self, path, key):
        item=self.inventory[key]
        if sha(path)!=item["sha256"]:
            raise ValueError("image digest differs: "+str(path))
        return self.front.prepare(path,item["wh"])

    def forward(self, domain, row, *, resolve):
        frames=[self.prepared(resolve(domain,key),key) for key in row["paths"]]
        data={k+str(i):v.cuda() for i,(fields,_,_) in enumerate(frames) for k,v in fields.items()}
        with torch.inference_mode():
            start=time.monotonic()
            p,q,score,idx,raw=self.front.predict(data,frames)
            elapsed=time.monotonic()-start
        arr=dict(mkpts0=np.asarray(p,np.float32),mkpts1=np.asarray(q,np.float32),
                 native_idx=np.asarray(idx,np.int32),mconf=np.asarray(score,np.float32))
        meta=dict(row=row,ends=[frame[2] for frame in frames],raw_count=raw,valid_count=len(idx),
                  removed_count=raw-len(idx),status="OK" if len(idx) else "EMPTY_MATCH",coordinate_system=COORD,
                  filter_rule="both fine endpoints finite within the two active images",has_conf=True,
                  confidence_definition=self.precision["confidence"],match_stage="fine",gpu_forward_seconds=elapsed)
        return meta,arr


def load_published(request, domain, archive):
    spec=model_spec(request["method"])
    if (spec["weight_sha256"]!=request["weight_sha256"] or domain not in request["datasets"] or
        not request["formal_test_requested_by_user"]):
        raise ValueError("unregistered matcher or dataset")
    return spec,PublishedWorker(request,spec,archive["images"])
