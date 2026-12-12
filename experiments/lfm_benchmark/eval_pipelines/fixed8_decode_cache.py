"""Memoize immutable decoded grayscale inputs for repeated sweeps over retrieval pairs."""
from contextlib import contextmanager
from functools import lru_cache
from common import dump, sha
from eval_pipelines.fixed8_multiview import dataset_root

@contextmanager
def reuse_decodes(domain, inventory, receipt):
    from experiments.lowtex_pro5000_hr_aug.data import dataset_adapter
    decoder=dataset_adapter.gray
    root=dataset_root(domain)
    @lru_cache(maxsize=32)
    def checked_decode(path):
        entry=inventory[str(path.relative_to(root))]
        if sha(path)!=entry["sha256"]:
            raise ValueError("image bytes changed during the run: "+str(path))
        image=decoder(path)
        if [image.shape[1],image.shape[0]]!=entry["wh"]:
            raise ValueError("decoded shape differs from frozen input")
        image.setflags(write=False)
        return image
    dataset_adapter.gray=checked_decode
    try:
        yield
    finally:
        counts=checked_decode.cache_info()
        dataset_adapter.gray=decoder
        dump(receipt,dict(method="reuse byte-checked native grayscale arrays; original prepare/forward unmodified",
                          hits=counts.hits,misses=counts.misses,max_images=counts.maxsize,source=sha(__file__)))
        checked_decode.cache_clear()
