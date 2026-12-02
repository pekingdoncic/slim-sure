"""CPU numerical equivalence and isolated model workers using the existing small backbone fixture."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
import sys
import types

import torch

from experiments.ccs_slim_v2.tests.conftest import CPUBackbone
from experiments.ccs_slim_v2.tests.test_model import batch
from variants import deferred_metrics, materialize_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["p3_v2", "p4_v2"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise RuntimeError("CPU fixtures require an invisible GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    stub = types.ModuleType("src.backbone")
    stub.build_backbone = CPUBackbone
    sys.modules["src.backbone"] = stub
    from src.slim import SLiM
    from configs.cfg_outdoor_test import get_cfg_defaults
    from experiments.ccs_slim_v2.common import config
    from experiments.ccs_slim_v2.models.matcher import CCSMatcher
    from experiments.lowtex_pro5000_hr_aug.training.optimizer import freeze_phase

    torch.manual_seed(66)
    weights = args.output / "fixture.ckpt"
    torch.save({"state_dict": SLiM(get_cfg_defaults().MODEL).state_dict()}, weights)
    cfg = dict(config(args.model), max_fine_train_matches=16)
    inputs = batch()
    # Two pairs per call, two microbatches per optimizer update.
    inputs = {k:torch.cat([v, v], dim=0) for k, v in inputs.items()}
    inputs["position"] = torch.tensor([0, 1])
    # A real stage validates before training. Warm the native TorchScript grid
    # sampler before checkpointing so both forward and recompute use its optimized graph.
    warmup = CCSMatcher(cfg, weights)
    warmup.core.max_fine_matches = warmup.core.max_coarse_matches = 16
    freeze_phase(warmup, 5000, 8000)
    for _ in range(3):
        warmup.zero_grad(set_to_none=True)
        loss, _ = warmup.training_loss(inputs, .7)
        loss.backward()
    del warmup, loss
    references = None
    digests = {}
    counters = {}
    profiles = {}
    checkpoints = {}
    for name in ("full", "selective", "deferred"):
        torch.manual_seed(166)
        m = CCSMatcher(cfg, weights)
        m.core.max_fine_matches = m.core.max_coarse_matches = 16
        m.checkpointing = "selective" if name == "selective" else "full"
        freeze_phase(m, 5000, 8000)
        optimizer = torch.optim.AdamW(m.parameters(), lr=.0001)
        observations = []
        converted = 0
        active = [None]
        handles = []
        probe_modules = dict(backbone=m.core.feature_backbone, fine_upsample=m.core.fine_upsample,
                             ccfi=m.ccfi, refinement=m.core.recurrent_refine_unit)
        calls = {which:dict.fromkeys(probe_modules, 0) for which in ("forward","backward")}
        retained = {}
        exclude = {t.untyped_storage().data_ptr() for t in [*m.parameters(), *m.buffers(), *inputs.values()]}
        def record(block):
            def hook(*unused):
                if active[0] is not None:
                    calls[active[0]][block] += 1
            return hook
        def pack(t):
            storage = t.untyped_storage()
            if t.numel() and storage.data_ptr() not in exclude:
                retained[storage.data_ptr()] = storage.nbytes()
            return t.detach()
        if args.recompute:
            handles = [block.register_forward_pre_hook(record(key)) for key,block in probe_modules.items()]
        with deferred_metrics() if name == "deferred" else nullcontext():
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                rows, losses = [], []
                selected = args.profile and step == 1 and name in ("full", "deferred")
                profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if selected else None
                with profiler if selected else nullcontext():
                    for micro in range(2):
                        inp = dict(inputs, position=inputs["position"] + 4 * step + 2 * micro)
                        count = args.recompute and step == 1
                        active[0] = "forward" if count else None
                        if count and micro == 0:
                            exclude.update(t.untyped_storage().data_ptr() for t in inp.values())
                        hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t:t) if count and micro==0 else nullcontext()
                        with hooks:
                            loss, pairs = m.training_loss(inp, .7)
                        active[0] = "backward" if count else None
                        (loss*.5).backward()
                        active[0] = None
                        rows.extend(pairs)
                        losses.append(float(loss.detach()))
                    converted += sum(isinstance(v, torch.Tensor) for row in rows for v in row.values())
                    materialize_rows(rows)
                if selected:
                    profiles[name] = {x.key:x.count for x in profiler.key_averages()
                                      if x.key in ("aten::item", "aten::_local_scalar_dense")}
                grads = {k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None}
                if not all(torch.isfinite(x).all() for x in grads.values()):
                    raise ValueError("nonfinite gradients")
                if not any(k.startswith("core.feature_backbone.") and bool(g.abs().any()) for k,g in grads.items()):
                    raise ValueError("missing backbone gradient")
                optimizer.step()
                state = {k:v.detach().clone() for k,v in m.state_dict().items()}
                observations.append((losses, rows, grads, state))
        for handle in handles:
            handle.remove()
        if args.recompute:
            checkpoints[name] = dict(module_entries=calls,saved_activation_storage_bytes=sum(retained.values()))
        if references is None:
            references = observations
        for observed, expected in zip(observations, references):
            torch.testing.assert_close(observed, expected, rtol=1e-5, atol=1e-6)
        h = hashlib.sha256()
        for k,v in sorted(m.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        digests[name] = h.hexdigest()
        counters[name] = converted
    assert counters["deferred"] > 0 and counters["full"] == 0
    result = dict(status="PASS", model=args.model, scope="CPU fixture, 2 updates, both gradients and model state",
                  state_sha256=digests, deferred_scalar_counts=counters, cpu_profile_event_counts=profiles, cpu_activation_observations=checkpoints)
    if args.profile:
        if not profiles["deferred"]["aten::_local_scalar_dense"] < profiles["full"]["aten::_local_scalar_dense"]:
            raise AssertionError(f"CPU scalar event count did not decrease: {profiles}")
    (args.output/"result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
