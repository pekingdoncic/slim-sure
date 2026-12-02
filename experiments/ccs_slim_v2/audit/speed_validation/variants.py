"""Process-local changes for A/B timing. Production modules on disk are read-only."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from inspect import getsource, unwrap
from textwrap import dedent
from unittest.mock import patch

import torch


def materialize_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            if isinstance(value, torch.Tensor):
                if value.ndim or value.requires_grad:
                    raise ValueError(f"expected a detached metric scalar for {key}")
                groups[value.dtype].append((row, key, value))
    if not groups:
        return rows
    # Preserve integral counters exactly (the experiment bounds them below 2**53).
    # Batch the casts by dtype and transfer all logging scalars in a single copy.
    tensors = [torch.stack([value for _, _, value in group]).to(torch.float64)
               for group in groups.values()]
    values = iter(torch.cat(tensors).cpu().tolist())
    for group in groups.values():
        for row, key, _ in group:
            # Some binary labels are stored in float tensors but their counts are integers.
            convert = float if key.endswith("_loss") or key == "delta_abs_sum" else int
            row[key] = convert(next(values))
    return rows


def edited(function, replacements):
    # Clone the installed method, retaining its imports and decorators. Fail closed
    # on upstream edits instead of benchmarking a stale copy of the model.
    original = unwrap(function)
    source = dedent(getsource(original))
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError(f"unexpected source in {original.__qualname__}: {before}")
        source = source.replace(before, after)
    namespace = {}
    exec(compile(source, f"<deferred {original.__qualname__}>", "exec"), original.__globals__, namespace)
    return namespace[original.__name__]


def detached_counts(expressions):
    return {f"int({expr})": f"({expr}).detach()" for expr in expressions}


@contextmanager
def deferred_metrics():
    from experiments.ccs_slim_v2.models.graph import BoundedOutput
    from experiments.ccs_slim_v2.models.matcher import CCSMatcher
    from experiments.ccs_slim_v2.training import trainer
    from experiments.lowtex_pro5000_hr_aug.models import slim_wrapper as native
    from experiments.lowtex_pro5000_hr_aug.models.block_router import BlockRouter

    changes = [
        (CCSMatcher, "pair_loss", dict(detached_counts(['d["conf_matrix_f_gt"].sum()', 'd["correct_mask"].sum()']),
                                       **{'float(v.detach())': 'v.detach()'})),
        (BlockRouter, "__call__", detached_counts(["route.sum()", "(cover&valid_end).sum()",
                                                    "retained.sum()", "(supplied&valid_end&~retained).sum()"])),
        (native.CCSMatcher, "sparse", detached_counts(['(ok & (raw[gt["i"]]==at[:,None]).any(1)).sum()'])),
        (native, "sparse_focal", detached_counts(["ok.sum()"])),
        (native, "ranking", detached_counts(["ok.sum()"])),
    ]
    graph_forward = BoundedOutput.forward
    graph_variant = edited(graph_forward, {
        "super().forward(nodes)": "nn.Linear.forward(self, nodes)",
        "float(magnitude.sum(dtype=torch.float64))": "magnitude.sum(dtype=torch.float64)",
        "int((magnitude >= .95*self.limit).sum())": "(magnitude >= .95*self.limit).sum()",
    })

    @wraps(graph_forward)
    def graph(self, nodes):
        return graph_variant(self, nodes) if self.training else graph_forward(self, nodes)

    summarize = trainer.update_summary
    with ExitStack() as stack:
        for owner, name, edits in changes:
            variant = edited(getattr(owner, name), edits)
            stack.enter_context(patch.object(owner, name, variant))
        stack.enter_context(patch.object(BoundedOutput, "forward", graph))
        stack.enter_context(patch.object(trainer, "update_summary", lambda rows: summarize(materialize_rows(rows))))
        yield
