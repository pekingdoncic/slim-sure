"""A committed step always carries the optimizer, cosine clock, precision and RNG state."""
import random
import numpy as np
import torch
from ..common import atomic_path


def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),
            torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state(state[3])


def save_checkpoint(path,payload):
    with atomic_path(path) as tmp:
        torch.save(payload,tmp)


def validate_cursor(step,cursor,total,effective=16):
    if not 0<=step<=total or cursor!=step*effective:
        raise ValueError(f"invalid committed update/cursor: {step}/{cursor}")


def restore_update(saved,model,opt,sched,scaler,identity,cfg_hash,precision,total):
    if saved["identity"]!=identity or saved["config_hash"]!=cfg_hash:
        raise ValueError("incompatible checkpoint configuration, weights, manifests or budget")
    validate_cursor(saved["step"],saved["cursor"],total)
    model.load_state_dict(saved["model"],strict=True)
    opt.load_state_dict(saved["optimizer"])
    sched.load_state_dict(saved["scheduler"])
    if saved["precision"]==precision:
        scaler.load_state_dict(saved["scaler"])
    restore_rng(saved["rng"])
