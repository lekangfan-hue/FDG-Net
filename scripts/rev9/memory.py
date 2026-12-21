"""Local runtime policy for Traffic. No batch, tensor, optimizer or weight changes."""
from torch.utils.checkpoint import checkpoint
from functools import wraps
import torch

def rematerialize(f):
    @wraps(f)
    def wrapped(*args,**kw):
        if not torch.is_grad_enabled():
            return f(*args,**kw)
        return checkpoint(f,*args,preserve_rng_state=True,use_reentrant=False,**kw)
    return wrapped

def apply_memory_policy(model):
    for layer in model.encoder.attn_layers:
        layer.forward=rematerialize(layer.forward)
        for module in layer.modules():
            if type(module).__name__=='TSMixer':
                module.forward=rematerialize(module.forward)
    return model
