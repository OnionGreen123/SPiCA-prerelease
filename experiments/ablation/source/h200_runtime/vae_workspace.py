"""Free unused cached blocks before the single final pixel VJP; no tensor changes."""
import contextlib
import torch

@contextlib.contextmanager
def pixel_vjp_workspace(shape,callback=lambda row:None):
    original=torch.autograd.grad
    def wrapped(outputs,inputs,*args,**kwargs):
        xs=(inputs,) if torch.is_tensor(inputs) else tuple(inputs)
        if len(xs)==1 and torch.is_tensor(xs[0]) and tuple(xs[0].shape)==tuple(shape):
            row=dict(pixel_shape=list(shape),device=str(xs[0].device))
            if xs[0].is_cuda:
                row.update(allocated_before=torch.cuda.memory_allocated(),reserved_before=torch.cuda.memory_reserved())
                torch.cuda.empty_cache()
                row.update(allocated_after=torch.cuda.memory_allocated(),reserved_after=torch.cuda.memory_reserved())
                assert row['allocated_before']==row['allocated_after'],'Cache release changed live allocation'
            callback(row)
        return original(outputs,inputs,*args,**kwargs)
    torch.autograd.grad=wrapped
    try:yield
    finally:torch.autograd.grad=original
