"""Explicit Torch SDPA port of unpadded full attention used by the Stage0 pilot."""
import torch
from torch.nn.functional import scaled_dot_product_attention
def flash_attn_func(q,k,v,dropout_p=0.,softmax_scale=None,causal=False,window_size=(-1,-1),**kwargs):
    assert window_size==(-1,-1) and not kwargs,kwargs
    return scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout_p=dropout_p,is_causal=causal,scale=softmax_scale).transpose(1,2).contiguous()
def flash_attention(q,k,v,q_lens=None,k_lens=None,dropout_p=0.,softmax_scale=None,q_scale=None,causal=False,window_size=(-1,-1),deterministic=False,dtype=torch.bfloat16,version=None):
    assert q_lens is None or bool((q_lens==q.shape[1]).all()),'Padded attention not supported in this full-clip port'
    assert k_lens is None or bool((k_lens==k.shape[1]).all()),'Padded attention not supported in this full-clip port'
    original=q.dtype
    q=q if q.dtype in (torch.bfloat16,torch.float16) else q.to(dtype)
    k=k.to(q.dtype);v=v.to(q.dtype)
    if q_scale is not None:q=q*q_scale
    return flash_attn_func(q,k,v,dropout_p,softmax_scale,causal,window_size).to(original)
