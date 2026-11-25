"""Minimal native ViDAR loader and exact chain-rule memory optimizations."""
from contextlib import nullcontext
from pathlib import Path
import gc
import sys
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from campaign import bind_runtime
bind_runtime()


def sdpa_attention(q, k, v, q_lens=None, k_lens=None, dropout_p=0.,
                   softmax_scale=None, q_scale=None, causal=False,
                   window_size=(-1, -1), deterministic=False,
                   dtype=torch.bfloat16, version=None):
    if window_size != (-1, -1) or causal:
        raise NotImplementedError('This adaptation supports native noncausal full attention only')
    original_dtype = q.dtype
    if q.is_cuda:
        q, k, v = (x.to(dtype) for x in (q, k, v))
    if q_scale is not None:
        q = q*q_scale
    b, lq = q.shape[:2]
    lk = k.shape[1]
    qlengths = [lq]*b if q_lens is None else q_lens.tolist()
    klengths = [lk]*b if k_lens is None else k_lens.tolist()
    # Slice each item instead of allocating a quadratic padding mask.
    outputs = []
    for i, (nq, nk) in enumerate(zip(qlengths, klengths)):
        backend = (torch.nn.attention.SDPBackend.FLASH_ATTENTION
                   if torch.backends.cuda.is_flash_attention_available()
                   else torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION)
        scope = (torch.nn.attention.sdpa_kernel(backend)
                 if q.is_cuda else nullcontext())
        with scope:
            result = F.scaled_dot_product_attention(
                q[i:i+1, :nq].transpose(1, 2), k[i:i+1, :nk].transpose(1, 2),
                v[i:i+1, :nk].transpose(1, 2), dropout_p=dropout_p,
                is_causal=False, scale=softmax_scale).transpose(1, 2)
        outputs.append(F.pad(result, (0, 0, 0, 0, 0, lq-nq)))
    return torch.cat(outputs).to(original_dtype)


def checkpoint_blocks(model):
    for block in model.blocks:
        original = block.forward
        def wrapped(*args, _original=original, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_original, *args, use_reentrant=False, **kwargs)
            return _original(*args, **kwargs)
        block.forward = wrapped


def load_dit(root, device='cuda'):
    from wan.modules import model as mod
    mod.flash_attention = sdpa_attention
    with torch.device('meta'):
        model = mod.WanModel(model_type='ti2v', dim=3072, eps=1e-6,
                             ffn_dim=14336, freq_dim=256, in_dim=48,
                             out_dim=48, num_heads=24, num_layers=30, text_len=512)
    state = torch.load(Path(root)/'vidar_ckpts/vidar.pt', map_location='cpu', mmap=True, weights_only=True)
    # ViDAR's training backend serialized 60 EMPTY Transformer Engine metadata
    # entries. These contain no learned tensor or quantization scale.
    empty_metadata = {f'blocks.{i}.{kind}.te_attention._extra_state'
                      for i in range(30) for kind in ('self_attn', 'cross_attn')}
    for key in empty_metadata & state.keys():
        if state[key].dtype != torch.uint8 or state[key].numel() != 0:
            raise ValueError('Nonempty TE metadata requires explicit conversion: '+key)
        del state[key]
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    # Native Wan explicitly computes the time pathway and final head in FP32.
    model.time_embedding.float()
    model.time_projection.float()
    model.head.head.float()
    d = model.dim//model.num_heads
    model.freqs = torch.cat([mod.rope_params(1024, d-4*(d//6)), mod.rope_params(1024, 2*(d//6)), mod.rope_params(1024, 2*(d//6))], 1).to(device)
    checkpoint_blocks(model)
    return model


@torch.no_grad()
def encode_prompts(root, prompts, device='cuda'):
    from wan.modules.t5 import umt5_xxl
    from wan.modules.tokenizers import HuggingfaceTokenizer
    base = Path(root)/'Wan2.2-TI2V-5B'
    model = umt5_xxl(encoder_only=True, device='meta', dtype=torch.bfloat16)
    state = torch.load(base/'models_t5_umt5-xxl-enc-bf16.pth', map_location='cpu', mmap=True, weights_only=True)
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    tokenizer = HuggingfaceTokenizer(str(base/'google/umt5-xxl'), seq_len=512, clean='whitespace')
    ids, mask = tokenizer(prompts, return_mask=True, add_special_tokens=True)
    ids, mask = ids.to(device), mask.to(device)
    context = model(ids, mask)
    result = [u[:n].clone() for u, n in zip(context, mask.gt(0).sum(1).tolist())]
    del model, context, tokenizer, ids, mask
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_vae(root, device='cuda'):
    from wan.modules.vae2_2 import Wan2_2_VAE
    return Wan2_2_VAE(vae_pth=str(Path(root)/'Wan2.2-TI2V-5B/Wan2.2_VAE.pth'), device=device, dtype=torch.float32)


def encode_checkpointed(vae, video, enabled=True):
    """Checkpoint temporal chunks INCLUDING cache gradients; no truncated BPTT."""
    from wan.modules.vae2_2 import patchify, count_conv3d
    model = vae.model
    x = patchify(video.unsqueeze(0), patch_size=2)
    if x.shape[2] % 4 != 1:
        raise ValueError('Native VAE needs 4n+1 video frames')
    caches = (None,)*count_conv3d(model.encoder)
    outputs = []
    def encode_chunk(chunk, *previous):
        local = list(previous)
        y = model.encoder(chunk, feat_cache=local, feat_idx=[0])
        return (y, *local)
    for i in range(1+(x.shape[2]-1)//4):
        chunk = x[:, :, :1] if i == 0 else x[:, :, 1+4*(i-1):1+4*i]
        result = (checkpoint(encode_chunk, chunk, *caches, use_reentrant=False)
                  if enabled and torch.is_grad_enabled() else encode_chunk(chunk, *caches))
        outputs.append(result[0])
        caches = tuple(result[1:])
    mu, _ = model.conv1(torch.cat(outputs, 2)).chunk(2, 1)
    mu = (mu-vae.scale[0].view(1, model.z_dim, 1, 1, 1))*vae.scale[1].view(1, model.z_dim, 1, 1, 1)
    return mu.squeeze(0).float()


def predict(model, latent, noise, time, context):
    from core import conditional_flow
    xt, times = conditional_flow(latent, noise, time)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model([xt], t=times, context=[context], seq_len=times.shape[1])[0]


def first_frame_vjp(vae, video, latent_cotangent, stride=4):
    """Exact reverse-mode through the causal VAE with bounded GPU cache memory.

    Store sparse detached cache checkpoints on CPU, recompute a short prefix,
    and explicitly propagate cache cotangents in reverse temporal order. This
    is checkpointed BPTT, NOT stop-gradient through the temporal state.
    Input/outputs are model-space [-1,1]; only the first RGB frame is variable.
    """
    from wan.modules.vae2_2 import patchify, count_conv3d
    model=vae.model
    x=patchify(video.detach().unsqueeze(0),patch_size=2)
    count=1+(x.shape[2]-1)//4
    if x.shape[2]%4!=1 or latent_cotangent.shape[1]!=count:
        raise ValueError('Mismatched VAE video/cotangent geometry')
    cache=[None]*count_conv3d(model.encoder)
    snapshots={}
    def chunk(i): return x[:,:,:1] if i==0 else x[:,:,1+4*(i-1):1+4*i]
    with torch.no_grad():
        for i in range(count):
            if i%stride==0:
                snapshots[i]=[v.cpu().clone() if isinstance(v,torch.Tensor) else v for v in cache]
            model.encoder(chunk(i),feat_cache=cache,feat_idx=[0])
    del cache
    future=[None]*count_conv3d(model.encoder)
    first_gradient=None
    for i in reversed(range(count)):
        start=(i//stride)*stride
        with torch.no_grad():
            cache=[v.to(x.device) if isinstance(v,torch.Tensor) else v for v in snapshots[start]]
            for j in range(start,i):
                model.encoder(chunk(j),feat_cache=cache,feat_idx=[0])
        previous=[v.detach().requires_grad_() if isinstance(v,torch.Tensor) else v for v in cache]
        value=chunk(i).detach().requires_grad_(i==0)
        current=list(previous)
        y=model.encoder(value,feat_cache=current,feat_idx=[0])
        mu=model.conv1(y).chunk(2,1)[0]
        mu=(mu-vae.scale[0].view(1,model.z_dim,1,1,1))*vae.scale[1].view(1,model.z_dim,1,1,1)
        outputs=[mu];cotangents=[latent_cotangent[:,i:i+1].unsqueeze(0)]
        for out,adj in zip(current,future):
            if isinstance(out,torch.Tensor) and out.requires_grad and adj is not None:
                outputs.append(out);cotangents.append(adj)
        indexes=[j for j,p in enumerate(previous) if isinstance(p,torch.Tensor)]
        inputs=[previous[j] for j in indexes]
        if i==0: inputs.append(value)
        grads=torch.autograd.grad(outputs,inputs,grad_outputs=cotangents,allow_unused=True)
        future=[None]*len(previous)
        for j,g in zip(indexes,grads): future[j]=g.detach() if g is not None else None
        if i==0:
            # Invert the exact native patchify permutation, no interpolation.
            from wan.modules.vae2_2 import unpatchify
            first_gradient=unpatchify(grads[-1],patch_size=2).squeeze(0).squeeze(1)
        if i%stride==0: del snapshots[start]
        del outputs,cotangents,inputs,grads,mu,y,current,previous,value,cache
    return first_gradient


def load_pixels(config, frames=None):
    import numpy as np
    import imageio.v2 as imageio
    from PIL import Image
    h, w = config['height'], config['width']
    count = frames or config['attack_pixel_frames']
    image = Image.open(config['image']).convert('RGB')
    scale = max(w/image.width, h/image.height)
    image = image.resize((round(image.width*scale), round(image.height*scale)), Image.Resampling.LANCZOS)
    left, top = (image.width-w)//2, (image.height-h)//2
    image = image.crop((left, top, left+w, top+h))
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()/255
    video = rgb[:, None].repeat(1, count, 1, 1)
    return rgb, video
