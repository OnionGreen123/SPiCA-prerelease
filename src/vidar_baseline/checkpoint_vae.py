"""Exact temporal-chunk checkpointing for Wan2.2's streaming VAE decoder."""
import torch
from torch.utils.checkpoint import checkpoint


def decode_checkpointed(model, z, scale, unpatchify, cache_count):
    """Expose cache tensors as checkpoint inputs/outputs; never detach history."""
    if isinstance(scale[0], torch.Tensor):
        z = z / scale[1].view(1, model.z_dim, 1, 1, 1) + scale[0].view(1, model.z_dim, 1, 1, 1)
    else:
        z = z / scale[1] + scale[0]
    x = model.conv2(z)
    cache = (None,) * cache_count
    outputs = []
    for i in range(x.shape[2]):
        def chunk(value, *previous, first=(i == 0)):
            # Each forward/recomputation owns its mutable cache and counter.
            local_cache = list(previous)
            result = model.decoder(value, feat_cache=local_cache, feat_idx=[0], first_chunk=first)
            return (result, *local_cache)
        result = checkpoint(chunk, x[:, :, i:i+1], *cache, use_reentrant=False)
        outputs.append(result[0])
        cache = tuple(result[1:])
    return unpatchify(torch.cat(outputs, 2), patch_size=2)


def native_video_decoder(vae):
    '''Return the exact checkpointed [-1,1] video decoder for NativeRollout.'''
    from wan.modules.vae2_2 import unpatchify, count_conv3d
    model=vae.model
    def decode(latent):
        if not torch.is_grad_enabled():return vae.decode([latent])[0]
        with torch.amp.autocast('cuda',dtype=vae.dtype):
            result=decode_checkpointed(model,latent.unsqueeze(0),vae.scale,unpatchify,count_conv3d(model.decoder))
            return result.float().clamp_(-1,1).squeeze(0)
    return decode
