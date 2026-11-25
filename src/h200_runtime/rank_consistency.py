"""Keep replicated pixel optimizer inputs equal after the local VAE VJP."""
import torch
import torch.distributed as dist


def synchronize_pixel_gradient(gradient):
    if not dist.is_initialized() or dist.get_world_size() != 2:
        raise ValueError('Final pixel synchronization requires exactly two ranks')
    mean = gradient.detach().clone()
    dist.all_reduce(mean, op=dist.ReduceOp.SUM)
    mean.div_(2)
    relative = (gradient.detach().float() - mean.float()).norm() / mean.float().norm().clamp_min(1e-30)
    dist.all_reduce(relative, op=dist.ReduceOp.MAX)
    error = float(relative)
    # A replicated VAE should implement the same Jacobian on each rank. Large
    # disagreement is an error, not something to hide with an average.
    if not torch.isfinite(mean).all() or not error <= .02:
        raise ValueError(f'Replicated VAE gradient disagreement too large: {error}')
    return mean, dict(final_pixel_gradient_reduction='mean_of_two_replicated_VAE_VJPs',
                      max_rank_relative_l2_before_final_sync=error)
