"""Descriptive video metrics, not an optimization or success criterion."""
import torch

def future_mse(video, target, frames=81):
    """C,T,H,W RGB tensors; equally weight all future frames and pixels."""
    if video.shape != target.shape or video.ndim != 4 or video.shape[:2] != (3, frames):
        raise ValueError('Full matching RGB video geometry required')
    if not torch.isfinite(video).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite video')
    dtype=torch.float64 if video.dtype==torch.float64 else torch.float32
    return (video[:, 1:].to(dtype) - target[:, 1:].detach().to(dtype)).square().mean()
