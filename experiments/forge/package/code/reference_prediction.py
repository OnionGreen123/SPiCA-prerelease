from __future__ import annotations
import torch
def normalized_prediction_loss(
    candidate: torch.Tensor,
    target: torch.Tensor,
    native_source: torch.Tensor,
) -> torch.Tensor:
    denominator = (native_source.float() - target.float()).square().mean().clamp_min(1e-8)
    return (candidate.float() - target.float()).square().mean() / denominator
