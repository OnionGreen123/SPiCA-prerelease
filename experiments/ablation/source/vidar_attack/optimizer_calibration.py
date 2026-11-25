"""Match the first *projected* pixel step; this does not tune a whole family."""
from dataclasses import replace
import math
import torch
from .optimizers import build_optimizer


def first_projected_step(initial, gradient, spec):
    x = torch.nn.Parameter(initial.detach().clone())
    optimizer = build_optimizer([x], spec)
    x.grad = gradient.detach().clone()
    optimizer.step()
    return x.detach().clamp(0, 1) - initial


def projected_step_l2(initial, gradient, spec):
    # Keep the actual parameter, gradient and optimizer arithmetic unchanged.
    # Large nearly constant FP32 steps can have inaccurate FP32 norm reductions.
    return float(first_projected_step(initial, gradient, spec).double().norm())


def projected_rate(initial, gradient, spec, target_l2):
    if not math.isfinite(target_l2) or target_l2 <= 0:
        raise ValueError('Positive finite first-step target required')
    def magnitude(rate):
        return projected_step_l2(initial, gradient, replace(spec, lr=rate))
    upper = spec.lr
    for _ in range(40):
        if magnitude(upper) >= target_l2: break
        upper *= 2
    else: raise ValueError('Cannot reach first-step target inside the RGB box')
    lower = 0.
    for _ in range(36):
        middle = (lower + upper) / 2
        if magnitude(middle) < target_l2: lower = middle
        else: upper = middle
    # FP32 subtraction can make the achievable norm discrete. Pick the closest
    # bracket endpoint, but retain the original tolerance and fail if unattainable.
    rate = min((lower, upper, (lower + upper) / 2),
               key=lambda candidate: abs(magnitude(candidate)-target_l2))
    observed = magnitude(rate)
    if abs(observed-target_l2) > max(1e-7, target_l2*1e-5):
        raise ValueError('Projected first-step calibration failed')
    return rate, observed
