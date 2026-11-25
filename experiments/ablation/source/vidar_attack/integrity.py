"""Integrity checks used before any ViDAR optimization is trusted."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


ScalarFunction = Callable[[Tensor], Tensor]


def tensor_sha256(value: Tensor) -> str:
    """Hash a tensor's dtype, shape, and contiguous CPU bytes."""
    detached = value.detach().contiguous().cpu()
    digest = hashlib.sha256()
    digest.update(str(detached.dtype).encode("utf-8"))
    digest.update(str(tuple(detached.shape)).encode("utf-8"))
    digest.update(detached.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class NoOpResult:
    exact: bool
    max_absolute_error: float
    reference_sha256: str
    instrumented_sha256: str


def compare_noop(reference: Tensor, instrumented: Tensor) -> NoOpResult:
    """Compare native and hook-enabled outputs without hiding small errors."""
    if reference.shape != instrumented.shape:
        raise ValueError(
            f"Output shape mismatch: {tuple(reference.shape)} != "
            f"{tuple(instrumented.shape)}"
        )
    difference = (reference.detach().float() - instrumented.detach().float()).abs()
    return NoOpResult(
        exact=torch.equal(reference, instrumented),
        max_absolute_error=float(difference.max()) if difference.numel() else 0.0,
        reference_sha256=tensor_sha256(reference),
        instrumented_sha256=tensor_sha256(instrumented),
    )


@dataclass(frozen=True)
class DirectionalDerivativeResult:
    autodiff: float
    finite_difference: float
    absolute_error: float
    relative_error: float


def check_directional_derivative(
    scalar_fn: ScalarFunction,
    point: Tensor,
    direction: Tensor,
    *,
    epsilon: float = 1e-3,
) -> DirectionalDerivativeResult:
    """Compare autograd with a centered finite difference at one point."""
    if point.shape != direction.shape:
        raise ValueError("point and direction must have identical shapes")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    unit = direction.detach() / torch.linalg.vector_norm(direction).clamp_min(1e-12)
    variable = point.detach().clone().requires_grad_(True)
    value = scalar_fn(variable)
    if value.numel() != 1:
        raise ValueError("scalar_fn must return one scalar")
    gradient = torch.autograd.grad(value, variable)[0]
    autodiff = torch.sum(gradient * unit)
    with torch.no_grad():
        positive = scalar_fn(point.detach() + epsilon * unit)
        negative = scalar_fn(point.detach() - epsilon * unit)
        finite = (positive - negative) / (2.0 * epsilon)
    a = float(autodiff.detach())
    f = float(finite.detach())
    absolute = abs(a - f)
    relative = absolute / max(abs(a), abs(f), 1e-12)
    return DirectionalDerivativeResult(a, f, absolute, relative)
