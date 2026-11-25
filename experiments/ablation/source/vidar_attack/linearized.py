"""Matrix-free linearized response matching and local-nullspace operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor


VectorFunction = Callable[[Tensor], Tensor]


def _jvp(
    response_fn: VectorFunction,
    point: Tensor,
    tangent: Tensor,
    *,
    backend: str,
    finite_epsilon: float,
) -> Tensor:
    if backend == "func":
        return torch.func.jvp(response_fn, (point,), (tangent,))[1]
    if backend != "finite":
        raise ValueError("jvp_backend must be 'func' or 'finite'")
    tangent_norm = float(torch.linalg.vector_norm(tangent).detach())
    if tangent_norm == 0.0:
        return torch.zeros_like(response_fn(point))
    step = finite_epsilon / max(tangent_norm, 1.0)
    with torch.no_grad():
        positive = response_fn(point + step * tangent)
        negative = response_fn(point - step * tangent)
    return (positive - negative) / (2.0 * step)


@dataclass
class CGResult:
    solution: Tensor
    iterations: int
    residual_norm: float
    converged: bool


@dataclass
class LinearizedStep:
    value: Tensor
    delta: Tensor
    residual_before: float
    residual_after: float
    cg: CGResult


def conjugate_gradient(
    operator: Callable[[Tensor], Tensor],
    rhs: Tensor,
    *,
    x0: Optional[Tensor] = None,
    max_iterations: int = 100,
    relative_tolerance: float = 1e-6,
    absolute_tolerance: float = 1e-10,
) -> CGResult:
    """Solve a symmetric positive-definite linear system without materializing it."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs - operator(x)
    p = r.clone()
    rr = torch.dot(r.reshape(-1), r.reshape(-1))
    rhs_norm = float(torch.linalg.vector_norm(rhs).detach())
    threshold = max(absolute_tolerance, relative_tolerance * rhs_norm)
    residual_norm = float(torch.sqrt(torch.clamp_min(rr, 0)).detach())
    if residual_norm <= threshold:
        return CGResult(x, 0, residual_norm, True)

    eps = torch.finfo(rhs.dtype).eps
    for iteration in range(1, max_iterations + 1):
        ap = operator(p)
        denominator = torch.dot(p.reshape(-1), ap.reshape(-1))
        if float(denominator.abs().detach()) <= eps:
            return CGResult(x, iteration - 1, residual_norm, False)
        alpha = rr / denominator
        x = x + alpha * p
        r = r - alpha * ap
        rr_new = torch.dot(r.reshape(-1), r.reshape(-1))
        residual_norm = float(torch.sqrt(torch.clamp_min(rr_new, 0)).detach())
        if residual_norm <= threshold:
            return CGResult(x, iteration, residual_norm, True)
        beta = rr_new / torch.clamp_min(rr, eps)
        p = r + beta * p
        rr = rr_new
    return CGResult(x, max_iterations, residual_norm, False)


def _normal_output_solver(
    response_fn: VectorFunction,
    point: Tensor,
    rhs: Tensor,
    *,
    damping: float,
    cg_iterations: int,
    cg_relative_tolerance: float,
) -> tuple[CGResult, Callable[[Tensor], Tensor]]:
    _, vjp_fn = torch.func.vjp(response_fn, point)

    def jt(cotangent: Tensor) -> Tensor:
        return vjp_fn(cotangent)[0]

    def operator(cotangent: Tensor) -> Tensor:
        tangent = jt(cotangent)
        jjt = torch.func.jvp(response_fn, (point,), (tangent,))[1]
        return jjt + damping * cotangent

    result = conjugate_gradient(
        operator,
        rhs,
        max_iterations=cg_iterations,
        relative_tolerance=cg_relative_tolerance,
    )
    return result, jt


def _normal_input_solver(
    response_fn: VectorFunction,
    point: Tensor,
    output_rhs: Tensor,
    *,
    damping: float,
    cg_iterations: int,
    cg_relative_tolerance: float,
    jvp_backend: str,
    finite_epsilon: float,
) -> CGResult:
    """Solve ``(J^T J + lambda I) x = J^T output_rhs`` in parameter space.

    ViDAR's response dimension is orders of magnitude larger than the shared
    offset parameterization. Keeping CG vectors in parameter space avoids an
    otherwise prohibitive response-sized Krylov basis.
    """
    if jvp_backend == "func":
        _, vjp_fn = torch.func.vjp(response_fn, point)

        def jt(cotangent: Tensor) -> Tensor:
            return vjp_fn(cotangent)[0]
    elif jvp_backend == "finite":
        def jt(cotangent: Tensor) -> Tensor:
            variable = point.detach().requires_grad_(True)
            response = response_fn(variable)
            return torch.autograd.grad(
                response,
                variable,
                grad_outputs=cotangent,
                retain_graph=False,
                create_graph=False,
            )[0]
    else:
        raise ValueError("jvp_backend must be 'func' or 'finite'")

    rhs = jt(output_rhs)

    def operator(tangent: Tensor) -> Tensor:
        jv = _jvp(
            response_fn,
            point,
            tangent,
            backend=jvp_backend,
            finite_epsilon=finite_epsilon,
        )
        return jt(jv) + damping * tangent

    return conjugate_gradient(
        operator,
        rhs,
        max_iterations=cg_iterations,
        relative_tolerance=cg_relative_tolerance,
    )


def gauss_newton_step(
    response_fn: VectorFunction,
    point: Tensor,
    target: Tensor,
    *,
    damping: float = 1e-6,
    step_scale: float = 1.0,
    cg_iterations: int = 100,
    cg_relative_tolerance: float = 1e-6,
    solver_space: str = "input",
    jvp_backend: str = "func",
    finite_epsilon: float = 1e-3,
) -> LinearizedStep:
    """Take a damped minimum-norm step toward a target response."""
    current = response_fn(point)
    residual = target - current
    if solver_space == "input":
        cg = _normal_input_solver(
            response_fn,
            point,
            residual,
            damping=damping,
            cg_iterations=cg_iterations,
            cg_relative_tolerance=cg_relative_tolerance,
            jvp_backend=jvp_backend,
            finite_epsilon=finite_epsilon,
        )
        delta = step_scale * cg.solution
    elif solver_space == "output":
        cg, jt = _normal_output_solver(
            response_fn,
            point,
            residual,
            damping=damping,
            cg_iterations=cg_iterations,
            cg_relative_tolerance=cg_relative_tolerance,
        )
        delta = step_scale * jt(cg.solution)
    else:
        raise ValueError("solver_space must be 'input' or 'output'")
    value = point + delta
    return LinearizedStep(
        value=value,
        delta=delta,
        residual_before=float(torch.linalg.vector_norm(residual).detach()),
        residual_after=float(torch.linalg.vector_norm(target - response_fn(value)).detach()),
        cg=cg,
    )


def project_local_nullspace(
    response_fn: VectorFunction,
    point: Tensor,
    vector: Tensor,
    *,
    damping: float = 1e-6,
    cg_iterations: int = 100,
    cg_relative_tolerance: float = 1e-6,
    solver_space: str = "input",
    jvp_backend: str = "func",
    finite_epsilon: float = 1e-3,
) -> LinearizedStep:
    """Project ``vector`` onto the local nullspace of the response Jacobian.

    The returned ``delta`` is ``vector - J^T (J J^T + λI)^-1 J vector``.
    ``residual_after`` reports the norm of ``J delta`` rather than a finite-step
    response drift.
    """
    jv = _jvp(
        response_fn,
        point,
        vector,
        backend=jvp_backend,
        finite_epsilon=finite_epsilon,
    )
    if solver_space == "input":
        cg = _normal_input_solver(
            response_fn,
            point,
            jv,
            damping=damping,
            cg_iterations=cg_iterations,
            cg_relative_tolerance=cg_relative_tolerance,
            jvp_backend=jvp_backend,
            finite_epsilon=finite_epsilon,
        )
        projected = vector - cg.solution
    elif solver_space == "output":
        cg, jt = _normal_output_solver(
            response_fn,
            point,
            jv,
            damping=damping,
            cg_iterations=cg_iterations,
            cg_relative_tolerance=cg_relative_tolerance,
        )
        projected = vector - jt(cg.solution)
    else:
        raise ValueError("solver_space must be 'input' or 'output'")
    remaining = _jvp(
        response_fn,
        point,
        projected,
        backend=jvp_backend,
        finite_epsilon=finite_epsilon,
    )
    return LinearizedStep(
        value=point + projected,
        delta=projected,
        residual_before=float(torch.linalg.vector_norm(jv).detach()),
        residual_after=float(torch.linalg.vector_norm(remaining).detach()),
        cg=cg,
    )


def retract_to_response(
    response_fn: VectorFunction,
    point: Tensor,
    anchor: Tensor,
    *,
    iterations: int = 3,
    damping: float = 1e-6,
    cg_iterations: int = 100,
    cg_relative_tolerance: float = 1e-6,
    jvp_backend: str = "func",
    finite_epsilon: float = 1e-3,
) -> LinearizedStep:
    """Correct a finite proposal back toward an attained response anchor."""
    value = point
    total_delta = torch.zeros_like(point)
    before = float(torch.linalg.vector_norm(anchor - response_fn(value)).detach())
    last_cg = CGResult(torch.zeros_like(point), 0, before, before == 0.0)
    for _ in range(iterations):
        step = gauss_newton_step(
            response_fn,
            value,
            anchor,
            damping=damping,
            cg_iterations=cg_iterations,
            cg_relative_tolerance=cg_relative_tolerance,
            jvp_backend=jvp_backend,
            finite_epsilon=finite_epsilon,
        )
        value = step.value
        total_delta = total_delta + step.delta
        last_cg = step.cg
    after = float(torch.linalg.vector_norm(anchor - response_fn(value)).detach())
    return LinearizedStep(value, total_delta, before, after, last_cg)
