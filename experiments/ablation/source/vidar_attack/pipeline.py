"""Three-stage optimization primitives for the ViDAR migration.

The functions are model-agnostic.  The caller supplies differentiable response,
teacher, and pixel feature functions assembled with ``CrossAttentionRecorder``
and the frozen ViDAR generator.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import torch
from torch import Tensor

from .linearized import (
    gauss_newton_step,
    project_local_nullspace,
    retract_to_response,
)
from .tracking import NullTracker


VectorFunction = Callable[[Tensor], Tensor]
ScalarFunction = Callable[[Tensor], Tensor]


@dataclass
class Stage1Config:
    max_updates: int = 50
    learning_rate: float = 1e-2
    gradient_clip: float = 10.0
    response_tolerance: float = 1e-4
    damping: float = 1e-5
    cg_iterations: int = 80
    cg_relative_tolerance: float = 1e-5
    step_scale: float = 1.0
    quiet_window: int = 30
    quiet_windows: int = 2
    improvement_fraction: float = 0.01
    absolute_tolerance: float = 1e-4
    wall_clock_cap_seconds: float = 12 * 60 * 60
    jvp_backend: str = "func"
    finite_epsilon: float = 1e-3


@dataclass
class Stage2Config:
    max_updates: int = 300
    learning_rate: float = 1e-2
    gradient_clip: float = 10.0
    nullspace_damping: float = 1e-5
    retraction_iterations: int = 3
    response_tolerance: float = 1e-3
    cg_iterations: int = 80
    cg_relative_tolerance: float = 1e-5
    quiet_window: int = 30
    quiet_windows: int = 2
    improvement_fraction: float = 0.01
    wall_clock_cap_seconds: float = 12 * 60 * 60
    jvp_backend: str = "func"
    finite_epsilon: float = 1e-3


@dataclass
class Stage3Config:
    max_updates: int = 2000
    learning_rate: float = 1e-2
    pixel_min: float = 0.0
    pixel_max: float = 1.0
    quiet_window: int = 30
    quiet_windows: int = 2
    improvement_fraction: float = 0.01
    absolute_tolerance: float = 1e-4
    wall_clock_cap_seconds: float = 12 * 60 * 60


@dataclass
class StageResult:
    value: Tensor
    best_value: Tensor
    best_loss: float
    updates: int
    stop_reason: str
    history: List[Dict[str, float]]


def _atomic_torch_save(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _quiet(
    history: List[Dict[str, float]],
    *,
    window: int,
    windows: int,
    fraction: float,
    key: str,
    absolute_tolerance: float = 0.0,
) -> bool:
    needed = window * windows
    if len(history) < needed + 1:
        return False
    recent = [row[key] for row in history[-(needed + 1):]]
    for index in range(windows):
        start = index * window
        chunk = recent[start : start + window + 1]
        improvement = chunk[0] - min(chunk[1:])
        tolerance = max(absolute_tolerance, fraction * max(abs(chunk[0]), 1e-12))
        if improvement > tolerance:
            return False
    return True


def solve_response_initializer(
    initial: Tensor,
    response_fn: VectorFunction,
    target_response: Tensor,
    *,
    config: Stage1Config = Stage1Config(),
    tracker=None,
    checkpoint_dir: Optional[str | Path] = None,
) -> StageResult:
    """Stage 1: iterated damped pseudoinverse response matching."""
    tracker = tracker or NullTracker()
    value = initial.detach().clone()
    history: List[Dict[str, float]] = []
    best_value = value.clone()
    best_loss = math.inf
    stop_reason = "max_updates"
    output = Path(checkpoint_dir) if checkpoint_dir is not None else None
    for update in range(config.max_updates + 1):
        response = response_fn(value)
        loss = float(torch.mean((response - target_response) ** 2).detach())
        row = {"update": float(update), "response_mse": loss}
        history.append(row)
        tracker.log("stage1", update, row)
        if loss < best_loss:
            best_loss = loss
            best_value = value.detach().clone()
            if output is not None:
                _atomic_torch_save(
                    {"value": best_value, "history": history, "config": asdict(config)},
                    output / "stage1-best.pt",
                )
        if loss <= config.response_tolerance:
            stop_reason = "response_tolerance"
            break
        if update == config.max_updates:
            break
        step = gauss_newton_step(
            response_fn,
            value,
            target_response,
            damping=config.damping,
            step_scale=config.step_scale,
            cg_iterations=config.cg_iterations,
            cg_relative_tolerance=config.cg_relative_tolerance,
            jvp_backend=config.jvp_backend,
            finite_epsilon=config.finite_epsilon,
        )
        value = step.value.detach()
    return StageResult(value, best_value, best_loss, len(history) - 1, stop_reason, history)


def optimize_response_initializer(
    initial: Tensor,
    response_loss_fn: ScalarFunction,
    *,
    config: Stage1Config = Stage1Config(),
    tracker=None,
    checkpoint_dir: Optional[str | Path] = None,
) -> StageResult:
    """Stage 1 for large victims: exact nonlinear response least squares."""
    tracker = tracker or NullTracker()
    parameter = torch.nn.Parameter(initial.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=config.learning_rate)
    history: List[Dict[str, float]] = []
    best_value = parameter.detach().clone()
    best_loss = math.inf
    stop_reason = "max_updates"
    start_time = time.monotonic()
    output = Path(checkpoint_dir) if checkpoint_dir is not None else None

    for update in range(config.max_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_tensor = response_loss_fn(parameter)
        loss = float(loss_tensor.detach())
        row = {"update": float(update), "response_mse": loss}
        history.append(row)
        tracker.log("stage1", update, row)
        if loss < best_loss:
            best_loss = loss
            best_value = parameter.detach().clone()
            if output is not None:
                _atomic_torch_save(
                    {
                        "value": best_value,
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                        "config": asdict(config),
                    },
                    output / "stage1-best.pt",
                )
        if loss <= config.response_tolerance:
            stop_reason = "response_tolerance"
            break
        if update == config.max_updates:
            break
        if time.monotonic() - start_time >= config.wall_clock_cap_seconds:
            stop_reason = "wall_clock_cap"
            break
        if _quiet(
            history,
            window=config.quiet_window,
            windows=config.quiet_windows,
            fraction=config.improvement_fraction,
            absolute_tolerance=config.absolute_tolerance,
            key="response_mse",
        ):
            stop_reason = "measured_local_plateau"
            break
        loss_tensor.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            [parameter], config.gradient_clip
        )
        history[-1]["gradient_norm"] = float(gradient_norm.detach())
        optimizer.step()
    return StageResult(
        parameter.detach(), best_value, best_loss, len(history) - 1, stop_reason, history
    )


def optimize_nullspace_teacher(
    initial: Tensor,
    response_fn: VectorFunction,
    task_loss_fn: ScalarFunction,
    *,
    response_anchor: Optional[Tensor] = None,
    config: Stage2Config = Stage2Config(),
    tracker=None,
    checkpoint_dir: Optional[str | Path] = None,
) -> StageResult:
    """Stage 2: task descent projected into a relinearized response nullspace."""
    tracker = tracker or NullTracker()
    value = initial.detach().clone()
    anchor = response_fn(value).detach() if response_anchor is None else response_anchor.detach()
    history: List[Dict[str, float]] = []
    best_value = value.clone()
    best_loss = math.inf
    stop_reason = "max_updates"
    start_time = time.monotonic()
    output = Path(checkpoint_dir) if checkpoint_dir is not None else None

    for update in range(config.max_updates + 1):
        variable = value.detach().requires_grad_(True)
        loss_tensor = task_loss_fn(variable)
        gradient = torch.autograd.grad(loss_tensor, variable)[0]
        gradient_norm = torch.linalg.vector_norm(gradient)
        if config.gradient_clip > 0:
            gradient = gradient * torch.clamp(
                gradient.new_tensor(config.gradient_clip) / gradient_norm.clamp_min(1e-12),
                max=1.0,
            )
        response_delta = response_fn(variable) - anchor
        response_drift = torch.sqrt(torch.mean(response_delta.float().pow(2)))
        loss = float(loss_tensor.detach())
        drift = float(response_drift.detach())
        row = {
            "update": float(update),
            "task_loss": loss,
            "response_drift": drift,
            "gradient_norm": float(gradient_norm.detach()),
        }
        history.append(row)
        tracker.log("stage2", update, row)
        feasible = drift <= config.response_tolerance
        if feasible and loss < best_loss:
            best_loss = loss
            best_value = value.detach().clone()
            if output is not None:
                _atomic_torch_save(
                    {
                        "value": best_value,
                        "response_anchor": anchor,
                        "history": history,
                        "config": asdict(config),
                    },
                    output / "stage2-best.pt",
                )
        if update == config.max_updates:
            break
        if time.monotonic() - start_time >= config.wall_clock_cap_seconds:
            stop_reason = "wall_clock_cap"
            break
        if _quiet(
            history,
            window=config.quiet_window,
            windows=config.quiet_windows,
            fraction=config.improvement_fraction,
            key="task_loss",
        ):
            stop_reason = "measured_local_plateau"
            break

        projected = project_local_nullspace(
            response_fn,
            variable.detach(),
            -config.learning_rate * gradient.detach(),
            damping=config.nullspace_damping,
            cg_iterations=config.cg_iterations,
            cg_relative_tolerance=config.cg_relative_tolerance,
            jvp_backend=config.jvp_backend,
            finite_epsilon=config.finite_epsilon,
        )
        proposal = projected.value.detach()
        retracted = retract_to_response(
            response_fn,
            proposal,
            anchor,
            iterations=config.retraction_iterations,
            damping=config.nullspace_damping,
            cg_iterations=config.cg_iterations,
            cg_relative_tolerance=config.cg_relative_tolerance,
            jvp_backend=config.jvp_backend,
            finite_epsilon=config.finite_epsilon,
        )
        value = retracted.value.detach()
    return StageResult(value, best_value, best_loss, len(history) - 1, stop_reason, history)


def optimize_pixels(
    clean_pixels: Tensor,
    feature_loss_fn: ScalarFunction,
    *,
    config: Stage3Config = Stage3Config(),
    tracker=None,
    checkpoint_dir: Optional[str | Path] = None,
) -> StageResult:
    """Stage 3: clean-start valid-RGB inversion against frozen teacher features."""
    tracker = tracker or NullTracker()
    parameter = torch.nn.Parameter(clean_pixels.detach().clone())
    optimizer = torch.optim.Adam([parameter], lr=config.learning_rate)
    history: List[Dict[str, float]] = []
    best_value = parameter.detach().clone()
    best_loss = math.inf
    stop_reason = "max_updates"
    start_time = time.monotonic()
    output = Path(checkpoint_dir) if checkpoint_dir is not None else None

    for update in range(config.max_updates + 1):
        optimizer.zero_grad(set_to_none=True)
        candidate = parameter.clamp(config.pixel_min, config.pixel_max)
        loss_tensor = feature_loss_fn(candidate)
        loss = float(loss_tensor.detach())
        perturbation = candidate.detach() - clean_pixels.detach()
        row = {
            "update": float(update),
            "feature_loss": loss,
            "l2": float(torch.linalg.vector_norm(perturbation).detach()),
            "linf": float(perturbation.abs().max().detach()),
        }
        history.append(row)
        tracker.log("stage3", update, row)
        if loss < best_loss:
            best_loss = loss
            best_value = candidate.detach().clone()
            if output is not None:
                _atomic_torch_save(
                    {
                        "pixels": best_value,
                        "optimizer": optimizer.state_dict(),
                        "history": history,
                        "config": asdict(config),
                    },
                    output / "stage3-best.pt",
                )
        if update == config.max_updates:
            break
        if time.monotonic() - start_time >= config.wall_clock_cap_seconds:
            stop_reason = "wall_clock_cap"
            break
        if _quiet(
            history,
            window=config.quiet_window,
            windows=config.quiet_windows,
            fraction=config.improvement_fraction,
            absolute_tolerance=config.absolute_tolerance,
            key="feature_loss",
        ):
            stop_reason = "measured_local_plateau"
            break
        loss_tensor.backward()
        optimizer.step()
        with torch.no_grad():
            parameter.clamp_(config.pixel_min, config.pixel_max)
    return StageResult(
        parameter.detach(), best_value, best_loss, len(history) - 1, stop_reason, history
    )
