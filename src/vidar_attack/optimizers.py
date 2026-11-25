"""Explicit optimizer choices for controlled, zero-weight-decay comparisons."""
from dataclasses import asdict, dataclass
import math

import torch


@dataclass(frozen=True)
class OptimizerSpec:
    name: str = 'adam'
    lr: float = .0003
    beta1: float = .9
    beta2: float = .999
    rms_alpha: float = .99
    momentum: float = .9
    epsilon: float = 1e-8

    def config(self):
        return {**asdict(self), 'weight_decay': 0.0}


def build_optimizer(parameters, spec: OptimizerSpec):
    if not math.isfinite(spec.lr) or spec.lr <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if spec.name == 'adam':
        return torch.optim.Adam(parameters, lr=spec.lr, betas=(spec.beta1, spec.beta2),
                                eps=spec.epsilon, weight_decay=0)
    if spec.name == 'rmsprop':
        return torch.optim.RMSprop(parameters, lr=spec.lr, alpha=spec.rms_alpha,
                                   eps=spec.epsilon, momentum=0, centered=False, weight_decay=0)
    if spec.name == 'momentum':
        return torch.optim.SGD(parameters, lr=spec.lr, momentum=spec.momentum,
                               dampening=0, nesterov=False, weight_decay=0)
    if spec.name == 'sgd':
        return torch.optim.SGD(parameters, lr=spec.lr, momentum=0, weight_decay=0)
    if spec.name == 'lion':
        from .first_order_candidates import Lion
        return Lion(parameters, lr=spec.lr, betas=(spec.beta1, spec.beta2))
    if spec.name == 'momentum_pgd':
        from .first_order_candidates import NormalizedMomentumPGD
        return NormalizedMomentumPGD(parameters, lr=spec.lr, momentum=spec.momentum)
    raise ValueError(f'Unknown optimizer: {spec.name}')


def match_first_step_lr(initial, gradient, spec: OptimizerSpec, reference_step_l2: float):
    """Calibrate first update magnitude only; not equal directions or later budgets."""
    if reference_step_l2 <= 0 or not math.isfinite(reference_step_l2):
        raise ValueError('Reference step must have a finite positive norm')
    value = torch.nn.Parameter(initial.detach().clone())
    optimizer = build_optimizer([value], spec)
    value.grad = gradient.detach().clone()
    optimizer.step()
    magnitude = float(torch.linalg.vector_norm(value.detach() - initial))
    if magnitude <= 0 or not math.isfinite(magnitude):
        raise ValueError('Cannot calibrate a zero or non-finite update')
    return spec.lr * reference_step_l2 / magnitude


def rms_bias_corrected_rate(base_lr: float, alpha: float, update: int) -> float:
    """Cancel zero-initialized RMSprop second-moment bias through the step LR.

    This is an explicit comparison variant, not a change to RMSprop defaults.
    With epsilon=0, lr/sqrt(v) equals base_lr/sqrt(v/(1-alpha**t)).
    """
    if not math.isfinite(base_lr) or base_lr <= 0 or not 0 < alpha < 1:
        raise ValueError('Positive rate and alpha in (0,1) required')
    if not isinstance(update, int) or update < 1:
        raise ValueError('Update must be a positive integer')
    return base_lr * math.sqrt(-math.expm1(update * math.log(alpha)))
