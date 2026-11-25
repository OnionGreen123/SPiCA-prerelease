"""Frozen target banks and normalized multi-site objectives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, MutableMapping, Optional

import torch
from torch import Tensor


def _normalizer(reference: Tensor, floor: float = 1e-8) -> Tensor:
    return reference.detach().float().pow(2).mean().clamp_min(floor)


def multi_site_mse(
    candidate: Mapping[str, Tensor],
    target: Mapping[str, Tensor],
    *,
    normalizers: Optional[Mapping[str, Tensor]] = None,
    weights: Optional[Mapping[str, float]] = None,
) -> Tensor:
    """Equal-site normalized MSE unless explicit weights are supplied."""
    missing = set(target) - set(candidate)
    extra = set(candidate) - set(target)
    if missing or extra:
        raise KeyError(f"Target/candidate site mismatch: missing={missing}, extra={extra}")
    if not target:
        raise ValueError("At least one feature site is required")
    terms = []
    term_weights = []
    for key in sorted(target):
        denominator = (
            normalizers[key]
            if normalizers is not None
            else _normalizer(target[key])
        )
        terms.append((candidate[key].float() - target[key].float()).pow(2).mean() / denominator)
        term_weights.append(1.0 if weights is None else float(weights[key]))
    weight_tensor = terms[0].new_tensor(term_weights)
    stacked = torch.stack(terms)
    return torch.sum(stacked * weight_tensor) / torch.sum(weight_tensor)


@dataclass
class FeatureTargetBank:
    targets: Dict[str, Tensor]
    normalizers: Dict[str, Tensor]
    metadata: Dict[str, object]

    @classmethod
    def freeze(
        cls,
        features: Mapping[str, Tensor],
        *,
        clean_reference: Optional[Mapping[str, Tensor]] = None,
        metadata: Optional[Mapping[str, object]] = None,
        normalizer_mode: str = "reference_energy",
    ) -> "FeatureTargetBank":
        targets = {key: value.detach().clone() for key, value in features.items()}
        reference = clean_reference if clean_reference is not None else targets
        if set(reference) != set(targets):
            raise KeyError("clean_reference must contain exactly the target sites")
        if normalizer_mode == "reference_energy":
            normalizers = {
                key: _normalizer(reference[key]).clone() for key in targets
            }
        elif normalizer_mode == "reference_to_target_gap":
            normalizers = {
                key: _normalizer(reference[key] - targets[key]).clone()
                for key in targets
            }
        else:
            raise ValueError(f"Unknown normalizer mode: {normalizer_mode}")
        bank_metadata = dict(metadata or {})
        bank_metadata["normalizer_mode"] = normalizer_mode
        return cls(targets, normalizers, bank_metadata)

    def loss(
        self,
        candidate: Mapping[str, Tensor],
        *,
        weights: Optional[Mapping[str, float]] = None,
    ) -> Tensor:
        return multi_site_mse(
            candidate,
            self.targets,
            normalizers=self.normalizers,
            weights=weights,
        )

    def state_dict(self) -> dict:
        return {
            "targets": self.targets,
            "normalizers": self.normalizers,
            "metadata": self.metadata,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "FeatureTargetBank":
        return cls(
            targets=dict(state["targets"]),
            normalizers=dict(state["normalizers"]),
            metadata=dict(state.get("metadata", {})),
        )
