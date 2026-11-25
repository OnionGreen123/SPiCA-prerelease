"""Explicit shared-offset parameterizations for ViDAR cross-attention sites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Mapping

import torch
from torch import Tensor

from .instrumentation import CrossAttentionRecord, TraceKey


def trace_key_name(key: TraceKey) -> str:
    return (
        f"{key.branch}/noise={key.noise_id}/call={key.call_index:04d}/"
        f"{key.module_name}/occurrence={key.occurrence}"
    )


def trace_field_mapping(
    records: Iterable[CrossAttentionRecord], field: str = "response"
) -> Dict[str, Tensor]:
    result: Dict[str, Tensor] = {}
    for record in sorted(records, key=lambda item: item.key):
        value = getattr(record, field)
        if value is None:
            raise ValueError(f"Trace field {field!r} is absent for {record.key}")
        name = trace_key_name(record.key)
        if name in result:
            raise ValueError(f"Duplicate trace key: {name}")
        result[name] = value
    if not result:
        raise ValueError("At least one trace record is required")
    return result


@dataclass(frozen=True)
class SharedLayerOffsets:
    """One channel vector per cross-attention layer.

    Each vector is broadcast across batch and video tokens, and reused across
    denoising calls, CFG branches, and training noise seeds. This is the closest
    ViDAR analogue to Matrix-Game's shared per-layer ``d``.
    """

    site_names: tuple[str, ...]
    feature_dim: int

    @classmethod
    def from_records(
        cls, records: Iterable[CrossAttentionRecord]
    ) -> "SharedLayerOffsets":
        records = list(records)
        if not records:
            raise ValueError("Cannot infer offsets from an empty trace")
        names = tuple(sorted({record.key.module_name for record in records}))
        dimensions = {record.original_state.shape[-1] for record in records}
        if len(dimensions) != 1:
            raise ValueError(f"Cross-attention feature dimensions differ: {dimensions}")
        return cls(names, dimensions.pop())

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.site_names), self.feature_dim)

    def zeros(self, *, device=None, dtype=None) -> Tensor:
        return torch.zeros(self.shape, device=device, dtype=dtype)

    def provider(self, offsets: Tensor):
        if tuple(offsets.shape) != self.shape:
            raise ValueError(
                f"Expected offsets with shape {self.shape}, got {tuple(offsets.shape)}"
            )
        indices = {name: index for index, name in enumerate(self.site_names)}

        def provide(key: TraceKey, state: Tensor) -> Tensor:
            try:
                vector = offsets[indices[key.module_name]]
            except KeyError as error:
                raise KeyError(f"Unregistered cross-attention site: {key.module_name}") from error
            if state.shape[-1] != self.feature_dim:
                raise ValueError(
                    f"State dimension {state.shape[-1]} != {self.feature_dim}"
                )
            return vector.view(1, 1, self.feature_dim)

        return provide
