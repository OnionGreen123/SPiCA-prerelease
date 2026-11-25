"""Thin adapter for paired conditional/unconditional ViDAR model calls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional

import torch
from torch import Tensor, nn

from .instrumentation import CrossAttentionRecorder, OffsetProvider, flatten_trace_field


@dataclass
class BranchTrace:
    output: object
    response: Tensor


class VidarWanAdapter:
    """Instrument one frozen Wan backbone without owning its sampler."""

    def __init__(self, model: nn.Module, *, capture_qkv: bool = False) -> None:
        self.model = model
        self.recorder = CrossAttentionRecorder(
            model, capture_qkv=capture_qkv, detach=False
        )

    def close(self) -> None:
        self.recorder.close()

    def run_branch(
        self,
        *,
        branch: str,
        noise_id: str,
        call_index: int,
        model_args: tuple,
        model_kwargs: Mapping[str, object],
        offset_provider: Optional[OffsetProvider] = None,
    ) -> BranchTrace:
        before = len(self.recorder.records)
        with self.recorder.session(
            branch=branch,
            noise_id=noise_id,
            call_index=call_index,
            offset_provider=offset_provider,
        ):
            output = self.model(*model_args, **dict(model_kwargs))
        records = self.recorder.records[before:]
        response = flatten_trace_field(records, "response")
        return BranchTrace(output=output, response=response)

    def paired_cfg_responses(
        self,
        *,
        noise_id: str,
        call_index: int,
        model_args: tuple,
        conditional_kwargs: Mapping[str, object],
        unconditional_kwargs: Mapping[str, object],
        offset_provider: Optional[OffsetProvider] = None,
    ) -> Dict[str, BranchTrace]:
        conditional = self.run_branch(
            branch="conditional",
            noise_id=noise_id,
            call_index=call_index,
            model_args=model_args,
            model_kwargs=conditional_kwargs,
            offset_provider=offset_provider,
        )
        unconditional = self.run_branch(
            branch="unconditional",
            noise_id=noise_id,
            call_index=call_index,
            model_args=model_args,
            model_kwargs=unconditional_kwargs,
            offset_provider=offset_provider,
        )
        return {"conditional": conditional, "unconditional": unconditional}
