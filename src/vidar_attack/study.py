"""K=1 ViDAR source/target study assembled from the native replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from .instrumentation import CrossAttentionRecorder, flatten_trace_field
from .objectives import FeatureTargetBank
from .offsets import SharedLayerOffsets, trace_field_mapping
from .replay import GradientWanI2VReplay, WanI2VPrepared, WanI2VReplayResult


@dataclass
class NativeControlPair:
    source: WanI2VReplayResult
    target: WanI2VReplayResult
    offset_layout: SharedLayerOffsets
    target_bank: FeatureTargetBank


class VidarK1Study:
    """Keep prompts, noise, input image, and weights explicit across all stages."""

    def __init__(
        self,
        *,
        source_replay: GradientWanI2VReplay,
        source_prepared: WanI2VPrepared,
        target_replay: GradientWanI2VReplay,
        target_prepared: WanI2VPrepared,
        clean_pixels: Tensor,
    ) -> None:
        if source_replay.pipeline is not target_replay.pipeline:
            raise ValueError("Source and target replay must share one frozen pipeline")
        if not torch.equal(source_prepared.noise, target_prepared.noise):
            raise ValueError("Source and target controls must use identical fixed noise")
        self.source_replay = source_replay
        self.source_prepared = source_prepared
        self.target_replay = target_replay
        self.target_prepared = target_prepared
        self.clean_pixels = clean_pixels
        self.pipeline = source_replay.pipeline
        self.controls: Optional[NativeControlPair] = None

    def capture_native_controls(self, *, decode: bool = True) -> NativeControlPair:
        with CrossAttentionRecorder(self.pipeline.model, detach=True) as recorder:
            with torch.no_grad():
                source = self.source_replay.run(
                    self.clean_pixels,
                    self.source_prepared,
                    recorder=recorder,
                    decode=decode,
                )
            recorder.clear()
            with torch.no_grad():
                target = self.target_replay.run(
                    self.clean_pixels,
                    self.target_prepared,
                    recorder=recorder,
                    decode=decode,
                )
        layout = SharedLayerOffsets.from_records(source.records)
        target_features = trace_field_mapping(target.records)
        source_features = trace_field_mapping(source.records)
        target_bank = FeatureTargetBank.freeze(
            target_features,
            clean_reference=source_features,
            metadata={
                "kind": "native_target_instruction_cross_attention_response",
                "source_seed": self.source_replay.spec.seed,
                "target_seed": self.target_replay.spec.seed,
            },
        )
        self.controls = NativeControlPair(source, target, layout, target_bank)
        return self.controls

    def _require_controls(self) -> NativeControlPair:
        if self.controls is None:
            raise RuntimeError("capture_native_controls must run first")
        return self.controls

    def replay_offsets(
        self,
        offsets: Tensor,
        *,
        decode: bool = False,
        detach_records: bool = False,
    ) -> WanI2VReplayResult:
        controls = self._require_controls()
        provider = controls.offset_layout.provider(offsets)
        with CrossAttentionRecorder(
            self.pipeline.model, detach=detach_records
        ) as recorder:
            return self.source_replay.run(
                self.clean_pixels,
                self.source_prepared,
                recorder=recorder,
                offset_provider=provider,
                decode=decode,
            )

    def response_vector(self, offsets: Tensor) -> Tensor:
        result = self.replay_offsets(offsets, decode=False, detach_records=False)
        return flatten_trace_field(result.records, dtype=torch.float32)

    def response_loss(self, offsets: Tensor) -> Tensor:
        controls = self._require_controls()
        result = self.replay_offsets(offsets, decode=False, detach_records=False)
        return controls.target_bank.loss(trace_field_mapping(result.records))

    def target_trajectory_loss(self, offsets: Tensor) -> Tensor:
        controls = self._require_controls()
        result = self.replay_offsets(offsets, decode=False, detach_records=False)
        denominator = controls.target.latent.float().pow(2).mean().clamp_min(1e-8)
        return (result.latent.float() - controls.target.latent.float()).pow(2).mean() / denominator

    def freeze_teacher(self, offsets: Tensor) -> FeatureTargetBank:
        with torch.no_grad():
            result = self.replay_offsets(
                offsets, decode=False, detach_records=True
            )
        controls = self._require_controls()
        return FeatureTargetBank.freeze(
            trace_field_mapping(result.records),
            clean_reference=trace_field_mapping(controls.source.records),
            metadata={
                "kind": "source_instruction_shared_offset_teacher",
                "seed": self.source_replay.spec.seed,
            },
        )

    def pixel_feature_loss(self, pixels: Tensor, teacher: FeatureTargetBank) -> Tensor:
        with CrossAttentionRecorder(self.pipeline.model, detach=False) as recorder:
            result = self.source_replay.run(
                pixels,
                self.source_prepared,
                recorder=recorder,
                decode=False,
            )
        return teacher.loss(trace_field_mapping(result.records))
