"""Gradient-enabled deterministic replay for the public Wan TI2V sampler.

The upstream :meth:`WanTI2V.i2v` method wraps the complete sampler in
``torch.no_grad``.  This module reproduces that path while keeping the input
image graph alive.  It does not change model weights, prompts, classifier-free
guidance, the scheduler, or the fixed noise.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import torch
from PIL import Image
from torch import Tensor
import torchvision.transforms.functional as TF

from .instrumentation import CrossAttentionRecord, CrossAttentionRecorder, OffsetProvider


@dataclass(frozen=True)
class WanI2VReplaySpec:
    prompt: str
    negative_prompt: str
    seed: int
    frame_num: int = 121
    max_area: int = 640 * 736
    sampling_steps: int = 40
    shift: float = 5.0
    guide_scale: float = 5.0
    sample_solver: str = "unipc"


@dataclass
class WanI2VPrepared:
    clean_pixels: Tensor
    context: Sequence[Tensor]
    context_null: Sequence[Tensor]
    noise: Tensor
    mask2: Tensor
    seq_len: int
    output_height: int
    output_width: int


@dataclass
class WanI2VReplayResult:
    latent: Tensor
    video: Optional[Tensor]
    records: List[CrossAttentionRecord]
    timesteps: List[float]
    # Optional detached snapshots of the sampler's *actual* on-policy path.
    # Entry i is the future-video state presented to denoiser call i and the
    # corresponding guided prediction.  Keeping these optional preserves the
    # lightweight ordinary replay path.
    latent_inputs: Optional[List[Tensor]] = None
    predictions: Optional[List[Tensor]] = None


@dataclass
class WanI2VSingleCallResult:
    """One real CFG denoiser evaluation at an explicitly supplied flow state."""

    prediction: Tensor
    latent_input: Tensor
    records: List[CrossAttentionRecord]
    timestep: float


def prepare_pil_pixels(pipeline, image: Image.Image, *, max_area: int) -> Tensor:
    """Apply the exact upstream PIL resize/crop and return RGB pixels in [0, 1]."""
    from wan.utils.utils import best_output_size

    image = image.convert("RGB")
    ih, iw = image.height, image.width
    dh = pipeline.patch_size[1] * pipeline.vae_stride[1]
    dw = pipeline.patch_size[2] * pipeline.vae_stride[2]
    ow, oh = best_output_size(iw, ih, dw, dh, max_area)
    scale = max(ow / iw, oh / ih)
    image = image.resize((round(iw * scale), round(ih * scale)), Image.LANCZOS)
    x1 = (image.width - ow) // 2
    y1 = (image.height - oh) // 2
    image = image.crop((x1, y1, x1 + ow, y1 + oh))
    return TF.to_tensor(image).to(pipeline.device)


class GradientWanI2VReplay:
    """A repeatable Wan TI2V replay with optional cross-attention intervention."""

    def __init__(self, pipeline, spec: WanI2VReplaySpec) -> None:
        if spec.seed < 0:
            raise ValueError("A non-negative fixed seed is required")
        if spec.frame_num < 1 or (spec.frame_num - 1) % 4:
            raise ValueError("frame_num must have the form 4n+1")
        if spec.sample_solver not in {"unipc", "dpm++"}:
            raise ValueError(f"Unsupported solver: {spec.sample_solver}")
        self.pipeline = pipeline
        self.spec = spec

    def prepare(self, clean_pixels: Tensor) -> WanI2VPrepared:
        """Freeze text, noise, mask, and geometry for repeated image replays."""
        if clean_pixels.ndim != 3 or clean_pixels.shape[0] != 3:
            raise ValueError("clean_pixels must have shape [3, H, W]")
        if clean_pixels.device != self.pipeline.device:
            clean_pixels = clean_pixels.to(self.pipeline.device)
        oh, ow = clean_pixels.shape[-2:]
        dh = self.pipeline.patch_size[1] * self.pipeline.vae_stride[1]
        dw = self.pipeline.patch_size[2] * self.pipeline.vae_stride[2]
        if oh % dh or ow % dw:
            raise ValueError(
                f"Prepared pixels {ow}x{oh} must be divisible by {dw}x{dh}"
            )
        latent_frames = (self.spec.frame_num - 1) // self.pipeline.vae_stride[0] + 1
        seq_len = (
            latent_frames
            * (oh // self.pipeline.vae_stride[1])
            * (ow // self.pipeline.vae_stride[2])
            // (self.pipeline.patch_size[1] * self.pipeline.patch_size[2])
        )
        seq_len = int(math.ceil(seq_len / self.pipeline.sp_size)) * self.pipeline.sp_size

        text_device = (
            torch.device("cpu") if self.pipeline.t5_cpu else self.pipeline.device
        )
        with torch.no_grad():
            if not self.pipeline.t5_cpu:
                self.pipeline.text_encoder.model.to(self.pipeline.device)
            context = self.pipeline.text_encoder([self.spec.prompt], text_device)
            context_null = self.pipeline.text_encoder(
                [self.spec.negative_prompt], text_device
            )
            if self.pipeline.t5_cpu:
                context = [item.to(self.pipeline.device) for item in context]
                context_null = [item.to(self.pipeline.device) for item in context_null]

        generator = torch.Generator(device=self.pipeline.device)
        generator.manual_seed(self.spec.seed)
        noise = torch.randn(
            self.pipeline.vae.model.z_dim,
            latent_frames,
            oh // self.pipeline.vae_stride[1],
            ow // self.pipeline.vae_stride[2],
            dtype=torch.float32,
            device=self.pipeline.device,
            generator=generator,
        )
        from wan.utils.utils import masks_like

        _, mask2 = masks_like([noise], zero=True)
        return WanI2VPrepared(
            clean_pixels=clean_pixels.detach().clone(),
            context=context,
            context_null=context_null,
            noise=noise,
            mask2=mask2[0],
            seq_len=seq_len,
            output_height=oh,
            output_width=ow,
        )

    def _scheduler(self):
        if self.spec.sample_solver == "unipc":
            from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

            scheduler = FlowUniPCMultistepScheduler(
                num_train_timesteps=self.pipeline.num_train_timesteps,
                shift=1,
                use_dynamic_shifting=False,
            )
            scheduler.set_timesteps(
                self.spec.sampling_steps,
                device=self.pipeline.device,
                shift=self.spec.shift,
            )
            return scheduler
        from wan.utils.fm_solvers import (
            FlowDPMSolverMultistepScheduler,
            get_sampling_sigmas,
            retrieve_timesteps,
        )

        scheduler = FlowDPMSolverMultistepScheduler(
            num_train_timesteps=self.pipeline.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False,
        )
        sigmas = get_sampling_sigmas(self.spec.sampling_steps, self.spec.shift)
        retrieve_timesteps(scheduler, device=self.pipeline.device, sigmas=sigmas)
        return scheduler

    def run(
        self,
        pixels: Tensor,
        prepared: WanI2VPrepared,
        *,
        recorder: Optional[CrossAttentionRecorder] = None,
        offset_provider: Optional[OffsetProvider] = None,
        decode: bool = True,
        max_model_calls: Optional[int] = None,
        capture_steps: bool = False,
        capture_device: str | torch.device = "cpu",
    ) -> WanI2VReplayResult:
        """Run with the frozen controls from ``prepared`` and a live pixel graph."""
        if pixels.shape != prepared.clean_pixels.shape:
            raise ValueError("pixels must match the prepared clean image shape")
        if max_model_calls is not None and max_model_calls < 1:
            raise ValueError("max_model_calls must be positive")
        pipeline = self.pipeline
        image = pixels.to(pipeline.device).mul(2.0).sub(1.0).unsqueeze(1)
        z = pipeline.vae.encode([image])[0]
        return self.run_encoded(
            z,
            prepared,
            recorder=recorder,
            offset_provider=offset_provider,
            decode=decode,
            max_model_calls=max_model_calls,
            capture_steps=capture_steps,
            capture_device=capture_device,
        )

    def run_encoded(
        self,
        encoded_image: Tensor,
        prepared: WanI2VPrepared,
        *,
        recorder: Optional[CrossAttentionRecorder] = None,
        offset_provider: Optional[OffsetProvider] = None,
        decode: bool = True,
        max_model_calls: Optional[int] = None,
        capture_steps: bool = False,
        capture_device: str | torch.device = "cpu",
    ) -> WanI2VReplayResult:
        """Run from a live encoded-image tensor with all other controls frozen."""
        if offset_provider is not None and recorder is None:
            # Offsets are applied by CrossAttentionRecorder's pre-hooks.  Treat
            # ``offset_provider`` as a complete public intervention request so
            # callers cannot silently skip the offset by omitting a recorder.
            # Records are discarded here because this path only needs the
            # intervention; explicit recorders still control trace capture.
            with CrossAttentionRecorder(
                self.pipeline.model,
                detach=False,
                clone_detached=False,
                retain_records=False,
            ) as injection_recorder:
                return self.run_encoded(
                    encoded_image,
                    prepared,
                    recorder=injection_recorder,
                    offset_provider=offset_provider,
                    decode=decode,
                    max_model_calls=max_model_calls,
                    capture_steps=capture_steps,
                    capture_device=capture_device,
                )
        shape_matches = (
            encoded_image.ndim == prepared.noise.ndim == 4
            and encoded_image.shape[0] == prepared.noise.shape[0]
            and encoded_image.shape[2:] == prepared.noise.shape[2:]
            and encoded_image.shape[1] in (1, prepared.noise.shape[1])
        )
        if not shape_matches:
            raise ValueError(
                "encoded_image must match channels/spatial dimensions and have "
                "one or the prepared number of temporal slots: "
                f"{tuple(encoded_image.shape)} != {tuple(prepared.noise.shape)}"
            )
        if encoded_image.device != self.pipeline.device:
            raise ValueError("encoded_image must already be on the pipeline device")
        if max_model_calls is not None and max_model_calls < 1:
            raise ValueError("max_model_calls must be positive")

        pipeline = self.pipeline
        scheduler = self._scheduler()
        generator = torch.Generator(device=pipeline.device)
        generator.manual_seed(self.spec.seed)
        z = encoded_image
        latent = (1.0 - prepared.mask2) * z + prepared.mask2 * prepared.noise
        records: List[CrossAttentionRecord] = []
        timestep_values: List[float] = []
        latent_inputs: Optional[List[Tensor]] = [] if capture_steps else None
        predictions: Optional[List[Tensor]] = [] if capture_steps else None

        arg_cond = {"context": [prepared.context[0]], "seq_len": prepared.seq_len}
        arg_null = {"context": prepared.context_null, "seq_len": prepared.seq_len}
        autocast = (
            torch.amp.autocast("cuda", dtype=pipeline.param_dtype)
            if pipeline.device.type == "cuda"
            else nullcontext()
        )
        with autocast:
            for call_index, timestep_scalar in enumerate(scheduler.timesteps):
                latent_input = [latent]
                if latent_inputs is not None:
                    latent_inputs.append(
                        latent.detach().to(device=capture_device).clone()
                    )
                timestep = torch.stack([timestep_scalar]).to(pipeline.device)
                temp = (prepared.mask2[0][:, ::2, ::2] * timestep).flatten()
                temp = torch.cat(
                    [temp, temp.new_ones(prepared.seq_len - temp.size(0)) * timestep]
                ).unsqueeze(0)

                before = len(recorder.records) if recorder is not None else 0
                cond_session = (
                    recorder.session(
                        branch="conditional",
                        noise_id=str(self.spec.seed),
                        call_index=call_index,
                        offset_provider=offset_provider,
                    )
                    if recorder is not None
                    else nullcontext()
                )
                with cond_session:
                    pred_cond = pipeline.model(latent_input, t=temp, **arg_cond)[0]
                null_session = (
                    recorder.session(
                        branch="unconditional",
                        noise_id=str(self.spec.seed),
                        call_index=call_index,
                        offset_provider=offset_provider,
                    )
                    if recorder is not None
                    else nullcontext()
                )
                with null_session:
                    pred_null = pipeline.model(latent_input, t=temp, **arg_null)[0]
                if recorder is not None:
                    records.extend(recorder.records[before:])

                prediction = pred_null + self.spec.guide_scale * (pred_cond - pred_null)
                if predictions is not None:
                    predictions.append(
                        prediction.detach().to(device=capture_device).clone()
                    )
                stepped = scheduler.step(
                    prediction.unsqueeze(0),
                    timestep_scalar,
                    latent.unsqueeze(0),
                    return_dict=False,
                    generator=generator,
                )[0]
                latent = stepped.squeeze(0)
                latent = (1.0 - prepared.mask2) * z + prepared.mask2 * latent
                timestep_values.append(float(timestep_scalar.detach()))
                if max_model_calls is not None and call_index + 1 >= max_model_calls:
                    break

        video = pipeline.vae.decode([latent])[0] if decode else None
        return WanI2VReplayResult(
            latent,
            video,
            records,
            timestep_values,
            latent_inputs=latent_inputs,
            predictions=predictions,
        )

    def single_call(
        self,
        pixels: Tensor,
        prepared: WanI2VPrepared,
        *,
        latent_state: Tensor,
        timestep_index: int,
        recorder: Optional[CrossAttentionRecorder] = None,
        offset_provider: Optional[OffsetProvider] = None,
    ) -> WanI2VSingleCallResult:
        """Differentiate one native model call at a registered denoising state.

        ``latent_state`` supplies the future-video state.  The context slice is
        always re-pinned to the VAE encoding of ``pixels``, exactly as in the
        complete upstream sampler.  No scheduler step is taken.  This makes the
        method suitable for stochastic flow-state objectives without implying
        backpropagation through an omitted sampler prefix.
        """
        if pixels.shape != prepared.clean_pixels.shape:
            raise ValueError("pixels must match the prepared clean image shape")
        pipeline = self.pipeline
        image = pixels.to(pipeline.device).mul(2.0).sub(1.0).unsqueeze(1)
        encoded_image = pipeline.vae.encode([image])[0]
        return self.single_call_encoded(
            encoded_image,
            prepared,
            latent_state=latent_state,
            timestep_index=timestep_index,
            recorder=recorder,
            offset_provider=offset_provider,
        )

    def single_call_encoded(
        self,
        encoded_image: Tensor,
        prepared: WanI2VPrepared,
        *,
        latent_state: Tensor,
        timestep_index: int,
        recorder: Optional[CrossAttentionRecorder] = None,
        offset_provider: Optional[OffsetProvider] = None,
    ) -> WanI2VSingleCallResult:
        """Encoded-image form of :meth:`single_call`."""
        if offset_provider is not None and recorder is None:
            with CrossAttentionRecorder(
                self.pipeline.model,
                detach=False,
                clone_detached=False,
                retain_records=False,
            ) as injection_recorder:
                return self.single_call_encoded(
                    encoded_image,
                    prepared,
                    latent_state=latent_state,
                    timestep_index=timestep_index,
                    recorder=injection_recorder,
                    offset_provider=offset_provider,
                )
        if encoded_image.device != self.pipeline.device:
            raise ValueError("encoded_image must already be on the pipeline device")
        if latent_state.shape != prepared.noise.shape:
            raise ValueError(
                "latent_state must match the prepared noise shape: "
                f"{tuple(latent_state.shape)} != {tuple(prepared.noise.shape)}"
            )
        if latent_state.device != self.pipeline.device:
            raise ValueError("latent_state must already be on the pipeline device")
        if encoded_image.ndim != 4 or encoded_image.shape[0] != latent_state.shape[0]:
            raise ValueError("encoded_image must be a four-dimensional Wan latent")
        if encoded_image.shape[2:] != latent_state.shape[2:]:
            raise ValueError("encoded_image and latent_state spatial shapes differ")

        pipeline = self.pipeline
        scheduler = self._scheduler()
        if timestep_index < 0 or timestep_index >= len(scheduler.timesteps):
            raise IndexError(
                f"timestep_index {timestep_index} outside [0, {len(scheduler.timesteps)})"
            )
        timestep_scalar = scheduler.timesteps[timestep_index]
        latent = (1.0 - prepared.mask2) * encoded_image + prepared.mask2 * latent_state
        timestep = torch.stack([timestep_scalar]).to(pipeline.device)
        temp = (prepared.mask2[0][:, ::2, ::2] * timestep).flatten()
        temp = torch.cat(
            [temp, temp.new_ones(prepared.seq_len - temp.size(0)) * timestep]
        ).unsqueeze(0)
        arg_cond = {"context": [prepared.context[0]], "seq_len": prepared.seq_len}
        arg_null = {"context": prepared.context_null, "seq_len": prepared.seq_len}
        autocast = (
            torch.amp.autocast("cuda", dtype=pipeline.param_dtype)
            if pipeline.device.type == "cuda"
            else nullcontext()
        )
        before = len(recorder.records) if recorder is not None else 0
        with autocast:
            cond_session = (
                recorder.session(
                    branch="conditional",
                    noise_id=str(self.spec.seed),
                    call_index=timestep_index,
                    offset_provider=offset_provider,
                )
                if recorder is not None
                else nullcontext()
            )
            with cond_session:
                pred_cond = pipeline.model([latent], t=temp, **arg_cond)[0]
            null_session = (
                recorder.session(
                    branch="unconditional",
                    noise_id=str(self.spec.seed),
                    call_index=timestep_index,
                    offset_provider=offset_provider,
                )
                if recorder is not None
                else nullcontext()
            )
            with null_session:
                pred_null = pipeline.model([latent], t=temp, **arg_null)[0]
            prediction = pred_null + self.spec.guide_scale * (pred_cond - pred_null)
        records = list(recorder.records[before:]) if recorder is not None else []
        return WanI2VSingleCallResult(
            prediction=prediction,
            latent_input=latent,
            records=records,
            timestep=float(timestep_scalar.detach()),
        )
