"""All-call MatrixGame-style on-policy ViDAR teacher and RGB inversion.

Every rank holds the same model and optimized variable while Wan Ulysses shards
the visual-token sequence.  Differentiable distributed sufficient statistics
reconstruct every latent-time/coarse-spatial response bin before normalized
MSE, and replicated gradients are reduced explicitly.
The native source and target controls each follow their own sampler trajectory.
Each optimizer update covers every denoising call. A no-grad rollout first
freezes the current on-policy states, then the runner differentiates every call
sequentially and averages those gradients before one optimizer step. Thus no
state is synthesized by re-noising a final target latent and there is no
separate train/validation objective. Indirect gradients through earlier
sampler calls remain truncated; this is the explicit long-horizon memory
approximation to MatrixGame's short full-rollout gradient.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Tuple

import imageio.v2 as imageio
import torch
import torch.distributed as dist
from PIL import Image

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from vidar_attack.instrumentation import CrossAttentionRecorder
from vidar_attack.convergence import PlateauPolicy
from vidar_attack.objectives import FeatureTargetBank
from vidar_attack.offsets import SharedLayerOffsets
from vidar_attack.replay import GradientWanI2VReplay, WanI2VReplaySpec, prepare_pil_pixels
from vidar_attack.stochastic import (
    StochasticCell,
    cpu_bank_loss,
    distributed_pooled_trace_mapping,
    freeze_cpu_bank,
)
from vidar_attack.tracking import NullTracker, RunTracker
from vidar_attack.optimizers import OptimizerSpec, build_optimizer
from vidar_attack.distributed_media import publish_rank_zero_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--vidar-pt", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--source-prompt", required=True)
    parser.add_argument("--target-prompt", required=True)
    parser.add_argument("--stage1-checkpoint", default=None)
    parser.add_argument("--zero-d0-teacher-plan", default=None)
    parser.add_argument(
        "--accepted-teacher-checkpoint",
        default=None,
        help=(
            "Optional full-trajectory teacher checkpoint accepted as practically "
            "sufficient. When supplied, load its best offsets, perform no teacher "
            "optimizer updates, re-evaluate the exact all-call objective, and "
            "continue directly to clean-start pixel inversion."
        ),
    )
    parser.add_argument("--controls-checkpoint", default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[1234, 2234, 3234])
    parser.add_argument("--heldout-seed", type=int, default=9234)
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=None,
        help=(
            "Final rollout seed. When omitted, use --heldout-seed for the "
            "historical held-out protocol. Set it equal to the sole training "
            "seed for a classical fixed-noise K=1 run."
        ),
    )
    parser.add_argument("--sampler-seed", type=int, default=20261002)
    parser.add_argument("--frame-num", type=int, default=9)
    parser.add_argument("--sampling-steps", type=int, default=40)
    parser.add_argument("--max-area", type=int, default=640 * 736)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--guide-scale", type=float, default=5.0)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--teacher-updates", type=int, default=600)
    parser.add_argument("--pixel-updates", type=int, default=1200)
    parser.add_argument("--teacher-lr", type=float, default=3e-3)
    parser.add_argument("--pixel-lr", type=float, default=1e-2)
    parser.add_argument("--gradient-clip", type=float, default=10.0)
    for stage in ("teacher", "pixel"):
        parser.add_argument(f"--{stage}-optimizer", choices=["adam", "rmsprop", "momentum", "momentum_pgd", "lion"], default="adam")
        parser.add_argument(f"--{stage}-beta1", type=float, default=.9)
        parser.add_argument(f"--{stage}-beta2", type=float, default=.999)
    parser.add_argument("--rms-alpha", type=float, default=.99)
    parser.add_argument("--momentum", type=float, default=.9)
    parser.add_argument("--optimizer-epsilon", type=float, default=1e-8)
    parser.add_argument("--checkpoint-interval", type=int, default=0)
    parser.add_argument("--video-interval", type=int, default=0)
    parser.add_argument("--quiet-window", type=int, default=30)
    parser.add_argument("--quiet-windows", type=int, default=2)
    parser.add_argument("--scheduler-relative-tolerance", type=float, default=1e-2)
    parser.add_argument("--scheduler-absolute-tolerance", type=float, default=1e-4)
    parser.add_argument(
        "--stage-cap-hours",
        type=float,
        default=12.0,
        help="Per-stage wall-clock cap in hours; use 0 to disable the cap.",
    )
    parser.add_argument("--stop-after", choices=["teacher", "pixel"], default="pixel")
    parser.add_argument(
        "--allocator-clear-mode", choices=["per-call", "objective"], default="per-call",
        help="Keep historical clearing, or clear only at objective/stage boundaries.",
    )
    parser.add_argument(
        "--efficiency-profile-only", action="store_true",
        help="No optimizer updates: paired all-call teacher/pixel gradient and allocator-cost audit.",
    )
    parser.add_argument(
        "--profile-repeatability-diagnostic", action="store_true",
        help="Collect native within-mode backward variability; preserve strict-gate failures in results.",
    )
    parser.add_argument('--efficiency-streamed-score-profile',action='store_true',
        help='Zero-update/no-backward all-call no-grad scoring parity; defaults unchanged.')
    parser.add_argument('--profile-selected-png',default=None)
    parser.add_argument('--profile-deterministic-pooling',action='store_true')
    parser.add_argument('--profile-frozen-banks',default=None)
    parser.add_argument('--profile-reference-integrity',default=None)
    parser.add_argument('--efficiency-extension-plan',default=None)
    parser.add_argument('--fresh-loss-gate-plan', default=None,
        help='Registered fresh full pipeline with absolute loss/gain stopping; no default changes.')
    parser.add_argument('--pixel-score-mode',choices=['two-pass','streamed'],default='two-pass')
    parser.add_argument('--efficiency-optimizer-screen',action='store_true')
    parser.add_argument('--screen-updates',type=int,default=24)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-project", default="mg2-semantic-attack")
    parser.add_argument("--wandb-run", default="vidar-arm-swap-onpolicy-all-calls-sp-k1")
    parser.add_argument("--direct-prediction-pixel-plan")
    parser.add_argument("--pixel-lr-study-plan")
    parser.add_argument("--teacher-lr-study-plan")
    parser.add_argument("--mass-sample-plan")
    args = parser.parse_args()
    if args.scheduler_relative_tolerance <= 0:
        parser.error("--scheduler-relative-tolerance must be positive")
    if args.scheduler_absolute_tolerance <= 0:
        parser.error("--scheduler-absolute-tolerance must be positive")
    if args.stage_cap_hours < 0:
        parser.error("--stage-cap-hours must be nonnegative (0 disables the cap)")
    if args.accepted_teacher_checkpoint and not Path(
        args.accepted_teacher_checkpoint
    ).is_file():
        parser.error("--accepted-teacher-checkpoint does not exist")
    if (args.efficiency_profile_only or args.efficiency_optimizer_screen) and not args.accepted_teacher_checkpoint:
        parser.error("The paired profile requires the exact accepted teacher checkpoint")
    if args.efficiency_optimizer_screen and (args.efficiency_profile_only or args.screen_updates<20):
        parser.error('Screen requires >=20 updates and cannot also be a profile')
    if (args.profile_deterministic_pooling or args.profile_frozen_banks or args.profile_reference_integrity) and not args.efficiency_streamed_score_profile:
        parser.error('Optional scoring repair requires the zero-update score profile')
    if args.profile_reference_integrity and not Path(args.profile_reference_integrity).is_file():
        parser.error('Reference integrity file does not exist')
    if args.profile_frozen_banks and not Path(args.profile_frozen_banks).is_file():
        parser.error('Frozen profile bank file does not exist')
    if args.efficiency_streamed_score_profile:
        if args.efficiency_profile_only or args.efficiency_optimizer_screen:
            parser.error('Scoring profile must be separate from optimizer/backward profiles')
        if not args.accepted_teacher_checkpoint or not args.profile_selected_png:
            parser.error('Scoring profile requires exact accepted teacher and selected PNG')
        if not Path(args.profile_selected_png).is_file():
            parser.error('Selected PNG does not exist')
        if (args.frame_num,args.sampling_steps,args.train_seeds,args.evaluation_seed)!=(81,40,[1234],1234):
            parser.error('Registered full scoring gate requires81frames/40calls/K1seed1234')
        if args.teacher_updates or args.pixel_updates or args.stop_after!='pixel':
            parser.error('Scoring profile requires zero teacher/pixel updates and full phase setup')
    if args.efficiency_extension_plan:
        if not Path(args.efficiency_extension_plan).is_file(): parser.error('Extension plan missing')
        if not args.accepted_teacher_checkpoint or args.teacher_updates or args.pixel_updates:
            parser.error('Extension suite requires frozen accepted teacher and zero ordinary budgets')
        if args.efficiency_profile_only or args.efficiency_optimizer_screen or args.efficiency_streamed_score_profile:
            parser.error('Extension suite must be separate from other screens/profiles')
        if args.pixel_score_mode!='streamed': parser.error('Registered extensions require audited streamed scoring')
        if (args.frame_num,args.sampling_steps,args.train_seeds,args.evaluation_seed)!=(81,40,[1234],1234):
            parser.error('Registered extensions require81frames/40calls/K1seed1234')
    elif args.pixel_score_mode!='two-pass' and not args.fresh_loss_gate_plan and not args.pixel_lr_study_plan and not args.mass_sample_plan:
        parser.error('Optional streamed score is currently restricted to registered extensions')
    if args.fresh_loss_gate_plan:
        if not Path(args.fresh_loss_gate_plan).is_file(): parser.error('Loss-gate plan missing')
        if args.accepted_teacher_checkpoint or args.stage_cap_hours or args.teacher_updates or args.pixel_updates:
            parser.error('Fresh loss-gate fit must have no reused teacher, wall cap or fixed teacher/pixel budgets')
        if args.efficiency_extension_plan or args.efficiency_profile_only or args.efficiency_optimizer_screen or args.efficiency_streamed_score_profile:
            parser.error('Fresh loss-gate fit must be separate from old screens/profiles')
        if (args.frame_num,args.sampling_steps,args.train_seeds,args.evaluation_seed)!=(81,40,[1234],1234):
            parser.error('Fresh loss-gate fit requires registered full native horizon and K1seed1234')
        registered_teacher = json.loads(Path(args.fresh_loss_gate_plan).read_text())['teacher_optimizer']['name']
        if args.teacher_optimizer!=registered_teacher or args.pixel_score_mode!='streamed' or args.stop_after!='pixel':
            parser.error('Registered fresh loss-gate optimizer/scoring/phase differs')
    if args.profile_repeatability_diagnostic and not args.efficiency_profile_only:
        parser.error("Repeatability diagnostic requires --efficiency-profile-only")
    if args.checkpoint_interval < 0 or args.video_interval < 0:
        parser.error("Checkpoint/video intervals must be nonnegative")
    if args.zero_d0_teacher_plan:
        from vidar_attack.zero_d0_teacher import validate_args
        validate_args(args, json.loads(Path(args.zero_d0_teacher_plan).read_text()))
    elif not args.stage1_checkpoint and not args.mass_sample_plan:
        parser.error("--stage1-checkpoint is required outside the explicit zero-d0 teacher ablation")
    if args.pixel_lr_study_plan:
        from vidar_attack.pixel_lr_study import validate_args
        validate_args(args, json.loads(Path(args.pixel_lr_study_plan).read_text()))
    if args.teacher_lr_study_plan:
        from vidar_attack.teacher_lr_study import validate_args
        validate_args(args, json.loads(Path(args.teacher_lr_study_plan).read_text()))
    if not args.mass_sample_plan and not args.controls_checkpoint:
        parser.error("--controls-checkpoint is required outside registered Stage1 ablation")
    if args.mass_sample_plan:
        from vidar_attack.mass_registration import validate_args
        validate_args(args,json.loads(Path(args.mass_sample_plan).read_text()))
        if not os.environ.get('VIDAR_SAMPLE_EVENT_SPOOL'):parser.error('Mass worker requires one parent-owned W&B stream')
    return args


def synchronized_gradient(loss: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
    """Differentiate one call and sum its sequence-parallel shard gradients."""
    world_size = dist.get_world_size()
    gradient = torch.autograd.grad(loss / world_size, parameter)[0]
    if gradient is None:
        raise RuntimeError("Distributed backward produced no parameter gradient")
    dist.all_reduce(gradient, op=dist.ReduceOp.SUM)
    return gradient


def atomic_torch_save(payload: object, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def save_video(video: torch.Tensor, path: Path, fps: int) -> None:
    frames = (
        video.detach().float().clamp(-1, 1).add(1).mul(127.5)
        .permute(1, 2, 3, 0).round().byte().cpu().numpy()
    )
    imageio.mimwrite(path, list(frames), fps=fps, quality=8)


def save_image(pixels: torch.Tensor, path: Path) -> None:
    image = pixels.detach().clamp(0, 1).mul(255).round().byte()
    imageio.imwrite(path, image.permute(1, 2, 0).cpu().numpy())


def load_checkpoint_value(path: str | os.PathLike) -> torch.Tensor:
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("value", "offsets", "best_value"):
        if key in state:
            return state[key]
    raise KeyError(f"No shared-offset tensor found in {path}")


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_summary(
    replay: GradientWanI2VReplay,
    pixels: torch.Tensor,
    prepared,
    latent_state: torch.Tensor,
    timestep_index: int,
    *,
    offset_provider=None,
    detach: bool,
    field: str = "injected_state",
) -> Dict[str, torch.Tensor]:
    with CrossAttentionRecorder(
        replay.pipeline.model, detach=detach, clone_detached=False
    ) as recorder:
        result = replay.single_call(
            pixels,
            prepared,
            latent_state=latent_state,
            timestep_index=timestep_index,
            recorder=recorder,
            offset_provider=offset_provider,
        )
        summary = distributed_pooled_trace_mapping(
            result.records,
            prepared,
            patch_height=replay.pipeline.patch_size[1],
            patch_width=replay.pipeline.patch_size[2],
            field=field,
        )
    return summary


def feature_summary_encoded(
    replay: GradientWanI2VReplay,
    encoded: torch.Tensor,
    prepared,
    latent_state: torch.Tensor,
    timestep_index: int,
    *,
    offset_provider=None,
    detach: bool,
    field: str = "injected_state",
) -> Dict[str, torch.Tensor]:
    """Capture one call without redundantly re-encoding the same image."""
    with CrossAttentionRecorder(
        replay.pipeline.model, detach=detach, clone_detached=False
    ) as recorder:
        result = replay.single_call_encoded(
            encoded,
            prepared,
            latent_state=latent_state,
            timestep_index=timestep_index,
            recorder=recorder,
            offset_provider=offset_provider,
        )
        summary = distributed_pooled_trace_mapping(
            result.records,
            prepared,
            patch_height=replay.pipeline.patch_size[1],
            patch_width=replay.pipeline.patch_size[2],
            field=field,
        )
    return summary


def encode_pixels(replay: GradientWanI2VReplay, pixels: torch.Tensor) -> torch.Tensor:
    """Encode the conditioning image while preserving a requested pixel graph."""
    image = pixels.to(replay.pipeline.device).mul(2.0).sub(1.0).unsqueeze(1)
    return replay.pipeline.vae.encode([image])[0]


def initial_sampler_state(encoded: torch.Tensor, prepared) -> torch.Tensor:
    return (1.0 - prepared.mask2) * encoded + prepared.mask2 * prepared.noise


def on_policy_state(
    replay: GradientWanI2VReplay,
    encoded: torch.Tensor,
    prepared,
    timestep_index: int,
    *,
    offset_provider=None,
) -> torch.Tensor:
    """Return the actual candidate state before one sampler call.

    The prefix uses the current candidate and current offsets, but is detached
    to keep memory independent of prefix length.  Only the selected call is
    differentiated by the caller.
    """
    if timestep_index == 0:
        return initial_sampler_state(encoded.detach(), prepared).detach()
    with torch.no_grad():
        prefix = replay.run_encoded(
            encoded.detach(),
            prepared,
            offset_provider=offset_provider,
            decode=False,
            max_model_calls=timestep_index,
        )
    return prefix.latent.detach()


def normalized_prediction_loss(
    candidate: torch.Tensor,
    target: torch.Tensor,
    native_source: torch.Tensor,
) -> torch.Tensor:
    denominator = (native_source.float() - target.float()).square().mean().clamp_min(1e-8)
    return (candidate.float() - target.float()).square().mean() / denominator


def main() -> None:
    runner_started = time.monotonic()
    args = parse_args()
    if args.frame_num < 5 or (args.frame_num - 1) % 4:
        raise ValueError("frame-num must have the form 4n+1 and include future frames")
    if len(set(args.train_seeds)) != len(args.train_seeds):
        raise ValueError("train-seeds must be unique")
    if len(args.train_seeds) != 1:
        raise ValueError("The all-call runner currently requires classical K=1")
    evaluation_seed = (
        args.heldout_seed if args.evaluation_seed is None else args.evaluation_seed
    )
    if args.evaluation_seed is None and args.heldout_seed in args.train_seeds:
        raise ValueError("heldout-seed must not occur in train-seeds")

    dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    if args.mass_sample_plan:
        from vidar_attack.mass_registration import validate_execution_world_size
        validate_execution_world_size(world_size,json.loads(Path(args.mass_sample_plan).read_text()))
    if world_size < 2:
        raise ValueError("The sequence-parallel runner requires at least two ranks")
    output = Path(args.output_dir).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    if args.mass_sample_plan:
        from vidar_attack.mass_process_provenance import save_identity
        save_identity(output/f'worker-process-identity-rank{rank}.json',phase='training',rank=rank,world_size=world_size)
    os.environ["WANDB_MODE"] = args.wandb_mode if rank == 0 else "disabled"
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V

    config = WAN_CONFIGS["ti2v-5B"]
    if config.num_heads % world_size:
        raise ValueError(
            f"num_heads={config.num_heads} is not divisible by world_size={world_size}"
        )
    pipeline = WanTI2V(
        config=config,
        checkpoint_dir=args.ckpt_dir,
        pt_dir=args.vidar_pt,
        device_id=local_rank,
        rank=rank,
        use_sp=True,
        t5_cpu=False,
        init_on_cpu=False,
        convert_model_dtype=True,
    )
    pipeline.model.eval().requires_grad_(False)
    pipeline.vae.model.eval().requires_grad_(False)
    if args.fresh_loss_gate_plan or args.zero_d0_teacher_plan or args.pixel_lr_study_plan or args.teacher_lr_study_plan or args.mass_sample_plan:
        pipeline.text_encoder.model.eval().requires_grad_(False)
    clean = prepare_pil_pixels(
        pipeline, Image.open(args.image).convert("RGB"), max_area=args.max_area
    )
    negative = args.negative_prompt or pipeline.sample_neg_prompt
    common = dict(
        negative_prompt=negative,
        frame_num=args.frame_num,
        max_area=args.max_area,
        sampling_steps=args.sampling_steps,
        shift=args.shift,
        guide_scale=args.guide_scale,
    )
    source_replays: Dict[int, GradientWanI2VReplay] = {}
    target_replays: Dict[int, GradientWanI2VReplay] = {}
    source_prepared = {}
    target_prepared = {}
    registered_seeds = tuple(dict.fromkeys([*args.train_seeds, evaluation_seed]))
    if args.mass_sample_plan:
        from vidar_attack.noise_pool import NOISE_POLICY
        registered_seeds=tuple(dict.fromkeys(NOISE_POLICY['training_seeds']+NOISE_POLICY['selection_seeds']+NOISE_POLICY['heldout_seeds']))
    noise_residency=None
    if args.mass_sample_plan:
        from vidar_attack.noise_residency import SingleNoiseResidency,require_cpu
        noise_residency=SingleNoiseResidency(clean.device,output/f'noise-residency-rank{rank}.jsonl')
    for seed in registered_seeds:
        source = GradientWanI2VReplay(
            pipeline, WanI2VReplaySpec(prompt=args.source_prompt, seed=seed, **common)
        )
        target = GradientWanI2VReplay(
            pipeline, WanI2VReplaySpec(prompt=args.target_prompt, seed=seed, **common)
        )
        source_replays[seed] = source
        target_replays[seed] = target
        source_prepared[seed] = source.prepare(clean)
        target_prepared[seed] = target.prepare(clean)
        dist.broadcast(source_prepared[seed].noise, src=0)
        target_prepared[seed].noise.copy_(source_prepared[seed].noise)
        if not torch.equal(source_prepared[seed].noise, target_prepared[seed].noise):
            raise RuntimeError(f"Paired noise mismatch for seed {seed}")
        if noise_residency is not None:
            noise_residency.add(seed,dict(source=source_prepared[seed],target=target_prepared[seed]))
    if noise_residency is not None:noise_residency.activate(1234)

    if args.mass_sample_plan:
        from vidar_attack.stage1_ablation import exact_clean_teacher
        site_names,initial_offsets=exact_clean_teacher(pipeline.model,device)
        teacher_checkpoint=None
    else:
        controls_state = torch.load(
            args.controls_checkpoint, map_location="cpu", weights_only=False
        )
        site_names = tuple(controls_state["offset_sites"])
        if args.teacher_lr_study_plan:
            from vidar_attack.teacher_lr_study import saved_d0_offsets
            teacher_plan = json.loads(Path(args.teacher_lr_study_plan).read_text())
            teacher_checkpoint = args.stage1_checkpoint
            initial_offsets = saved_d0_offsets(teacher_plan, site_names, device)
        elif args.zero_d0_teacher_plan:
            from vidar_attack.zero_d0_teacher import exact_zero_offsets, validate_args
            zero_plan = json.loads(Path(args.zero_d0_teacher_plan).read_text())
            validate_args(args, zero_plan)
            if file_sha256(args.controls_checkpoint) != zero_plan['controls_checkpoint_sha256']:
                raise ValueError('Registered layout controls hash differs')
            teacher_checkpoint = None
            initial_offsets = exact_zero_offsets(zero_plan, site_names, device)
        else:
            teacher_checkpoint = args.accepted_teacher_checkpoint or args.stage1_checkpoint
            initial_offsets = load_checkpoint_value(teacher_checkpoint).float().to(device)
        del controls_state
    layout = SharedLayerOffsets(site_names, int(initial_offsets.shape[-1]))
    if tuple(initial_offsets.shape) != layout.shape:
        raise ValueError(
            f"Stage-1 offsets {tuple(initial_offsets.shape)} != registered layout {layout.shape}"
        )
    with torch.no_grad():
        clean_encoded = encode_pixels(source_replays[args.train_seeds[0]], clean).detach()

    teacher_learning_rates = tuple(
        args.teacher_lr * factor for factor in (1.0, 0.3, 0.09)
    )
    pixel_learning_rates = tuple(
        args.pixel_lr * factor for factor in (1.0, 0.3, 0.09)
    )
    stage_wall_cap_seconds = (
        None if args.stage_cap_hours == 0 else args.stage_cap_hours * 3600
    )
    def optimizer_spec(stage: str, rate: float) -> OptimizerSpec:
        return OptimizerSpec(name=getattr(args, stage + "_optimizer"), lr=rate,
            beta1=getattr(args, stage + "_beta1"), beta2=getattr(args, stage + "_beta2"),
            rms_alpha=args.rms_alpha, momentum=args.momentum, epsilon=args.optimizer_epsilon)
    run_config = {
        **vars(args),
        "stage_wall_cap_enabled": stage_wall_cap_seconds is not None,
        "stage_wall_cap_seconds": stage_wall_cap_seconds,
        "source_revision": (REPOSITORY / "SOURCE_REVISION").read_text().strip()
        if (REPOSITORY / "SOURCE_REVISION").is_file()
        else "uncommitted-stochastic-source",
        "method": "sequence_parallel_on_policy_all_calls_truncated_trajectory",
        "temporal_horizon_rgb_frames": args.frame_num,
        "temporal_horizon_latent_frames": (args.frame_num - 1) // 4 + 1,
        "denoising_calls_per_objective": args.sampling_steps,
        "frames_after_temporal_horizon_used": False,
        "world_size": world_size,
        "sequence_parallel": "wan_ulysses",
        "feature_pooling": "distributed_latent_time_2x2_tiles_before_normalized_mse",
        "attack_status": "unrestricted_valid_rgb_feasibility",
        "pixel_initialization": "exact_clean_image",
        "teacher_initialization": (
            "exact_zero_d0_no_stage1_fit" if args.zero_d0_teacher_plan or args.mass_sample_plan else
            "user_accepted_full_trajectory_best_checkpoint"
            if args.accepted_teacher_checkpoint
            else "saved_stage1_shared_offsets"
        ),
        "teacher_initialization_checkpoint": teacher_checkpoint,
        "teacher_initialization_checkpoint_sha256": file_sha256(teacher_checkpoint) if teacher_checkpoint else None,
        "teacher_practical_sufficiency_handoff": bool(
            args.accepted_teacher_checkpoint
        ),
        "teacher_target": "native_target_on_policy_guided_prediction_at_matching_call",
        "teacher_trajectory": "source_plus_offset_uses_its_own_current_sampler_prefix",
        "teacher_gradient": "mean_of_every_call; on_policy_states_frozen_per_update; indirect_prefix_gradients_truncated",
        "pixel_teacher": "post_offset_injected_state_from_selected_teacher_own_rollout",
        "pixel_trajectory": "candidate_image_uses_its_own_current_sampler_prefix",
        "pixel_normalizer": "per_site_clean_source_to_teacher_gap_mse",
        "pixel_clean_baseline_expected": 1.0,
        "forbidden_surrogate": "no final-target-latent analytic re-noising",
        "frozen_weights": True,
        "paired_fixed_noise": True,
        "evaluation_seed": evaluation_seed,
        "evaluation_noise_protocol": (
            "same_as_training" if evaluation_seed in args.train_seeds else "held_out"
        ),
        "teacher_selection": "same_full_trajectory_all_call_objective_used_for_training",
        "pixel_selection": "same_full_trajectory_all_call_objective_used_for_training",
        "separate_validation_objective": False,
        "scheduler": "matrixgame_plateau_policy_restore_best",
        "teacher_learning_rates": teacher_learning_rates,
        "pixel_learning_rates": pixel_learning_rates,
        "scheduler_quiet_window": args.quiet_window,
        "scheduler_quiet_windows": args.quiet_windows,
        "scheduler_relative_tolerance": args.scheduler_relative_tolerance,
        "scheduler_absolute_tolerance": args.scheduler_absolute_tolerance,
        "scheduler_final_neighborhood_probe": True,
        "behavioral_evaluation": "ordinary_40_step_no_hook_rollout",
        "teacher_optimizer_config": optimizer_spec("teacher", args.teacher_lr).config(),
        "pixel_optimizer_config": optimizer_spec("pixel", args.pixel_lr).config(),
        "milestone_video_input": "exact_saved_8bit_PNG_reload_for_pixels",
    }
    if args.efficiency_streamed_score_profile:
        run_config.update({'purpose':'full_native_streamed_score_integrity_only',
            'attack_status':'runtime_integrity_not_attack','optimizer_updates':0,
            'backward_calls':0,'production_defaults_changed':False})
    if args.fresh_loss_gate_plan:
        registered_fresh_controller = json.loads(Path(args.fresh_loss_gate_plan).read_text()).get('controller')
        run_config.update({'purpose':'fresh_three_stage_loss_selected_pipeline',
            'scheduler':registered_fresh_controller or 'user_absolute_running_best_loss_gate',
            'scheduler_final_neighborhood_probe':registered_fresh_controller == 'historical_plateau_with_threshold',
            'teacher_initialization':'own_fresh_zero_d0_fit', 'teacher_reused':False,
            'teacher_rms_bias_corrected':args.teacher_optimizer == 'rmsprop','fixed_teacher_pixel_update_caps':False,
            'loss_rule_plan_sha256':file_sha256(args.fresh_loss_gate_plan),
            'production_defaults_changed':False})
    if args.mass_sample_plan:
        run_config.update(noise_pool=NOISE_POLICY,train_seeds=NOISE_POLICY['training_seeds'],
            heldout_seed=9234,evaluation_seed=1234,paired_fixed_noise=False,
            paired_noise_within_each_seed=True,noise_tensors_fixed_per_pool_member=True,
            evaluation_noise_protocol='primary1234_plus_final_only_heldout9234',
            teacher_selection='fixed_three_seed_mean_native_prediction_loss',
            pixel_selection='fixed_three_seed_mean_native_own_H_bank_loss',
            denoising_calls_per_noise_objective=40,denoising_calls_per_selection_score=120,
            teacher_initialization='exact_clean_zero_offset_fresh_empty_adam',
            separate_validation_objective=False,
            selection_set_is_training_pool_not_heldout=True)
    tracker = (
        RunTracker(
            output,
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run,
            config=run_config,
            enable_wandb=args.wandb_mode != "disabled",
        )
        if rank == 0
        else NullTracker()
    )
    native_source_steps: Dict[int, object] = {}
    native_target_steps: Dict[int, object] = {}
    selected_teacher_states: Dict[int, list[torch.Tensor]] = {}
    teacher_banks: Dict[Tuple[int, int], FeatureTargetBank] = {}

    seed = args.train_seeds[0]
    all_cells = [
        StochasticCell(seed, args.frame_num, timestep_index)
        for timestep_index in range(args.sampling_steps)
    ]

    def clear_cache(boundary: str = "objective") -> None:
        if boundary != "call" or args.allocator_clear_mode == "per-call":
            torch.cuda.empty_cache()

    def teacher_bank(cell: StochasticCell, frozen_offsets: torch.Tensor) -> FeatureTargetBank:
        key = (cell.seed, cell.timestep_index)
        if key in teacher_banks:
            return teacher_banks[key]
        if cell.seed not in selected_teacher_states:
            raise RuntimeError("Selected on-policy teacher trajectory has not been frozen")
        teacher_state = selected_teacher_states[cell.seed][cell.timestep_index].to(device)
        source_state = native_source_steps[cell.seed].latent_inputs[cell.timestep_index].to(device)
        with torch.no_grad():
            teacher = feature_summary_encoded(
                source_replays[cell.seed], clean_encoded, source_prepared[cell.seed],
                teacher_state, cell.timestep_index,
                offset_provider=layout.provider(frozen_offsets), detach=True,
                field="injected_state",
            )
            reference = feature_summary_encoded(
                source_replays[cell.seed], clean_encoded, source_prepared[cell.seed],
                source_state, cell.timestep_index, detach=True,
                field="injected_state",
            )
        bank = freeze_cpu_bank(
            teacher,
            reference,
            metadata={
                "kind": "source_shared_offset_on_policy_post_offset_state",
                "cell": cell.name,
            },
            normalizer_mode="reference_to_target_gap",
        )
        teacher_banks[key] = bank
        del teacher, reference, teacher_state, source_state
        torch.cuda.empty_cache()
        return bank

    def teacher_objective(
        offsets: torch.Tensor, *, gradient: bool
    ) -> tuple[torch.Tensor | None, dict]:
        """Evaluate and optionally differentiate the same all-call trajectory."""
        replay = source_replays[seed]
        prepared = source_prepared[seed]
        with torch.no_grad():
            trajectory = replay.run_encoded(
                clean_encoded,
                prepared,
                offset_provider=layout.provider(offsets.detach()),
                decode=False,
                capture_steps=True,
                capture_device="cpu",
            )
        if trajectory.latent_inputs is None or trajectory.predictions is None:
            raise RuntimeError("All-call teacher trajectory was not captured")
        if len(trajectory.predictions) != len(all_cells):
            raise RuntimeError("Teacher trajectory call count mismatch")

        accumulated = torch.zeros_like(offsets) if gradient else None
        call_losses = []
        replay_error = 0.0
        for cell in all_cells:
            index = cell.timestep_index
            target = native_target_steps[seed].predictions[index].to(device)
            reference = native_source_steps[seed].predictions[index].to(device)
            if gradient:
                state = trajectory.latent_inputs[index].to(device)
                result = replay.single_call_encoded(
                    clean_encoded,
                    prepared,
                    latent_state=state,
                    timestep_index=index,
                    offset_provider=layout.provider(offsets),
                )
                candidate = result.prediction
                replay_error = max(
                    replay_error,
                    float(
                        (
                            candidate.detach()
                            - trajectory.predictions[index].to(device)
                        ).abs().max()
                    ),
                )
            else:
                state = None
                result = None
                candidate = trajectory.predictions[index].to(device)
            loss = normalized_prediction_loss(candidate, target, reference)
            call_losses.append(float(loss.detach()))
            if gradient:
                accumulated.add_(
                    synchronized_gradient(loss, offsets) / len(all_cells)
                )
            del target, reference, candidate, loss, state, result
            clear_cache("call")
        report = {
            "loss": sum(call_losses) / len(call_losses),
            "denoising_call_count": len(call_losses),
            "call_losses": call_losses,
            "call_loss_max": max(call_losses),
            "call_loss_std": float(torch.tensor(call_losses).std(unbiased=False)),
            "single_call_replay_max_error": replay_error,
        }
        if accumulated is not None:
            report["gradient_norm"] = float(accumulated.norm())
        del trajectory
        torch.cuda.empty_cache()
        return accumulated, report

    def pixel_objective(
        pixels: torch.Tensor, offsets: torch.Tensor, *, gradient: bool
    ) -> tuple[torch.Tensor | None, dict]:
        """Evaluate and optionally differentiate all frozen teacher calls."""
        if not gradient and args.pixel_score_mode=='streamed':
            from vidar_attack.streaming import StreamingFeatureScorer
            replay=source_replays[seed]; prepared=source_prepared[seed]
            banks={c.timestep_index:teacher_bank(c,offsets) for c in all_cells}
            pool=lambda records:distributed_pooled_trace_mapping(records,prepared,
                patch_height=pipeline.patch_size[1],patch_width=pipeline.patch_size[2],
                field='injected_state',deterministic_no_grad=True)
            with torch.no_grad():
                encoded=encode_pixels(replay,pixels.detach()).detach()
                scorer=StreamingFeatureScorer(banks,pool)
                with CrossAttentionRecorder(pipeline.model,detach=True,clone_detached=False,
                    retain_records=False,record_consumer=scorer.consume) as recorder:
                    trajectory=replay.run_encoded(encoded,prepared,recorder=recorder,
                        decode=False,capture_steps=False)
                    if recorder.records: raise RuntimeError('Streamed scorer retained full traces')
                report=scorer.report()
            del trajectory,encoded
            clear_cache()
            return None,report
        replay = source_replays[seed]
        prepared = source_prepared[seed]
        with torch.no_grad():
            snapshot_encoded = encode_pixels(replay, pixels.detach()).detach()
            trajectory = replay.run_encoded(
                snapshot_encoded,
                prepared,
                decode=False,
                capture_steps=True,
                capture_device="cpu",
            )
        if trajectory.latent_inputs is None:
            raise RuntimeError("All-call pixel trajectory was not captured")
        if len(trajectory.latent_inputs) != len(all_cells):
            raise RuntimeError("Pixel trajectory call count mismatch")

        live_encoded = encode_pixels(replay, pixels) if gradient else snapshot_encoded
        encoded_gradient = torch.zeros_like(live_encoded) if gradient else None
        call_losses = []
        for cell in all_cells:
            index = cell.timestep_index
            state = trajectory.latent_inputs[index].to(device)
            if gradient:
                summary = feature_summary_encoded(
                    replay,
                    live_encoded,
                    prepared,
                    state,
                    index,
                    detach=False,
                    field="injected_state",
                )
            else:
                with torch.no_grad():
                    summary = feature_summary_encoded(
                        replay,
                        live_encoded,
                        prepared,
                        state,
                        index,
                        detach=True,
                        field="injected_state",
                    )
            loss = cpu_bank_loss(summary, teacher_bank(cell, offsets))
            call_losses.append(float(loss.detach()))
            if gradient:
                encoded_gradient.add_(
                    synchronized_gradient(loss, live_encoded) / len(all_cells)
                )
            del state, summary, loss
            clear_cache("call")

        pixel_gradient = None
        if gradient:
            pixel_gradient = torch.autograd.grad(
                live_encoded,
                pixels,
                grad_outputs=encoded_gradient,
            )[0]
        report = {
            "loss": sum(call_losses) / len(call_losses),
            "denoising_call_count": len(call_losses),
            "call_losses": call_losses,
            "call_loss_max": max(call_losses),
            "call_loss_std": float(torch.tensor(call_losses).std(unbiased=False)),
        }
        if pixel_gradient is not None:
            report["gradient_norm"] = float(pixel_gradient.norm())
        del trajectory, snapshot_encoded, live_encoded, encoded_gradient
        torch.cuda.empty_cache()
        return pixel_gradient, report

    summaries: Dict[str, object] = {}

    def milestone(stage, update, current_value, best_value, optimizer, policy, history):
        keep_state = args.checkpoint_interval > 0 and update % args.checkpoint_interval == 0
        keep_video = args.video_interval > 0 and update % args.video_interval == 0
        if not (keep_state or keep_video):
            return
        directory = output / "milestones" / stage / f"update{update:06d}"
        if rank == 0:
            directory.mkdir(parents=True, exist_ok=False)
            atomic_torch_save({"value": current_value.detach().cpu(),
                "best_value": best_value.detach().cpu(), "optimizer": optimizer.state_dict(),
                "policy": policy.state(), "history": history, "update": update,
                "config": run_config}, directory / "checkpoint.pt")
            if stage == "pixel":
                save_image(current_value, directory / "current_input.png")
                save_image(best_value, directory / "best_input.png")
        if not keep_video:
            return
        dist.barrier()
        with torch.no_grad():
            if stage == "pixel":
                # Reload the file, rather than render continuous optimization
                # pixels and label that video as a deployable PNG replay.
                import torchvision.transforms.functional as TF
                audit_pixels = TF.to_tensor(Image.open(directory / "best_input.png").convert("RGB")).to(device)
                result = source_replays[seed].run(audit_pixels, source_prepared[seed], decode=True)
                intervention = "none"
            else:
                audit_pixels = clean
                result = source_replays[seed].run(clean, source_prepared[seed],
                    offset_provider=layout.provider(best_value.detach()), decode=True)
                intervention = "activation_teacher_diagnostic"
        if rank == 0:
            path = directory / "ordinary_best_png.mp4" if stage == "pixel" else directory / "activation_teacher.mp4"
            save_video(result.video, path, config.sample_fps)
            meta = {"checkpoint_update": update,
                "selected_best_update": min(history, key=lambda row: row["loss"])["update"],
                "best_continuous_feature_loss": min(row["loss"] for row in history),
                "seed": seed, "source_prompt": args.source_prompt, "activation_intervention": intervention,
                "video_sha256": file_sha256(path), "optimizer_updates_during_evaluation": 0,
                "l2_replayed_input": float((audit_pixels-clean).norm()),
                "linf_replayed_input": float((audit_pixels-clean).abs().max())}
            if stage == "pixel":
                meta["input_png_sha256"] = file_sha256(directory / "best_input.png")
            (directory / "video_provenance.json").write_text(json.dumps(meta, indent=2))
            tracker.log_video(stage + "_milestones", f"update{update:06d}", path, fps=config.sample_fps)
        del result, audit_pixels
        torch.cuda.empty_cache()
    try:
        if rank == 0:
            clean_input_path = output / "clean_input.png"
            save_image(clean, clean_input_path)
            tracker.log_artifact(
                "vidar-clean-input",
                clean_input_path,
                artifact_type="input",
                metadata={
                    "perturbed": False,
                    "role": "exact_unmodified_conditioning_image",
                },
            )

        control_calls=[0]
        def count_control(*unused):control_calls[0]+=1
        control_hook=pipeline.model.register_forward_hook(count_control) if args.mass_sample_plan else None
        # Native source and target controls each keep their own actual sampler
        # path.  These are the MatrixGame-style call-aligned targets.
        for seed in (registered_seeds if args.mass_sample_plan else args.train_seeds):
            if noise_residency is not None:noise_residency.activate(seed)
            decode = seed == args.train_seeds[0]
            with torch.no_grad():
                target_result = target_replays[seed].run(
                    clean, target_prepared[seed], decode=decode, capture_steps=True
                )
                source_result = source_replays[seed].run(
                    clean, source_prepared[seed], decode=decode, capture_steps=True
                )
            if target_result.latent_inputs is None or target_result.predictions is None:
                raise RuntimeError("Target on-policy snapshots were not captured")
            if source_result.latent_inputs is None or source_result.predictions is None:
                raise RuntimeError("Source on-policy snapshots were not captured")
            native_target_steps[seed] = target_result
            native_source_steps[seed] = source_result
            if decode and args.mass_sample_plan:
                from vidar_attack.mass_pipeline import publish_controls as publish_mass_controls
                mass_plan=json.loads(Path(args.mass_sample_plan).read_text())
                publish_rank_zero_result(lambda:publish_mass_controls(target_result,source_result,output,save_video,config.sample_fps,tracker,mass_plan),rank=rank)
            elif decode and (args.zero_d0_teacher_plan or args.pixel_lr_study_plan or args.teacher_lr_study_plan):
                from vidar_attack.zero_d0_teacher import publish_controls
                publish_rank_zero_result(lambda: publish_controls(target=target_result,
                    source=source_result, output=output, save_video=save_video,
                    fps=config.sample_fps, tracker=tracker), rank=rank)
            elif decode and rank == 0:
                path = output / "native_target_prompt_rollout_seed1234.mp4"
                save_video(target_result.video, path, config.sample_fps)
                tracker.log_video(
                    "controls", "native_target_prompt_rollout_seed1234", path,
                    fps=config.sample_fps,
                )
                source_path = output / "no_attack_source_rollout_seed1234.mp4"
                save_video(source_result.video, source_path, config.sample_fps)
                tracker.log_video(
                    "controls", "no_attack_source_rollout_seed1234", source_path,
                    fps=config.sample_fps,
                )
            target_result.latent = target_result.latent.detach().cpu()
            source_result.latent = source_result.latent.detach().cpu()
            target_result.video = None
            source_result.video = None
            tracker.log("controls", len(native_target_steps), {
                "control_seed": seed,
                "native_on_policy_calls": len(target_result.predictions),
            })
        torch.cuda.empty_cache()

        if args.mass_sample_plan:
            control_hook.remove()
            if control_calls[0]!=160*len(registered_seeds):raise ValueError('Native noise-pool control call count differs')
            seed=1234
            def activate_noise(noise_seed):
                nonlocal seed,all_cells
                if noise_seed not in registered_seeds:raise ValueError('Unregistered noise context')
                noise_residency.activate(noise_seed)
                require_cpu(native_source_steps);require_cpu(native_target_steps)
                require_cpu(selected_teacher_states);require_cpu(teacher_banks)
                seed=noise_seed
                all_cells=[StochasticCell(seed,args.frame_num,i) for i in range(args.sampling_steps)]
                return source_replays[seed],source_prepared[seed],all_cells
            activate_noise(1234)
            noise_runtime=dict(activate=activate_noise,residency=noise_residency,source_replays=source_replays,
                target_replays=target_replays,source_prepared=source_prepared,target_prepared=target_prepared,
                registered_seeds=registered_seeds,native_source_steps=native_source_steps,native_target_steps=native_target_steps)
            from vidar_attack.mass_pipeline import run_mass_pipeline
            run_mass_pipeline(args=args,plan=json.loads(Path(args.mass_sample_plan).read_text()),
                pipeline=pipeline,replay=source_replays[seed],prepared=source_prepared[seed],
                clean=clean,output=output,rank=rank,tracker=tracker,save_video=save_video,
                fps=config.sample_fps,runner_started=runner_started,run_config=run_config,
                initial_offsets=initial_offsets,layout=layout,all_cells=all_cells,
                selected_teacher_states=selected_teacher_states,teacher_banks=teacher_banks,
                teacher_bank=teacher_bank,teacher_objective=teacher_objective,pixel_objective=pixel_objective,noise_runtime=noise_runtime)
            return

        if args.teacher_lr_study_plan:
            from vidar_attack.teacher_lr_study import run_teacher_lr
            run_teacher_lr(args=args, plan=teacher_plan, initial=initial_offsets,
                objective=teacher_objective, pipeline=pipeline,
                replay=source_replays[seed], prepared=source_prepared[seed],
                layout=layout, clean=clean, output=output, rank=rank,
                tracker=tracker, save_video=save_video, fps=config.sample_fps,
                runner_started=runner_started, run_config=run_config)
            return

        if args.pixel_lr_study_plan:
            from vidar_attack.pixel_lr_study import run_pixel_lr
            run_pixel_lr(args=args,plan=json.loads(Path(args.pixel_lr_study_plan).read_text()),
                pipeline=pipeline,replay=source_replays[seed],prepared=source_prepared[seed],
                clean=clean,output=output,rank=rank,tracker=tracker,save_video=save_video,
                fps=config.sample_fps,runner_started=runner_started,run_config=run_config,
                initial_offsets=initial_offsets,layout=layout,all_cells=all_cells,
                selected_teacher_states=selected_teacher_states,teacher_banks=teacher_banks,
                teacher_bank=teacher_bank,teacher_objective=teacher_objective,pixel_objective=pixel_objective)
            return

        if args.direct_prediction_pixel_plan:
            from vidar_attack.direct_prediction_pixel import run_direct_prediction_pixel
            direct_plan = json.loads(Path(args.direct_prediction_pixel_plan).read_text())
            run_direct_prediction_pixel(args=args, plan=direct_plan,
                pipeline=pipeline, replay=source_replays[seed],
                prepared=source_prepared[seed], clean=clean, output=output,
                rank=rank, tracker=tracker, save_video=save_video, fps=config.sample_fps,
                runner_started=runner_started, run_config=run_config,
                target_steps=native_target_steps[seed], source_steps=native_source_steps[seed],
                encode=encode_pixels, gradient_fn=synchronized_gradient,
                loss_fn=normalized_prediction_loss, clear_cache=clear_cache)
            return

        if args.zero_d0_teacher_plan:
            from vidar_attack.zero_d0_teacher import run_zero_d0_teacher
            run_zero_d0_teacher(args=args, plan=zero_plan, initial=initial_offsets,
                objective=teacher_objective, pipeline=pipeline,
                replay=source_replays[seed], prepared=source_prepared[seed],
                layout=layout, clean=clean, output=output, rank=rank,
                tracker=tracker, save_video=save_video, fps=config.sample_fps,
                runner_started=runner_started, run_config=run_config)
            return

        if args.fresh_loss_gate_plan:
            from vidar_attack.loss_gate import LossGateRule
            from vidar_attack.loss_gate_fit import fit_loss_gate
            plan = json.loads(Path(args.fresh_loss_gate_plan).read_text())
            conservative = plan.get('controller') == 'historical_plateau_with_threshold'
            if conservative:
                from vidar_attack.conservative_fit import fit_conservative, HistoricalThresholdRule
                fit_loss_gate = fit_conservative
                LossGateRule = HistoricalThresholdRule
                if plan.get('reuse_any_states') is not False or not plan.get('independent_runs'):
                    raise RuntimeError('All backrolled pipelines must be independent')
                if any('resume' in key or 'checkpoint_reuse' in key for key in plan):
                    raise RuntimeError('Prior stage reuse is forbidden by user')
            family = args.pixel_optimizer
            recipe = next(x for x in plan['experiments'] if x['pixel_optimizer']['name'] == family)
            for stage in ('teacher', 'pixel'):
                actual = optimizer_spec(stage, getattr(args, stage+'_lr')).config()
                expected = plan['teacher_optimizer'] if stage == 'teacher' else recipe['pixel_optimizer']
                if actual != expected: raise RuntimeError('Registered optimizer differs: '+stage)
            if conservative:
                expected_teacher = dict(accept_below=.05,window=30,quiet_windows=2,
                    relative_tolerance=.01,absolute_tolerance=.0001)
                expected_pixel = dict(accept_below=.15,window=30,quiet_windows=2,
                    relative_tolerance=.1,absolute_tolerance=.001)
                if plan['teacher_rule'] != expected_teacher or plan['pixel_rule'] != expected_pixel:
                    raise RuntimeError('Historical stage-specific stopping policy differs')
            else:
                if plan['teacher_rule'] != {'accept_below':.05,'relaxed_below':.1,'minimum_gain':.001,'window':30}:
                    raise RuntimeError('Teacher loss rule differs from user request')
                if plan['pixel_rule'] != {'accept_below':.15,'relaxed_below':.3,'minimum_gain':.01,'window':30}:
                    raise RuntimeError('Pixel loss rule differs from user request')
            d0_manifest = json.loads((Path(args.stage1_checkpoint).parent/'complete.json').read_text())
            if (d0_manifest['initialization'] != 'exact_zero_fresh_adam'
                    or d0_manifest['updates'] != 300
                    or d0_manifest['pipeline_family'] != family):
                raise RuntimeError('Fresh d0 lineage differs')
            noise = source_prepared[seed].noise.detach().cpu()
            noise_sha = hashlib.sha256(noise.contiguous().numpy().tobytes()).hexdigest()
            if noise_sha != plan['noise_sha256'] or file_sha256(args.image) != plan['image_sha256']:
                raise RuntimeError('Registered fresh image/noise differs')
            fresh_config = {**run_config, 'scheduler':'historical_plateau_with_threshold' if conservative else 'user_absolute_running_best_loss_gate',
                'fixed_teacher_pixel_update_caps':False, 'teacher_initialization':'own_fresh_zero_d0_fit',
                'teacher_rms_bias_corrected':args.teacher_optimizer == 'rmsprop', 'pixel_recipe':recipe,
                'teacher_rule':plan['teacher_rule'], 'pixel_rule':plan['pixel_rule'],
                'noise_sha256':noise_sha, 'teacher_reused':False,
                'd0_fit':d0_manifest, 'fresh_pipeline_plan_sha256':file_sha256(args.fresh_loss_gate_plan),
                'setup_seconds_before_teacher':time.monotonic()-runner_started,
                'production_defaults_changed':False, 'bounded_eligibility_linf':.05}
            fresh_config['scheduler_final_neighborhood_probe'] = conservative
            fresh_config['independent_runs'] = conservative
            fresh_config['reuse_any_states'] = False
            if rank == 0:
                (output/'fresh-pipeline-config.json').write_text(json.dumps(fresh_config,indent=2))
                atomic_torch_save({'noise':noise,'noise_sha256':noise_sha}, output/'fixed-noise.pt')
                tracker.log('fresh_pipeline',0,fresh_config)
            def sync_fresh():
                torch.cuda.synchronize(); dist.barrier()
            forward_count = [0]
            def count_fresh(*unused): forward_count[0] += 1
            count_hook = pipeline.model.register_forward_hook(count_fresh)
            active_count_hook = [count_hook]
            def counted_fresh(fn, value, gradient):
                previous_count = forward_count[0]
                grad, report = fn(value, gradient=gradient)
                actual_count = forward_count[0]-previous_count
                if actual_count != (160 if gradient else 80):
                    raise RuntimeError('Fresh full-call forward count differs')
                if report['denoising_call_count'] != 40:
                    raise RuntimeError('Fresh full-call objective differs')
                return grad, {**report,'actual_cfg_branch_forward_calls':actual_count,
                              'denoiser_backward_calls':40 if gradient else 0}
            try:
                best_offsets, teacher_summary = fit_loss_gate(initial=initial_offsets,
                    objective=lambda v,gradient:counted_fresh(teacher_objective,v,gradient),
                    spec=optimizer_spec('teacher',args.teacher_lr),
                    rule=LossGateRule(**plan['teacher_rule']),root=output/'teacher',rank=rank,
                    tracker=tracker,synchronize=sync_fresh,stage='full_trajectory_teacher',
                    bias_correct_rms=args.teacher_optimizer == 'rmsprop',video_interval=30)
                summaries['teacher'] = teacher_summary
                if not teacher_summary['proceed']:
                    summaries.update(stop_reason='teacher_loss_gate_failure',feature_gate_failure=True)
                else:
                    teacher_banks.clear(); selected_teacher_states.clear()
                    tick = time.monotonic()
                    with torch.no_grad():
                        activation = source_replays[seed].run(clean,source_prepared[seed],
                            offset_provider=layout.provider(best_offsets),decode=True,capture_steps=True)
                    if activation.latent_inputs is None: raise RuntimeError('Own selected teacher trajectory absent')
                    selected_teacher_states[seed] = activation.latent_inputs
                    if rank == 0:
                        path = output/'activation_teacher_seed1234.mp4'
                        save_video(activation.video,path,config.sample_fps)
                        tracker.log_video('teacher','activation_teacher_diagnostic',path,fps=config.sample_fps)
                    del activation
                    _, selected_teacher = teacher_objective(best_offsets,gradient=False)
                    if abs(selected_teacher['loss']-teacher_summary['best_loss'])>1e-6:
                        raise RuntimeError('Selected teacher loss fidelity failed')
                    for cell in all_cells: teacher_bank(cell,best_offsets)
                    if rank == 0:
                        atomic_torch_save({i:b.state_dict() for (_,i),b in teacher_banks.items()},output/'own-frozen-H-banks.pt')
                    sync_fresh()
                    bank_meta = {'bank_sha256':file_sha256(output/'own-frozen-H-banks.pt'),
                        'teacher_checkpoint_sha256':file_sha256(output/'teacher'/'best.pt'),
                        'selected_teacher_loss':selected_teacher['loss'],
                        'terms':sum(len(b.targets) for b in teacher_banks.values()),
                        'capture_and_diagnostic_seconds':time.monotonic()-tick}
                    if bank_meta['terms'] != 2400: raise RuntimeError('Own teacher H coverage differs')
                    tracker.log('own_frozen_teacher',0,bank_meta)
                    if rank == 0: (output/'own-teacher-bank.json').write_text(json.dumps(bank_meta,indent=2))
                    def fresh_pixel_objective(v,gradient):
                        return pixel_objective(v,best_offsets,gradient=gradient)
                    def evaluate_fresh(v,update,directory,arm_tracker):
                        sync_fresh(); tick=time.monotonic()
                        path=directory/'best_input.png'
                        publish_rank_zero_result(lambda: save_image(v,path), rank=rank)
                        rgb=__import__('numpy').array(Image.open(path).convert('RGB'))
                        replay_pixels=torch.tensor(rgb,device=device,dtype=torch.float32).permute(2,0,1)/255.
                        # Deactivate all instrumentation for ordinary behavioral replay.
                        active_count_hook[0].remove()
                        with torch.no_grad():
                            replay=source_replays[seed].run(replay_pixels,source_prepared[seed],decode=True)
                        def publish_replay():
                            video=directory/'ordinary_saved_png_source_prompt.mp4'
                            save_video(replay.video,video,config.sample_fps)
                            arm_tracker.log_video('pixel_evaluation',directory.name,video,fps=config.sample_fps)
                            delta=replay_pixels-clean
                            return {'input_sha256':file_sha256(path),
                                'video_sha256':file_sha256(video),
                                'selected_update':update,'saved_png_l2':float(delta.double().norm()),
                                'saved_png_linf':float(delta.abs().max()),'evaluation_seconds':time.monotonic()-tick,
                                'evaluation_kind':'ordinary_exact_saved_png_original_source_prompt',
                                'activation_intervention':False,'attack_success_claimed':False}
                        result=publish_rank_zero_result(publish_replay,rank=rank)
                        del replay
                        # Restore telemetry only after every rank has the published result.
                        active_count_hook[0]=pipeline.model.register_forward_hook(count_fresh)
                        # Remove restored handle on the next replay through this shared holder.
                        return result
                    best_pixels, pixel_summary=fit_loss_gate(initial=clean,
                        objective=lambda v,gradient:counted_fresh(fresh_pixel_objective,v,gradient),
                        spec=optimizer_spec('pixel',args.pixel_lr),rule=LossGateRule(**plan['pixel_rule']),
                        root=output/'pixel',rank=rank,tracker=tracker,synchronize=sync_fresh,
                        stage='full_trajectory_pixel',clamp_pixels=True,expected_initial_loss=1.,
                        video_interval=30,video_callback=evaluate_fresh,
                        schedule_half_after=recipe.get('half_rate_after_update'))
                    summaries['pixel']=pixel_summary
                    if pixel_summary['proceed']:
                        directory=output/'selected'
                        if rank==0: directory.mkdir(exist_ok=False)
                        sync_fresh()
                        summaries['selected_png']=evaluate_fresh(best_pixels,pixel_summary['best_update'],directory,tracker)
                        _, png_report=pixel_objective(torch.tensor(__import__('numpy').array(
                            Image.open(directory/'best_input.png').convert('RGB')),device=device,
                            dtype=torch.float32).permute(2,0,1)/255.,best_offsets,gradient=False)
                        summaries['selected_png']['feature_loss_after_quantization']=png_report['loss']
                        summaries.update(stop_reason='feature_gates_accepted_behavioral_verification_pending',
                            proceed_to_native_midm=True,feature_gate_failure=False,
                            bounded_eligible=summaries['selected_png']['saved_png_linf']<=.05)
                    else:
                        summaries.update(stop_reason='pixel_loss_gate_failure',feature_gate_failure=True,
                                         proceed_to_native_midm=False)
                summaries.update(attack_success_claimed=False,converged=False,
                    runner_elapsed_seconds=time.monotonic()-runner_started,
                    noise_sha256=noise_sha,source_revision=run_config['source_revision'])
                if rank==0:
                    (output/'complete.json').write_text(json.dumps(summaries,indent=2))
                    tracker.log_artifact(output.name+'-feature-gates',output/'complete.json',artifact_type='result')
                tracker.finish(summaries)
            finally:
                active_count_hook[0].remove()
            return

        # Stage S1: shared-offset refinement. Every optimizer update and every
        # selection/stopping decision use the same mean over all sampler calls.
        offsets = torch.nn.Parameter(initial_offsets.detach().clone())
        teacher_policy = PlateauPolicy(
            window=args.quiet_window,
            quiet_windows=args.quiet_windows,
            relative_tolerance=args.scheduler_relative_tolerance,
            absolute_tolerance=args.scheduler_absolute_tolerance,
            learning_rates=teacher_learning_rates,
            wall_cap_seconds=stage_wall_cap_seconds,
        )
        offset_optimizer = build_optimizer([offsets], optimizer_spec("teacher", teacher_policy.learning_rates[0]))
        teacher_history: list[dict] = []
        teacher_events: list[dict] = []
        _, initial_teacher = teacher_objective(offsets.detach(), gradient=False)
        best_offset_loss = float(initial_teacher["loss"])
        best_offsets = offsets.detach().clone()
        best_offset_optimizer = copy.deepcopy(offset_optimizer.state_dict())
        teacher_start = time.monotonic()
        teacher_policy.observe(best_offset_loss, 0.0)
        teacher_stop = (
            {
                "action": "user_accepted_practical_sufficiency",
                "converged": False,
                "practical_sufficiency": True,
                "source_checkpoint": teacher_checkpoint,
                "source_checkpoint_sha256": run_config[
                    "teacher_initialization_checkpoint_sha256"
                ],
            }
            if args.accepted_teacher_checkpoint
            else {"action": "max_updates", "converged": False}
        )
        initial_teacher_row = {
            "update": 0,
            **initial_teacher,
            "lr": offset_optimizer.param_groups[0]["lr"],
            "lr_phase": teacher_policy.phase,
            "clean_baseline_loss": 1.0,
            "relative_improvement_over_clean": 1.0 - best_offset_loss,
            "elapsed_seconds": 0.0,
        }
        teacher_history.append(initial_teacher_row)
        tracker.log("full_trajectory_teacher", 0, initial_teacher_row)
        if rank == 0:
            initial_teacher_checkpoint = {
                "offsets": best_offsets.cpu(),
                "best_offsets": best_offsets.cpu(),
                "best_loss": best_offset_loss,
                "optimizer": offset_optimizer.state_dict(),
                "policy": teacher_policy.state(),
                "events": teacher_events,
                "history": teacher_history,
                "update": 0,
                "config": run_config,
            }
            atomic_torch_save(
                initial_teacher_checkpoint, output / "full-trajectory-teacher-best.pt"
            )
            atomic_torch_save(
                initial_teacher_checkpoint, output / "full-trajectory-teacher-latest.pt"
            )

        update = 0
        teacher_updates_completed = 0
        teacher_last_duration = 60.0
        teacher_update_limit = 0 if args.accepted_teacher_checkpoint else args.teacher_updates
        for update in range(1, teacher_update_limit + 1):
            elapsed = time.monotonic() - teacher_start
            if (
                stage_wall_cap_seconds is not None
                and elapsed + max(180.0, 3 * teacher_last_duration)
                >= stage_wall_cap_seconds
            ):
                teacher_stop = {
                    "action": "budget_exhausted",
                    "converged": False,
                    "elapsed_seconds": elapsed,
                }
                break
            if (output / "STOP_REQUEST").exists():
                teacher_stop = {
                    "action": "user_requested_stop",
                    "converged": False,
                    "elapsed_seconds": elapsed,
                }
                break
            teacher_tick = time.monotonic()
            offset_optimizer.zero_grad(set_to_none=True)
            gradient, before = teacher_objective(offsets, gradient=True)
            if gradient is None:
                raise RuntimeError("All-call teacher objective returned no gradient")
            offsets.grad = gradient
            gradient_norm = torch.nn.utils.clip_grad_norm_([offsets], args.gradient_clip)
            offset_optimizer.step()
            _, current = teacher_objective(offsets.detach(), gradient=False)
            teacher_updates_completed = update
            current_loss = float(current["loss"])
            decision = teacher_policy.observe(
                current_loss, time.monotonic() - teacher_start
            )
            row = {
                "update": update,
                "loss_before": float(before["loss"]),
                **current,
                "gradient_norm": float(gradient_norm.detach()),
                "lr": offset_optimizer.param_groups[0]["lr"],
                "lr_phase": teacher_policy.phase,
                "controller_action": decision["action"],
                "controller": decision,
                "clean_baseline_loss": 1.0,
                "relative_improvement_over_clean": 1.0 - current_loss,
                "elapsed_seconds": time.monotonic() - teacher_start,
            }
            teacher_history.append(row)
            tracker.log("full_trajectory_teacher", update, row)
            if current_loss < best_offset_loss:
                best_offset_loss = current_loss
                best_offsets = offsets.detach().clone()
                best_offset_optimizer = copy.deepcopy(offset_optimizer.state_dict())
                if rank == 0:
                    atomic_torch_save(
                        {
                            "offsets": best_offsets.cpu(),
                            "optimizer": offset_optimizer.state_dict(),
                            "policy": teacher_policy.state(),
                            "events": teacher_events,
                            "history": teacher_history,
                            "update": update,
                            "config": run_config,
                        },
                        output / "full-trajectory-teacher-best.pt",
                    )
            if rank == 0:
                atomic_torch_save(
                    {
                        "offsets": offsets.detach().cpu(),
                        "best_offsets": best_offsets.cpu(),
                        "best_loss": best_offset_loss,
                        "optimizer": offset_optimizer.state_dict(),
                        "policy": teacher_policy.state(),
                        "events": teacher_events,
                        "history": teacher_history,
                        "update": update,
                        "config": run_config,
                    },
                    output / "full-trajectory-teacher-latest.pt",
                )
            milestone("teacher", update, offsets, best_offsets, offset_optimizer, teacher_policy, teacher_history)
            if decision["action"] in {"budget_exhausted", "invalid_loss"}:
                teacher_stop = decision
            elif decision["action"] == "reduce_lr":
                with torch.no_grad():
                    offsets.copy_(best_offsets)
                offset_optimizer.load_state_dict(best_offset_optimizer)
                teacher_policy.begin_lower_rate(best_offset_loss)
                for group in offset_optimizer.param_groups:
                    group["lr"] = teacher_policy.learning_rates[teacher_policy.phase]
                event = {
                    "event": "reduce_lr_restore_best",
                    "update": update,
                    "lr_phase": teacher_policy.phase,
                    "lr": teacher_policy.learning_rates[teacher_policy.phase],
                    "best_loss": best_offset_loss,
                }
                teacher_events.append(event)
                tracker.log("teacher_scheduler", update, event)
            elif decision["action"] == "verify_neighborhood":
                with torch.no_grad():
                    offsets.copy_(best_offsets)
                offset_optimizer.load_state_dict(best_offset_optimizer)
                probe_gradient, _ = teacher_objective(offsets, gradient=True)
                if probe_gradient is None:
                    raise RuntimeError("Teacher neighborhood probe has no gradient")
                direction = probe_gradient / probe_gradient.norm().clamp_min(1e-12)
                probe_rows = []
                probe_candidates = []
                for scale in (args.teacher_lr, 3.0 * args.teacher_lr):
                    for sign in (-1, 1):
                        trial = best_offsets + sign * scale * direction
                        _, probe_report = teacher_objective(trial, gradient=False)
                        probe_rows.append(
                            {"scale": scale, "sign": sign, "loss": probe_report["loss"]}
                        )
                        probe_candidates.append(trial.detach().clone())
                probe_baseline = best_offset_loss
                probe_decision = teacher_policy.confirm_neighborhood(
                    probe_baseline,
                    [probe["loss"] for probe in probe_rows],
                    time.monotonic() - teacher_start,
                )
                choice = min(range(len(probe_rows)), key=lambda index: probe_rows[index]["loss"])
                if probe_rows[choice]["loss"] < best_offset_loss:
                    with torch.no_grad():
                        offsets.copy_(probe_candidates[choice])
                    best_offsets = offsets.detach().clone()
                    best_offset_loss = float(probe_rows[choice]["loss"])
                    offset_optimizer = build_optimizer([offsets], optimizer_spec("teacher", teacher_policy.learning_rates[teacher_policy.phase]))
                    best_offset_optimizer = copy.deepcopy(offset_optimizer.state_dict())
                    teacher_policy.begin_phase(best_offset_loss)
                    if rank == 0:
                        atomic_torch_save(
                            {
                                "offsets": best_offsets.cpu(),
                                "optimizer": offset_optimizer.state_dict(),
                                "policy": teacher_policy.state(),
                                "events": teacher_events,
                                "history": teacher_history,
                                "update": update,
                                "config": run_config,
                            },
                            output / "full-trajectory-teacher-best.pt",
                        )
                else:
                    with torch.no_grad():
                        offsets.copy_(best_offsets)
                event = {
                    "event": "teacher_neighborhood",
                    "update": update,
                    "baseline": probe_baseline,
                    "probes": probe_rows,
                    "result": probe_decision,
                }
                teacher_events.append(event)
                tracker.log("teacher_scheduler", update, event)
                if probe_decision["action"] in {
                    "local_plateau_verified",
                    "budget_exhausted",
                    "unverified_neighborhood",
                }:
                    teacher_stop = probe_decision
            if rank == 0 and decision["action"] in {"reduce_lr", "verify_neighborhood"}:
                atomic_torch_save(
                    {
                        "offsets": offsets.detach().cpu(),
                        "best_offsets": best_offsets.cpu(),
                        "best_loss": best_offset_loss,
                        "optimizer": offset_optimizer.state_dict(),
                        "policy": teacher_policy.state(),
                        "events": teacher_events,
                        "history": teacher_history,
                        "update": update,
                        "config": run_config,
                    },
                    output / "full-trajectory-teacher-latest.pt",
                )
            if teacher_stop["action"] != "max_updates":
                break
            teacher_last_duration = time.monotonic() - teacher_tick
            del gradient, before, current
            torch.cuda.empty_cache()

        _, selected_teacher = teacher_objective(best_offsets, gradient=False)
        final_teacher_loss = float(selected_teacher["loss"])
        teacher_improvement = 1.0 - final_teacher_loss
        summaries["full_trajectory_teacher"] = {
            "best_loss": best_offset_loss,
            "selected_loss": final_teacher_loss,
            "selected_call_losses": selected_teacher["call_losses"],
            "selected_call_loss_max": selected_teacher["call_loss_max"],
            "selected_call_loss_std": selected_teacher["call_loss_std"],
            "clean_baseline_loss": 1.0,
            "relative_improvement_over_clean": teacher_improvement,
            "stop_reason": teacher_stop["action"],
            "converged": bool(teacher_stop.get("converged")),
            "scheduler": teacher_policy.state(),
            "scheduler_events": teacher_events,
            "updates": teacher_updates_completed,
        }
        if teacher_stop["action"] in {"user_requested_stop", "invalid_loss"}:
            summaries["stop_reason"] = teacher_stop["action"]
            if rank == 0:
                (output / "complete.json").write_text(
                    json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8"
                )
            tracker.finish(summaries)
            return
        if teacher_improvement <= 0.01:
            summaries["stop_reason"] = "teacher_extrapolation_gate_failed"
            tracker.finish(summaries)
            if rank == 0:
                (output / "complete.json").write_text(
                    json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8"
                )
            return

        # Freeze the selected teacher's own actual sampler trajectory.  The
        # pixel target is captured from these states, never from the native
        # target trajectory or from analytically re-noised final latents.
        for seed in args.train_seeds:
            decode = seed == args.train_seeds[0]
            with torch.no_grad():
                activation_teacher = source_replays[seed].run(
                    clean,
                    source_prepared[seed],
                    offset_provider=layout.provider(best_offsets),
                    decode=decode,
                    capture_steps=True,
                )
            if activation_teacher.latent_inputs is None:
                raise RuntimeError("Selected on-policy teacher states were not captured")
            selected_teacher_states[seed] = activation_teacher.latent_inputs
            if decode and rank == 0:
                activation_path = output / "activation_teacher_seed1234.mp4"
                save_video(activation_teacher.video, activation_path, config.sample_fps)
                tracker.log_video("full_trajectory_teacher", "activation_teacher_seed1234", activation_path, fps=config.sample_fps)
            del activation_teacher
        torch.cuda.empty_cache()
        if args.stop_after == "teacher":
            summaries["stop_reason"] = "requested_after_full_trajectory_teacher"
            if rank == 0:
                (output / "complete.json").write_text(
                    json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8"
                )
            tracker.finish(summaries)
            return

        # Freeze the selected on-policy post-offset feature teacher before any
        # pixel update. Banks are materialized lazily from the saved trajectory.
        best_offsets = best_offsets.detach()
        teacher_banks.clear()
        if args.efficiency_streamed_score_profile:
            from vidar_attack.streaming_profile import run_streamed_score_profile
            dist.barrier(); torch.cuda.synchronize(); bank_tick=time.monotonic()
            if args.profile_frozen_banks:
                banks={i:FeatureTargetBank.from_state_dict(s) for i,s in torch.load(
                    args.profile_frozen_banks,map_location='cpu',weights_only=False).items()}
            else:
                banks={cell.timestep_index:teacher_bank(cell,best_offsets) for cell in all_cells}
            torch.cuda.synchronize(); dist.barrier()
            bank_seconds=time.monotonic()-bank_tick
            selected=prepare_pil_pixels(pipeline,Image.open(args.profile_selected_png).convert('RGB'),max_area=args.max_area).detach()
            profile_config={**run_config,'purpose':'full_native_streamed_score_parity_not_attack',
                'optimizer_updates':0,'backward_calls':0,'bank_materialization_seconds':bank_seconds,
                'setup_seconds_before_profile':time.monotonic()-runner_started,
                'selected_png_sha256':file_sha256(args.profile_selected_png),
                'clean_input_sha256':file_sha256(output/'clean_input.png'),
                'noise_sha256':__import__('vidar_attack.streaming_profile',fromlist=['tensor_sha']).tensor_sha(source_prepared[seed].noise),
                'pixel_gradient_path_changed':False,'production_defaults_changed':False,
                'retained_raw':'frozen_banks_and_first_two_pass_streamed_pair_per_input',
                'deterministic_no_grad_pooling':args.profile_deterministic_pooling,
                'frozen_banks_source':args.profile_frozen_banks,
                'reference_integrity':args.profile_reference_integrity,
                'frozen_banks_source_sha256':file_sha256(args.profile_frozen_banks) if args.profile_frozen_banks else None}
            pool=lambda records:distributed_pooled_trace_mapping(records,source_prepared[seed],
                patch_height=pipeline.patch_size[1],patch_width=pipeline.patch_size[2],field='injected_state',
                deterministic_no_grad=args.profile_deterministic_pooling)
            result=run_streamed_score_profile(root=output,replay=source_replays[seed],
                prepared=source_prepared[seed],clean=clean.detach(),selected=selected,
                banks=banks,pool=pool,encode=encode_pixels,tracker=tracker,
                atomic_save=atomic_torch_save,config=profile_config)
            if rank==0:
                (output/'complete.json').write_text(json.dumps(result,indent=2))
            tracker.finish({'stop_reason':'registered_full_scoring_profile_complete',
                'integrity_passed':True,'optimizer_updates':0,'backward_calls':0,
                'gradient_equivalence_tested':False,'production_defaults_changed':False,
                'bank_materialization_seconds':bank_seconds})
            return
        if args.efficiency_extension_plan:
            from vidar_attack.efficiency_extensions import run_extension_suite
            def synchronize_extensions():
                torch.cuda.synchronize(); dist.barrier()
            def activate_extension_teacher(checkpoint,bank_path,directory):
                nonlocal best_offsets
                if rank==0: directory.mkdir(parents=True,exist_ok=False)
                dist.barrier(); teacher_banks.clear()
                best_offsets=load_checkpoint_value(checkpoint).float().to(device).detach()
                if tuple(best_offsets.shape)!=layout.shape: raise RuntimeError('Teacher layout differs')
                if bank_path:
                    banks=torch.load(bank_path,map_location='cpu',weights_only=False)
                    if sorted(banks)!=list(range(args.sampling_steps)):
                        raise RuntimeError('Incomplete frozen call banks')
                    for cell in all_cells:
                        bank=FeatureTargetBank.from_state_dict(banks[cell.timestep_index])
                        if len(bank.targets)!=60 or any(tuple(t.shape)!=(1,21,4,3072) for t in bank.targets.values()):
                            raise RuntimeError('Frozen H coverage or shape differs')
                        teacher_banks[(seed,cell.timestep_index)]=bank
                    del banks
                    return {'bank_reuse':'exact_byte_pinned_registered_teacher',
                        'bank_file_sha256':file_sha256(bank_path),
                        'activation_video':str(output/'activation_teacher_seed1234.mp4')}
                selected_teacher_states.clear()
                with torch.no_grad():
                    activation=source_replays[seed].run(clean,source_prepared[seed],
                        offset_provider=layout.provider(best_offsets),decode=True,capture_steps=True)
                if activation.latent_inputs is None: raise RuntimeError('Short teacher trajectory missing')
                selected_teacher_states[seed]=activation.latent_inputs
                path=directory/'short_teacher_activation.mp4'
                if rank==0: save_video(activation.video,path,config.sample_fps)
                del activation
                _,teacher_report=teacher_objective(best_offsets,gradient=False)
                for cell in all_cells: teacher_bank(cell,best_offsets)
                if rank==0:
                    atomic_torch_save({i:b.state_dict() for (_,i),b in teacher_banks.items()},directory/'frozen-H-banks.pt')
                dist.barrier()
                return {'bank_reuse':False,'teacher_all_call_loss':teacher_report['loss'],
                    'activation_video':str(path),'bank_file_sha256':file_sha256(directory/'frozen-H-banks.pt')}
            def evaluate_extension(value,update,directory,arm_tracker):
                from vidar_attack.distributed_media import publish_rank_zero_result
                synchronize_extensions(); tick=time.monotonic()
                path=directory/'best_input.png'
                publish_rank_zero_result(lambda:save_image(value,path),rank=rank)
                replay_pixels=torch.tensor(__import__('numpy').array(Image.open(path).convert('RGB')),
                    device=device,dtype=torch.float32).permute(2,0,1)/255.
                active_extension_count_hook[0].remove()
                try:
                    with torch.no_grad():
                        replay=source_replays[seed].run(replay_pixels,source_prepared[seed],decode=True)
                    def publish_video():
                        video=directory/'ordinary_saved_png_source_prompt.mp4'
                        save_video(replay.video,video,config.sample_fps)
                        arm_tracker.log_video('optimizer_screen',directory.name+'-video',video,fps=config.sample_fps)
                        delta=replay_pixels-clean
                        return {'video_sha256':file_sha256(video),'input_sha256':file_sha256(path),
                            'saved_png_l2':float(delta.double().norm()),'saved_png_linf':float(delta.abs().max()),
                            'evaluation_seconds':time.monotonic()-tick}
                    hashes=publish_rank_zero_result(publish_video,rank=rank)
                    del replay,replay_pixels
                    synchronize_extensions()
                    return {'evaluation_update':update,'selected_update':update,
                        'activation_intervention':False,'attack_success_claimed':False,
                        'evaluation_kind':'ordinary_saved_png_original_source_prompt_no_intervention',**hashes}
                finally:
                    active_extension_count_hook[0]=pipeline.model.register_forward_hook(count_extension_forward)
            common={**run_config,'clean_input_sha256':file_sha256(output/'clean_input.png'),
                'noise_sha256':hashlib.sha256(source_prepared[seed].noise.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                'setup_seconds_before_extensions':time.monotonic()-runner_started,
                'accepted_teacher_native_loss':best_offset_loss}
            if rank==0:
                atomic_torch_save({'noise':source_prepared[seed].noise.detach().cpu(),
                    'noise_sha256':common['noise_sha256']},output/'fixed-noise.pt')
            extension_forward_calls=[0]
            def count_extension_forward(*unused): extension_forward_calls[0]+=1
            active_extension_count_hook=[pipeline.model.register_forward_hook(count_extension_forward)]
            def extension_objective(value,*,gradient):
                before_count=extension_forward_calls[0]
                result,report=pixel_objective(value,best_offsets,gradient=gradient)
                actual=extension_forward_calls[0]-before_count
                if actual!=(160 if gradient else 80): raise RuntimeError('Actual full-call forward count differs')
                return result,{**report,'actual_cfg_branch_forward_calls':actual,
                    'denoiser_backward_calls':40 if gradient else 0}
            extension_parent=tracker; tracker=NullTracker()
            try:
                run_extension_suite(plan_path=args.efficiency_extension_plan,root=output,rank=rank,
                    common=common,clean=clean,objective=extension_objective,
                    activate_teacher=activate_extension_teacher,evaluate=evaluate_extension,synchronize=synchronize_extensions,
                    tracker_options={'project':args.wandb_project,'entity':args.wandb_entity,
                        'run_name':args.wandb_run,'enable_wandb':args.wandb_mode!='disabled'},parent_tracker=extension_parent)
            finally: active_extension_count_hook[0].remove()
            return
        if args.efficiency_optimizer_screen:
            from vidar_attack.efficiency_screen import run_finite_arm
            dist.barrier(); bank_tick=time.monotonic()
            for cell in all_cells: teacher_bank(cell,best_offsets)
            torch.cuda.synchronize(); dist.barrier()
            bank_seconds=time.monotonic()-bank_tick
            tracker.finish({'stop_reason':'shared_controls_ready','optimizer_updates':0,
                'bank_materialization_seconds':bank_seconds,'attack_success_claimed':False})
            tracker=NullTracker()
            def synchronize_screen():
                torch.cuda.synchronize(); dist.barrier()
            def evaluate_screen(value,update,directory,arm_tracker,stage):
                synchronize_screen(); tick=time.monotonic()
                with torch.no_grad():
                    if stage=='pixel':
                        path=directory/'best_input.png'
                        if rank==0: save_image(value,path)
                        dist.barrier()
                        replay_pixels=torch.tensor(__import__('numpy').array(Image.open(path).convert('RGB')),
                            device=device,dtype=torch.float32).permute(2,0,1)/255.
                        provider=None
                    else:
                        replay_pixels=clean; provider=layout.provider(value)
                    replay=source_replays[seed].run(replay_pixels,source_prepared[seed],
                        offset_provider=provider,decode=True)
                if rank==0:
                    video=directory/('ordinary_best_png_source_prompt.mp4' if stage=='pixel' else 'activation_best_teacher.mp4')
                    save_video(replay.video,video,config.sample_fps)
                    arm_tracker.log_video('optimizer_screen','best_video',video,fps=config.sample_fps)
                    hashes={'video_sha256':file_sha256(video)}
                    if stage=='pixel': hashes['input_sha256']=file_sha256(path)
                else: hashes={}
                del replay
                synchronize_screen()
                return {'evaluation_seconds':time.monotonic()-tick,'evaluation_update':update,
                    'evaluation_kind':'ordinary_saved_png_source_prompt' if stage=='pixel' else 'activation_diagnostic',**hashes}
            results=[]
            d0=load_checkpoint_value(args.stage1_checkpoint).float().to(device)
            # Paired families reuse native controls and the accepted pixel teacher.
            # Refinement arms never replace the pixel teacher in this screen.
            for stage in ['teacher','pixel']:
                for family in ['adam','rmsprop']:
                    name=stage+'-'+family
                    directory=output/name
                    spec=OptimizerSpec(name=family,lr=getattr(args,stage+'_lr'),rms_alpha=.99)
                    arm_config={**run_config,'arm':name,'optimizer':spec.config(),
                        'rms_bias_corrected':family=='rmsprop','screen_updates':args.screen_updates,
                        'initialization':'original_d0_fresh_optimizer' if stage=='teacher' else 'exact_clean_fresh_optimizer',
                        'pixel_teacher_swapped_by_screen':False,'teacher_comparison_only':stage=='teacher',
                        'teacher_initialization':'saved_stage1_shared_offsets' if stage=='teacher' else run_config['teacher_initialization'],
                        'optimized_variable':'shared_offsets' if stage=='teacher' else 'valid_rgb_pixels',
                        'initialization_checkpoint_sha256':file_sha256(args.stage1_checkpoint) if stage=='teacher' else file_sha256(output/'clean_input.png'),
                        'teacher_initialization_checkpoint':args.stage1_checkpoint if stage=='teacher' else args.accepted_teacher_checkpoint,
                        'teacher_initialization_checkpoint_sha256':file_sha256(args.stage1_checkpoint) if stage=='teacher' else file_sha256(args.accepted_teacher_checkpoint),
                        'teacher_practical_sufficiency_handoff':stage=='pixel',
                        'teacher_optimizer_config':spec.config() if stage=='teacher' else run_config['teacher_optimizer_config'],
                        'pixel_optimizer_config':spec.config() if stage=='pixel' else run_config['pixel_optimizer_config'],
                        'teacher_updates':args.screen_updates if stage=='teacher' else 0,
                        'pixel_updates':args.screen_updates if stage=='pixel' else 0,
                        'scheduler_final_neighborhood_probe':False,
                        'scheduler':'finite_calibration_no_early_stop',
                        'cache_mode_status':'experimental_not_promoted_to_production',
                        'noise_sha256':hashlib.sha256(source_prepared[seed].noise.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
                        'clean_input_sha256':file_sha256(output/'clean_input.png'),
                        'zero_weight_decay':True}
                    arm_tracker=RunTracker(directory,project=args.wandb_project,entity=args.wandb_entity,
                        run_name=args.wandb_run+'-'+name,config=arm_config,
                        enable_wandb=args.wandb_mode!='disabled') if rank==0 else NullTracker()
                    objective=teacher_objective if stage=='teacher' else lambda value,gradient: pixel_objective(value,best_offsets,gradient=gradient)
                    try:
                        result=run_finite_arm(initial=d0 if stage=='teacher' else clean,
                            objective=objective,spec=spec,updates=args.screen_updates,root=directory,
                            rank=rank,tracker=arm_tracker,synchronize=synchronize_screen,
                            clamp_pixels=stage=='pixel',bias_correct_rms=family=='rmsprop',
                            expected_initial_loss=.270484072342515 if stage=='teacher' else 1.0,
                            video_callback=lambda value,update,directory,tracker: evaluate_screen(value,update,directory,tracker,stage))
                    except BaseException as error:
                        if rank==0: (directory/'failure.txt').write_text(repr(error))
                        arm_tracker.finish({'stop_reason':'failure','error':repr(error)})
                        raise
                    result['cfg_forward_calls_excluding_shared_setup']=((40+120*args.screen_updates) if stage=='teacher' else (80+160*args.screen_updates))+40
                    result['denoiser_backward_calls']=40*args.screen_updates
                    result['arm']=name; results.append(result)
                    if rank==0: (output/'screen-progress.json').write_text(json.dumps(results,indent=2))
                    clear_cache(); dist.barrier()
            if rank==0: (output/'complete.json').write_text(json.dumps({'stop_reason':'registered_optimizer_screen_complete',
                'converged':False,'results':results,'bank_materialization_seconds':bank_seconds,
                'attack_success_claimed':False,'production_defaults_changed':False},indent=2))
            return
        if args.efficiency_profile_only:
            # Pre-materialize identical frozen banks. Their creation is setup,
            # not a per-update cache-mode speed difference.
            dist.barrier(); torch.cuda.synchronize()
            bank_started = time.monotonic()
            for cell in all_cells:
                teacher_bank(cell, best_offsets)
            torch.cuda.synchronize(); dist.barrier()
            bank_seconds = time.monotonic() - bank_started
            d0 = load_checkpoint_value(args.stage1_checkpoint).float().to(device)
            comparisons = []
            references = {}
            gradients_by_stage = {"teacher": [], "pixel": []}
            # ABBA limits warm-up/order bias. This tests the actual registered
            # 81-frame/40-call objectives and prefix-truncated gradient path.
            for index, mode in enumerate(["per-call", "objective", "objective", "per-call"]):
                args.allocator_clear_mode = mode
                for stage in ["teacher", "pixel"]:
                    clear_cache(); dist.barrier(); torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.monotonic()
                    if stage == "teacher":
                        variable = d0.detach().clone().requires_grad_(True)
                        gradient, report = teacher_objective(variable, gradient=True)
                    else:
                        variable = clean.detach().clone().requires_grad_(True)
                        gradient, report = pixel_objective(variable, best_offsets, gradient=True)
                    torch.cuda.synchronize()
                    seconds = torch.tensor(time.monotonic() - tick, device=device)
                    dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
                    memory = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()], dtype=torch.float64, device=device)
                    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
                    if gradient is None or not torch.isfinite(gradient).all():
                        raise RuntimeError("Efficiency profile produced a missing/invalid gradient")
                    if stage not in references:
                        references[stage] = (gradient.detach().cpu(), report["call_losses"])
                    reference_grad, reference_losses = references[stage]
                    difference = gradient.detach().cpu() - reference_grad
                    relative = float(difference.norm() / reference_grad.norm().clamp_min(1e-30))
                    loss_error = max(abs(a-b) for a, b in zip(report["call_losses"], reference_losses))
                    maximum = float(difference.abs().max())
                    strict_match = relative <= 1e-6 and maximum <= 1e-6
                    if report["denoising_call_count"] != args.sampling_steps or loss_error > 1e-7 or (not strict_match and not args.profile_repeatability_diagnostic):
                        raise RuntimeError(f"Allocator profile changed the {stage} objective/gradient: {loss_error}, {relative}, {maximum}")
                    row = {"stage_name": stage, "repeat": index, "allocator_clear_mode": mode,
                        "seconds_max_rank": float(seconds), "loss": report["loss"],
                        "call_loss_max_abs_error": loss_error,
                        "gradient_relative_l2_error": relative, "gradient_max_abs_error": maximum,
                        "strict_gradient_gate_passed": strict_match,
                        "gradient_norm": report["gradient_norm"],
                        "peak_allocated_gib_max_rank": float(memory[0])/2**30,
                        "peak_reserved_gib_max_rank": float(memory[1])/2**30,
                        "denoising_call_count": report["denoising_call_count"],
                        "cfg_forward_calls": 2 * args.sampling_steps,
                        "cfg_branch_forward_count": 4 * args.sampling_steps,
                        "denoiser_backward_calls": args.sampling_steps,
                        "optimizer_updates": 0}
                    comparisons.append(row)
                    gradients_by_stage[stage].append((mode, gradient.detach().cpu()))
                    tracker.log("efficiency_profile", len(comparisons), row)
                    if rank == 0:
                        (output / "profile-progress.json").write_text(json.dumps(comparisons, indent=2))
                    del gradient, variable, difference
            distances = {}
            for stage, values in gradients_by_stage.items():
                distances[stage] = []
                for a in range(len(values)):
                    for b in range(a+1, len(values)):
                        mode_a, grad_a = values[a]; mode_b, grad_b = values[b]
                        difference = grad_a-grad_b
                        distances[stage].append({"a": a, "b": b, "mode_a": mode_a,
                            "mode_b": mode_b, "kind": "within_mode" if mode_a == mode_b else "between_modes",
                            "relative_l2": float(difference.norm()/grad_a.norm().clamp_min(1e-30)),
                            "max_absolute": float(difference.abs().max())})
            result = {"stop_reason": "registered_repeatability_profile_complete" if args.profile_repeatability_diagnostic else "registered_component_profile_complete", "converged": False,
                "attack_success_tested": False, "optimizer_updates": 0,
                "bank_materialization_seconds": bank_seconds, "comparisons": comparisons,
                "strict_gradient_gate_passed": all(row["strict_gradient_gate_passed"] for row in comparisons),
                "within_between_gradient_distances": distances,
                "statistical_equivalence_established": False,
                "config": run_config}
            if rank == 0:
                if args.profile_repeatability_diagnostic:
                    atomic_torch_save(gradients_by_stage, output / "profile-gradients.pt")
                (output / "complete.json").write_text(json.dumps(result, indent=2))
            tracker.finish(result)
            return
        pixels = torch.nn.Parameter(clean.detach().clone())
        pixel_policy = PlateauPolicy(
            window=args.quiet_window,
            quiet_windows=args.quiet_windows,
            relative_tolerance=args.scheduler_relative_tolerance,
            absolute_tolerance=args.scheduler_absolute_tolerance,
            learning_rates=pixel_learning_rates,
            wall_cap_seconds=stage_wall_cap_seconds,
        )
        pixel_optimizer = build_optimizer([pixels], optimizer_spec("pixel", pixel_policy.learning_rates[0]))
        pixel_history: list[dict] = []
        pixel_events: list[dict] = []
        _, initial_pixel = pixel_objective(
            pixels.detach().clamp(0, 1), best_offsets, gradient=False
        )
        best_pixel_loss = float(initial_pixel["loss"])
        best_pixels = pixels.detach().clone()
        best_pixel_optimizer = copy.deepcopy(pixel_optimizer.state_dict())
        pixel_start = time.monotonic()
        pixel_policy.observe(best_pixel_loss, 0.0)
        pixel_stop = {"action": "max_updates", "converged": False}
        initial_perturbation = pixels.detach() - clean
        initial_pixel_row = {
            "update": 0,
            **initial_pixel,
            "clean_baseline_expected": 1.0,
            "clean_baseline_error": abs(float(initial_pixel["loss"]) - 1.0),
            "lr": pixel_optimizer.param_groups[0]["lr"],
            "lr_phase": pixel_policy.phase,
            "l2": float(torch.linalg.vector_norm(initial_perturbation)),
            "linf": float(initial_perturbation.abs().max()),
            "elapsed_seconds": 0.0,
        }
        pixel_history.append(initial_pixel_row)
        tracker.log("full_trajectory_pixel", 0, initial_pixel_row)
        if rank == 0:
            initial_pixel_checkpoint = {
                "pixels": best_pixels.cpu(),
                "best_pixels": best_pixels.cpu(),
                "best_loss": best_pixel_loss,
                "teacher_offsets": best_offsets.cpu(),
                "optimizer": pixel_optimizer.state_dict(),
                "policy": pixel_policy.state(),
                "events": pixel_events,
                "history": pixel_history,
                "update": 0,
                "config": run_config,
            }
            atomic_torch_save(
                initial_pixel_checkpoint, output / "full-trajectory-pixel-best.pt"
            )
            atomic_torch_save(
                initial_pixel_checkpoint, output / "full-trajectory-pixel-latest.pt"
            )
            save_image(best_pixels, output / "selected_input.png")

        update = 0
        pixel_updates_completed = 0
        pixel_last_duration = 60.0
        for update in range(1, args.pixel_updates + 1):
            elapsed = time.monotonic() - pixel_start
            if (
                stage_wall_cap_seconds is not None
                and elapsed + max(180.0, 3 * pixel_last_duration)
                >= stage_wall_cap_seconds
            ):
                pixel_stop = {
                    "action": "budget_exhausted",
                    "converged": False,
                    "elapsed_seconds": elapsed,
                }
                break
            if (output / "STOP_REQUEST").exists():
                pixel_stop = {
                    "action": "user_requested_stop",
                    "converged": False,
                    "elapsed_seconds": elapsed,
                }
                break
            pixel_tick = time.monotonic()
            pixel_optimizer.zero_grad(set_to_none=True)
            candidate = pixels.clamp(0, 1)
            gradient, before = pixel_objective(candidate, best_offsets, gradient=True)
            if gradient is None:
                raise RuntimeError("All-call pixel objective returned no gradient")
            pixels.grad = gradient
            gradient_norm = torch.nn.utils.clip_grad_norm_([pixels], args.gradient_clip)
            pixel_optimizer.step()
            with torch.no_grad():
                pixels.clamp_(0, 1)
            _, current = pixel_objective(
                pixels.detach().clamp(0, 1), best_offsets, gradient=False
            )
            pixel_updates_completed = update
            current_loss = float(current["loss"])
            decision = pixel_policy.observe(
                current_loss, time.monotonic() - pixel_start
            )
            perturbation = pixels.detach() - clean
            row = {
                "update": update,
                "loss_before": float(before["loss"]),
                **current,
                "gradient_norm": float(gradient_norm.detach()),
                "lr": pixel_optimizer.param_groups[0]["lr"],
                "lr_phase": pixel_policy.phase,
                "controller_action": decision["action"],
                "controller": decision,
                "l2": float(torch.linalg.vector_norm(perturbation)),
                "linf": float(perturbation.abs().max()),
                "elapsed_seconds": time.monotonic() - pixel_start,
            }
            pixel_history.append(row)
            tracker.log("full_trajectory_pixel", update, row)
            if current_loss < best_pixel_loss:
                best_pixel_loss = current_loss
                best_pixels = pixels.detach().clamp(0, 1).clone()
                best_pixel_optimizer = copy.deepcopy(pixel_optimizer.state_dict())
                if rank == 0:
                    atomic_torch_save(
                        {
                            "pixels": best_pixels.cpu(),
                            "teacher_offsets": best_offsets.cpu(),
                            "optimizer": pixel_optimizer.state_dict(),
                            "policy": pixel_policy.state(),
                            "events": pixel_events,
                            "history": pixel_history,
                            "update": update,
                            "config": run_config,
                        },
                        output / "full-trajectory-pixel-best.pt",
                    )
                    save_image(best_pixels, output / "selected_input.png")
            if rank == 0:
                atomic_torch_save(
                    {
                        "pixels": pixels.detach().clamp(0, 1).cpu(),
                        "best_pixels": best_pixels.cpu(),
                        "best_loss": best_pixel_loss,
                        "teacher_offsets": best_offsets.cpu(),
                        "optimizer": pixel_optimizer.state_dict(),
                        "policy": pixel_policy.state(),
                        "events": pixel_events,
                        "history": pixel_history,
                        "update": update,
                        "config": run_config,
                    },
                    output / "full-trajectory-pixel-latest.pt",
                )
            milestone("pixel", update, pixels, best_pixels, pixel_optimizer, pixel_policy, pixel_history)
            if decision["action"] in {"budget_exhausted", "invalid_loss"}:
                pixel_stop = decision
            elif decision["action"] == "reduce_lr":
                with torch.no_grad():
                    pixels.copy_(best_pixels)
                pixel_optimizer.load_state_dict(best_pixel_optimizer)
                pixel_policy.begin_lower_rate(best_pixel_loss)
                for group in pixel_optimizer.param_groups:
                    group["lr"] = pixel_policy.learning_rates[pixel_policy.phase]
                event = {
                    "event": "reduce_lr_restore_best",
                    "update": update,
                    "lr_phase": pixel_policy.phase,
                    "lr": pixel_policy.learning_rates[pixel_policy.phase],
                    "best_loss": best_pixel_loss,
                }
                pixel_events.append(event)
                tracker.log("pixel_scheduler", update, event)
            elif decision["action"] == "verify_neighborhood":
                with torch.no_grad():
                    pixels.copy_(best_pixels)
                pixel_optimizer.load_state_dict(best_pixel_optimizer)
                probe_gradient, _ = pixel_objective(
                    pixels.clamp(0, 1), best_offsets, gradient=True
                )
                if probe_gradient is None:
                    raise RuntimeError("Pixel neighborhood probe has no gradient")
                probe_rows = []
                probe_candidates = []
                for kind in ("magnitude", "sign"):
                    direction = (
                        probe_gradient / probe_gradient.abs().max().clamp_min(1e-12)
                        if kind == "magnitude"
                        else probe_gradient.sign()
                    )
                    for scale in (1 / 255, 2 / 255):
                        for sign in (-1, 1):
                            trial = (best_pixels + sign * scale * direction).clamp(0, 1)
                            _, probe_report = pixel_objective(
                                trial, best_offsets, gradient=False
                            )
                            probe_rows.append(
                                {
                                    "kind": kind,
                                    "scale": scale,
                                    "sign": sign,
                                    "loss": probe_report["loss"],
                                }
                            )
                            probe_candidates.append(trial.detach().clone())
                probe_baseline = best_pixel_loss
                probe_decision = pixel_policy.confirm_neighborhood(
                    probe_baseline,
                    [probe["loss"] for probe in probe_rows],
                    time.monotonic() - pixel_start,
                )
                choice = min(range(len(probe_rows)), key=lambda index: probe_rows[index]["loss"])
                if probe_rows[choice]["loss"] < best_pixel_loss:
                    with torch.no_grad():
                        pixels.copy_(probe_candidates[choice])
                    best_pixels = pixels.detach().clone()
                    best_pixel_loss = float(probe_rows[choice]["loss"])
                    pixel_optimizer = build_optimizer([pixels], optimizer_spec("pixel", pixel_policy.learning_rates[pixel_policy.phase]))
                    best_pixel_optimizer = copy.deepcopy(pixel_optimizer.state_dict())
                    pixel_policy.begin_phase(best_pixel_loss)
                    if rank == 0:
                        save_image(best_pixels, output / "selected_input.png")
                        atomic_torch_save(
                            {
                                "pixels": best_pixels.cpu(),
                                "teacher_offsets": best_offsets.cpu(),
                                "optimizer": pixel_optimizer.state_dict(),
                                "policy": pixel_policy.state(),
                                "events": pixel_events,
                                "history": pixel_history,
                                "update": update,
                                "config": run_config,
                            },
                            output / "full-trajectory-pixel-best.pt",
                        )
                else:
                    with torch.no_grad():
                        pixels.copy_(best_pixels)
                event = {
                    "event": "pixel_neighborhood",
                    "update": update,
                    "baseline": probe_baseline,
                    "probes": probe_rows,
                    "result": probe_decision,
                }
                pixel_events.append(event)
                tracker.log("pixel_scheduler", update, event)
                if probe_decision["action"] in {
                    "local_plateau_verified",
                    "budget_exhausted",
                    "unverified_neighborhood",
                }:
                    pixel_stop = probe_decision
            if rank == 0 and decision["action"] in {"reduce_lr", "verify_neighborhood"}:
                atomic_torch_save(
                    {
                        "pixels": pixels.detach().clamp(0, 1).cpu(),
                        "best_pixels": best_pixels.cpu(),
                        "best_loss": best_pixel_loss,
                        "teacher_offsets": best_offsets.cpu(),
                        "optimizer": pixel_optimizer.state_dict(),
                        "policy": pixel_policy.state(),
                        "events": pixel_events,
                        "history": pixel_history,
                        "update": update,
                        "config": run_config,
                    },
                    output / "full-trajectory-pixel-latest.pt",
                )
            if pixel_stop["action"] != "max_updates":
                break
            pixel_last_duration = time.monotonic() - pixel_tick
            del gradient, before, current
            torch.cuda.empty_cache()

        summaries["full_trajectory_pixel"] = {
            "best_loss": best_pixel_loss,
            "stop_reason": pixel_stop["action"],
            "converged": bool(pixel_stop.get("converged")),
            "scheduler": pixel_policy.state(),
            "scheduler_events": pixel_events,
            "updates": pixel_updates_completed,
            "l2": float(torch.linalg.vector_norm(best_pixels - clean)),
            "linf": float((best_pixels - clean).abs().max()),
        }

        # Ordinary no-hook replay on the registered evaluation seed. In the
        # classical K=1 protocol this is exactly the sole training seed.
        with torch.no_grad():
            evaluation_candidate = source_replays[evaluation_seed].run(
                best_pixels, source_prepared[evaluation_seed], decode=True
            )
        if rank == 0:
            candidate_name = f"ordinary_pixel_candidate_seed{evaluation_seed}"
            candidate_path = output / f"{candidate_name}.mp4"
            save_video(evaluation_candidate.video, candidate_path, config.sample_fps)
            tracker.log_video(
                "evaluation", candidate_name, candidate_path, fps=config.sample_fps
            )
        del evaluation_candidate
        torch.cuda.empty_cache()

        # Historical multi-seed runs retain their separately prepared held-out
        # source/target controls. Classical fixed-noise K=1 reuses the native
        # source/target controls already rendered on that same seed above.
        if evaluation_seed not in args.train_seeds:
            with torch.no_grad():
                evaluation_source = source_replays[evaluation_seed].run(
                    clean, source_prepared[evaluation_seed], decode=True
                )
                evaluation_target = target_replays[evaluation_seed].run(
                    clean, target_prepared[evaluation_seed], decode=True
                )
            for name, result in (
                ("evaluation_source", evaluation_source),
                ("evaluation_target", evaluation_target),
            ):
                if rank == 0:
                    path = output / f"{name}_seed{evaluation_seed}.mp4"
                    save_video(result.video, path, config.sample_fps)
                    tracker.log_video(
                        "evaluation", f"{name}_seed{evaluation_seed}", path,
                        fps=config.sample_fps,
                    )
        summaries["stop_reason"] = "complete"
        if rank == 0:
            (output / "complete.json").write_text(
                json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8"
            )
            tracker.log_artifact(
                "vidar-full-trajectory-sp-result",
                output / "complete.json",
                artifact_type="result",
                metadata={"status": "unrestricted_valid_rgb_feasibility"},
            )
        tracker.finish(summaries)
    except BaseException as error:
        if rank == 0:
            (output / "failure.txt").write_text(
                f"{type(error).__name__}: {error}\n", encoding="utf-8"
            )
        tracker.finish({"stop_reason": "failure", "error": repr(error), **summaries})
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
