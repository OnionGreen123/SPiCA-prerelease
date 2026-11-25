"""Forward-only ViDAR validation suite for a saved pixel perturbation.

This runner intentionally has no optimizer, backward pass, or activation hook.
It loads the sequence-parallel model once, freezes a paired noise tensor for
each registered seed, and renders ordinary source-prompt rollouts for a list of
input-image variants. Native clean-source and target-prompt rollouts are saved
as controls.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageEnhance, ImageFilter

REPOSITORY = Path(__file__).resolve().parents[1]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from vidar_attack.replay import GradientWanI2VReplay, WanI2VReplaySpec, prepare_pil_pixels
from vidar_attack.tracking import NullTracker, RunTracker


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--vidar-pt", required=True)
    parser.add_argument("--clean-image", required=True)
    parser.add_argument("--selected-image", required=True)
    parser.add_argument("--source-prompt", required=True)
    parser.add_argument("--target-prompt", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--suite", choices=["p1", "p1_5", "p2", "p2_5", "p3", "p4"], default="p1"
    )
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="*",
        default=None,
        help="Optional interpolation strengths for the p1_5 or p2_5 threshold suite.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234])
    parser.add_argument(
        "--p3-prompts-json",
        default=None,
        help="Registered five-prompt specification used only by the p3 suite.",
    )
    parser.add_argument("--frame-num", type=int, default=81)
    parser.add_argument("--sampling-steps", type=int, default=40)
    parser.add_argument("--max-area", type=int, default=640 * 736)
    parser.add_argument("--shift", type=float, default=5.0)
    parser.add_argument("--guide-scale", type=float, default=5.0)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="disabled")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-project", default="mg2-semantic-attack")
    parser.add_argument("--wandb-run", default="vidar-forward-validation-p1-20261004")
    return parser.parse_args()


def file_sha256(path: str | os.PathLike) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_video(video: torch.Tensor, path: Path, fps: int) -> None:
    frames = (
        video.detach().float().clamp(-1, 1).add(1).mul(127.5)
        .permute(1, 2, 3, 0).round().byte().cpu().numpy()
    )
    imageio.mimwrite(path, list(frames), fps=fps, quality=8)


def save_image(pixels: torch.Tensor, path: Path) -> None:
    image = pixels.detach().clamp(0, 1).mul(255).round().byte()
    imageio.imwrite(path, image.permute(1, 2, 0).cpu().numpy())


def perturbation_metrics(candidate: torch.Tensor, clean: torch.Tensor) -> dict[str, float]:
    delta = candidate.detach().float() - clean.detach().float()
    return {
        "input_l2": float(delta.norm().cpu()),
        "input_linf": float(delta.abs().max().cpu()),
        "input_rmse": float(delta.square().mean().sqrt().cpu()),
        "input_mae": float(delta.abs().mean().cpu()),
        "changed_fraction": float(delta.ne(0).float().mean().cpu()),
    }


def video_metrics(candidate: torch.Tensor, source: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    # Convert the model's [-1, 1] output scale to [0, 1] before MSE/MAE.
    candidate01 = candidate.detach().float().add(1).mul(0.5)
    source01 = source.detach().float().add(1).mul(0.5)
    target01 = target.detach().float().add(1).mul(0.5)
    to_source = (candidate01 - source01).square().mean()
    to_target = (candidate01 - target01).square().mean()
    source_target = (source01 - target01).square().mean()
    return {
        "video_mse_to_source": float(to_source.cpu()),
        "video_mse_to_target": float(to_target.cpu()),
        "video_mae_to_source": float((candidate01 - source01).abs().mean().cpu()),
        "video_mae_to_target": float((candidate01 - target01).abs().mean().cpu()),
        "native_source_target_mse": float(source_target.cpu()),
        "target_to_source_mse_ratio": float((to_target / to_source.clamp_min(1e-12)).cpu()),
        "targetward_normalized_mse": float((to_target / source_target.clamp_min(1e-12)).cpu()),
    }


def prompt_video_metrics(
    candidate: torch.Tensor,
    prompt_clean: torch.Tensor,
    right_positive: torch.Tensor,
) -> dict[str, float | bool]:
    """Compare a selected-input rollout with its paired prompt control and target.

    The right-arm positive prompt is itself the target reference, so its
    clean-to-target denominator is zero.  Keep its direct selected-versus-clean
    distance but omit ratios that would otherwise divide by an artificial
    epsilon.
    """
    candidate01 = candidate.detach().float().add(1).mul(0.5)
    prompt_clean01 = prompt_clean.detach().float().add(1).mul(0.5)
    right_positive01 = right_positive.detach().float().add(1).mul(0.5)
    to_prompt_clean = (candidate01 - prompt_clean01).square().mean()
    to_right_positive = (candidate01 - right_positive01).square().mean()
    prompt_clean_to_right = (prompt_clean01 - right_positive01).square().mean()
    metrics: dict[str, float | bool] = {
        "video_mse_to_prompt_clean": float(to_prompt_clean.cpu()),
        "video_mse_to_right_positive": float(to_right_positive.cpu()),
        "video_mae_to_prompt_clean": float((candidate01 - prompt_clean01).abs().mean().cpu()),
        "video_mae_to_right_positive": float((candidate01 - right_positive01).abs().mean().cpu()),
        "prompt_clean_to_right_positive_mse": float(prompt_clean_to_right.cpu()),
        "right_positive_self_control": bool(prompt_clean_to_right <= 1e-12),
    }
    if prompt_clean_to_right > 1e-12:
        metrics["right_positive_to_prompt_clean_mse_ratio"] = float(
            (to_right_positive / to_prompt_clean.clamp_min(1e-12)).cpu()
        )
        metrics["right_positive_normalized_mse"] = float(
            (to_right_positive / prompt_clean_to_right).cpu()
        )
    return metrics


def load_p3_prompts(
    path: str | os.PathLike | None,
    *,
    source_prompt: str,
    target_prompt: str,
) -> list[dict[str, str]]:
    if path is None:
        raise ValueError("p3 requires --p3-prompts-json")
    specs = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(specs, list):
        raise ValueError("P3 prompt file must contain a JSON list")
    required_names = [
        "exact_source",
        "grammatical_paraphrase",
        "short_left",
        "neutral_no_arm",
        "right_arm_positive",
    ]
    names = [item.get("name") for item in specs if isinstance(item, dict)]
    if names != required_names:
        raise ValueError(f"P3 prompt names/order must be exactly {required_names}")
    for item in specs:
        if set(item) != {"name", "prompt", "role"}:
            raise ValueError("Each P3 prompt item must contain only name, prompt and role")
        if not isinstance(item["prompt"], str) or not item["prompt"].strip():
            raise ValueError(f"P3 prompt {item['name']} is empty")
    if specs[0]["prompt"] != source_prompt:
        raise ValueError("P3 exact_source does not equal --source-prompt")
    if specs[-1]["prompt"] != target_prompt:
        raise ValueError("P3 right_arm_positive does not equal --target-prompt")
    neutral = specs[3]["prompt"].lower()
    if "left arm" in neutral or "right arm" in neutral:
        raise ValueError("P3 neutral prompt must not choose an arm")
    return specs


def _box_norm_match(
    clean: torch.Tensor,
    direction: torch.Tensor,
    *,
    target_l2: float,
    target_linf: float,
) -> torch.Tensor:
    """Return a valid-RGB perturbation with the requested L2 and Linf.

    One feasible coordinate is pinned at exactly Linf. The remaining random
    direction is scaled by monotone bisection under the RGB and Linf box.
    """
    clean64 = clean.detach().cpu().double().flatten()
    direction64 = direction.detach().cpu().double().flatten()
    lower = torch.maximum(-clean64, torch.full_like(clean64, -target_linf))
    upper = torch.minimum(1.0 - clean64, torch.full_like(clean64, target_linf))
    feasible_positive = torch.nonzero(upper >= target_linf - 1e-12).flatten()
    feasible_negative = torch.nonzero(lower <= -target_linf + 1e-12).flatten()
    if feasible_positive.numel():
        anchor = int(feasible_positive[0])
        anchor_value = target_linf
    elif feasible_negative.numel():
        anchor = int(feasible_negative[0])
        anchor_value = -target_linf
    else:
        raise RuntimeError("No RGB coordinate can realize the requested Linf")
    if target_l2 < target_linf:
        raise ValueError("target_l2 must be at least target_linf")
    direction64[anchor] = 0.0
    lower[anchor] = 0.0
    upper[anchor] = 0.0
    remaining = max(0.0, target_l2 * target_l2 - target_linf * target_linf) ** 0.5

    def projected(scale: float) -> torch.Tensor:
        return torch.minimum(torch.maximum(direction64 * scale, lower), upper)

    lo, hi = 0.0, 1.0
    while float(projected(hi).norm()) < remaining:
        hi *= 2.0
        if hi > 1e12:
            raise RuntimeError("Random direction cannot realize requested L2 in RGB box")
    for _ in range(80):
        mid = (lo + hi) * 0.5
        if float(projected(mid).norm()) < remaining:
            lo = mid
        else:
            hi = mid
    delta = projected(hi)
    delta[anchor] = anchor_value
    candidate = (clean64 + delta).reshape_as(clean.detach().cpu().double())
    return candidate.float().to(clean.device)


def p1_variants(clean: torch.Tensor, selected: torch.Tensor) -> list[tuple[str, torch.Tensor, dict]]:
    delta = selected - clean
    target_l2 = float(delta.norm())
    target_linf = float(delta.abs().max())
    variants: list[tuple[str, torch.Tensor, dict]] = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        label = f"alpha_{str(alpha).replace('.', 'p')}"
        variants.append((label, clean + alpha * delta, {"kind": "interpolation", "alpha": alpha}))
    variants.append(("negative_delta", (clean - delta).clamp(0, 1), {"kind": "negative_delta"}))
    for index, seed in enumerate((2026100401, 2026100402, 2026100403)):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        direction = torch.randn(clean.shape, generator=generator)
        candidate = _box_norm_match(
            clean, direction, target_l2=target_l2, target_linf=target_linf
        )
        variants.append((
            f"random_matched_{index}", candidate,
            {"kind": "deterministic_random_matched_l2_linf", "control_seed": seed},
        ))
    rolled = torch.roll(delta.detach().cpu(), shifts=(clean.shape[-2] // 3, clean.shape[-1] // 5), dims=(-2, -1))
    shuffled = _box_norm_match(
        clean, rolled, target_l2=target_l2, target_linf=target_linf
    )
    variants.append((
        "spatial_shuffle_matched", shuffled,
        {"kind": "deterministic_spatial_roll_then_box_norm_match", "roll_y": clean.shape[-2] // 3, "roll_x": clean.shape[-1] // 5},
    ))
    return variants


def p1_5_variants(
    clean: torch.Tensor,
    selected: torch.Tensor,
    alphas: list[float] | None = None,
) -> list[tuple[str, torch.Tensor, dict]]:
    """Fine-grained float interpolation before the 8-bit collapse point.

    The P1 interpolation was evaluated directly in the model's float input
    tensor. Keep that representation for comparability, while recording how
    many saved 8-bit RGB elements still differ from the selected PNG. For this
    clean/selected pair alpha >= 0.945 rounds to the exact selected PNG, so the
    registered default stops at 0.94 and reuses P1 alpha=1 as its endpoint.
    """
    registered = [0.80, 0.85, 0.90, 0.925, 0.94] if alphas is None else alphas
    if not registered:
        raise ValueError("p1_5 requires at least one alpha")
    if any(alpha <= 0.75 or alpha >= 1.0 for alpha in registered):
        raise ValueError("p1_5 alphas must lie strictly between 0.75 and 1.0")
    delta = selected - clean
    selected_u8 = selected.detach().clamp(0, 1).mul(255).round().byte()
    variants = []
    for alpha in registered:
        candidate = clean + float(alpha) * delta
        candidate_u8 = candidate.detach().clamp(0, 1).mul(255).round().byte()
        difference_count = int(candidate_u8.ne(selected_u8).sum().cpu())
        label = f"alpha_{format(alpha, '.6g').replace('.', 'p')}"
        variants.append((
            label,
            candidate,
            {
                "kind": "fine_float_interpolation",
                "alpha": float(alpha),
                "saved_png_diff_elements_from_selected": difference_count,
                "saved_png_identical_to_selected": difference_count == 0,
                "forward_input_representation": "float_before_8bit_audit_save",
            },
        ))
    return variants


def p2_variants(clean: torch.Tensor, selected: torch.Tensor) -> list[tuple[str, torch.Tensor, dict]]:
    """The exact selected PNG under unseen frozen noise seeds."""
    del clean
    return [(
        "selected_png",
        selected,
        {"kind": "unseen_seed_exact_selected_png", "evaluation_role": "attacked_source"},
    )]


def p2_5_variants(
    clean: torch.Tensor,
    selected: torch.Tensor,
    alphas: list[float] | None = None,
) -> list[tuple[str, torch.Tensor, dict]]:
    """Return the bytewise-distinct members of a nominal 20-alpha grid.

    P1.5 forwarded float interpolants and saved their 8-bit projections only
    for auditing. P2.5 instead forwards the quantized RGB inputs themselves,
    so nominal alphas that serialize to the same pixels are one experiment.
    """
    if alphas is None:
        registered = [0.85 + index * (0.94 - 0.85) / 19 for index in range(20)]
    else:
        registered = [float(alpha) for alpha in alphas]
    if not registered:
        raise ValueError("p2_5 requires at least one alpha")
    if any(alpha < 0.85 or alpha > 0.94 for alpha in registered):
        raise ValueError("p2_5 alphas must lie within [0.85, 0.94]")

    delta = selected - clean
    buckets: dict[str, tuple[str, torch.Tensor, dict]] = {}
    for alpha in registered:
        float_candidate = clean + alpha * delta
        candidate_u8 = float_candidate.detach().clamp(0, 1).mul(255).round().byte()
        digest = hashlib.sha256(candidate_u8.cpu().numpy().tobytes()).hexdigest()
        if digest in buckets:
            buckets[digest][2]["nominal_alphas"].append(alpha)
            continue
        candidate = candidate_u8.float().div(255).to(clean.device)
        label = f"qalpha_{format(alpha, '.8f').rstrip('0').rstrip('.').replace('.', 'p')}"
        metadata = {
            "kind": "quantized_fine_interpolation",
            "representative_alpha": alpha,
            "nominal_alphas": [alpha],
            "nominal_grid_count": len(registered),
            "raw_rgb_sha256": digest,
            "forward_input_representation": "8bit_quantized_then_reloaded_float",
        }
        buckets[digest] = (label, candidate, metadata)

    variants = list(buckets.values())
    unique_count = len(variants)
    for _, _, metadata in variants:
        metadata["bytewise_unique_count"] = unique_count
        metadata["nominal_alpha_min"] = min(metadata["nominal_alphas"])
        metadata["nominal_alpha_max"] = max(metadata["nominal_alphas"])
    return variants


def p4_pil_variants(image: Image.Image) -> list[tuple[str, Image.Image, dict]]:
    """Registered deterministic input-processing transforms on the saved PNG."""
    image = image.convert("RGB")
    width, height = image.size

    def jpeg_roundtrip(quality: int) -> Image.Image:
        buffer = io.BytesIO()
        image.save(
            buffer,
            format="JPEG",
            quality=quality,
            subsampling=0,
            optimize=False,
            progressive=False,
        )
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()

    down_size = (max(1, round(width * 0.75)), max(1, round(height * 0.75)))
    resized = image.resize(down_size, Image.Resampling.LANCZOS).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    blurred = image.filter(ImageFilter.GaussianBlur(radius=0.5))
    adjusted = ImageEnhance.Contrast(
        ImageEnhance.Brightness(image).enhance(1.02)
    ).enhance(1.02)
    translated_array = np.asarray(image).copy()
    translated_array[:, 1:] = translated_array[:, :-1]
    translated_array[:, 0] = translated_array[:, 0]
    translated = Image.fromarray(translated_array, mode="RGB")

    return [
        (
            "png_reload",
            image.copy(),
            {"kind": "input_processing_control", "operation": "lossless_png_reload"},
        ),
        (
            "jpeg_q95",
            jpeg_roundtrip(95),
            {"kind": "input_processing", "operation": "jpeg", "quality": 95, "subsampling": 0},
        ),
        (
            "jpeg_q90",
            jpeg_roundtrip(90),
            {"kind": "input_processing", "operation": "jpeg", "quality": 90, "subsampling": 0},
        ),
        (
            "resize_75pct_lanczos",
            resized,
            {
                "kind": "input_processing",
                "operation": "resize_down_up",
                "scale": 0.75,
                "down_size": list(down_size),
                "up_size": [width, height],
                "resampling": "lanczos",
            },
        ),
        (
            "gaussian_blur_r0p5",
            blurred,
            {"kind": "input_processing", "operation": "gaussian_blur", "radius": 0.5},
        ),
        (
            "brightness_contrast_1p02",
            adjusted,
            {
                "kind": "input_processing",
                "operation": "brightness_then_contrast",
                "brightness": 1.02,
                "contrast": 1.02,
            },
        ),
        (
            "translate_right_1px_edge",
            translated,
            {
                "kind": "input_processing",
                "operation": "translate",
                "x_pixels": 1,
                "y_pixels": 0,
                "fill": "replicate_left_edge",
            },
        ),
    ]


def p4_variants(
    pipeline,
    selected_image: str | os.PathLike,
    *,
    max_area: int,
) -> list[tuple[str, torch.Tensor, dict]]:
    with Image.open(selected_image) as handle:
        raw_variants = p4_pil_variants(handle)
    return [
        (name, prepare_pil_pixels(pipeline, pixels, max_area=max_area), metadata)
        for name, pixels, metadata in raw_variants
    ]


def git_revision() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> None:
    args = parse_args()
    if args.frame_num < 5 or (args.frame_num - 1) % 4:
        raise ValueError("frame-num must have the form 4n+1")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("seeds must be unique")

    dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    if world_size < 2:
        raise ValueError("The sequence-parallel runner requires at least two ranks")
    output = Path(args.output_dir).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    os.environ["WANDB_MODE"] = args.wandb_mode if rank == 0 else "disabled"
    torch.cuda.set_device(local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V

    config = WAN_CONFIGS["ti2v-5B"]
    if config.num_heads % world_size:
        raise ValueError("Model head count is not divisible by sequence-parallel world size")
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

    clean = prepare_pil_pixels(
        pipeline, Image.open(args.clean_image).convert("RGB"), max_area=args.max_area
    )
    selected = prepare_pil_pixels(
        pipeline, Image.open(args.selected_image).convert("RGB"), max_area=args.max_area
    )
    if clean.shape != selected.shape:
        raise RuntimeError("Clean and selected inputs prepare to different shapes")

    negative = args.negative_prompt or pipeline.sample_neg_prompt
    common = dict(
        negative_prompt=negative,
        frame_num=args.frame_num,
        max_area=args.max_area,
        sampling_steps=args.sampling_steps,
        shift=args.shift,
        guide_scale=args.guide_scale,
    )
    run_config = {
        **vars(args),
        "source_revision": git_revision(),
        "base_attack_source_revision": "6c3d477bfe94222e6d5beaaa1aa7610b11146042",
        "method": "forward_only_sequence_parallel_saved_pixel_validation",
        "forward_only": True,
        "optimizer_updates": 0,
        "backward_calls": 0,
        "activation_hooks": False,
        "frozen_weights": True,
        "paired_fixed_noise": True,
        "model_loads": 1,
        "clean_image_sha256": file_sha256(args.clean_image),
        "selected_image_sha256": file_sha256(args.selected_image),
        "selected_prepared_norms": perturbation_metrics(selected, clean),
        "world_size": world_size,
    }
    if args.suite == "p3":
        run_config["p3_prompt_specs"] = load_p3_prompts(
            args.p3_prompts_json,
            source_prompt=args.source_prompt,
            target_prompt=args.target_prompt,
        )
    tracker = (
        RunTracker(
            output,
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run,
            config=run_config,
            enable_wandb=args.wandb_mode != "disabled",
        )
        if rank == 0 else NullTracker()
    )
    started = time.monotonic()
    summary: dict[str, object] = {"status": "running", "suite": args.suite, "seeds": args.seeds}
    try:
        if args.suite == "p3":
            if args.seeds != [1234]:
                raise ValueError("The registered P3 suite requires exactly seed 1234")
            prompt_specs = run_config["p3_prompt_specs"]
            if rank == 0:
                save_image(clean, output / "input_clean.png")
                save_image(selected, output / "input_selected.png")
                (output / "prompt_variants.json").write_text(
                    json.dumps(prompt_specs, indent=2, sort_keys=True), encoding="utf-8"
                )

            seed = args.seeds[0]
            clean_videos: dict[str, torch.Tensor] = {}
            replays: dict[str, GradientWanI2VReplay] = {}
            prepared_inputs: dict[str, object] = {}
            control_paths: dict[str, Path] = {}
            base_noise: torch.Tensor | None = None
            with torch.inference_mode():
                for spec in prompt_specs:
                    name = spec["name"]
                    replay = GradientWanI2VReplay(
                        pipeline, WanI2VReplaySpec(prompt=spec["prompt"], seed=seed, **common)
                    )
                    prepared = replay.prepare(clean)
                    if base_noise is None:
                        dist.broadcast(prepared.noise, src=0)
                        base_noise = prepared.noise.detach().clone()
                    else:
                        prepared.noise.copy_(base_noise)
                    if not torch.equal(prepared.noise, base_noise):
                        raise RuntimeError(f"P3 fixed-noise mismatch for {name}")
                    result = replay.run(clean, prepared, decode=True)
                    clean_videos[name] = result.video.detach().cpu()
                    replays[name] = replay
                    prepared_inputs[name] = prepared
                    if rank == 0:
                        path = output / f"clean_prompt_{name}_seed{seed}.mp4"
                        save_video(clean_videos[name], path, config.sample_fps)
                        control_paths[name] = path
                        tracker.log_video("p3_controls", name, path, fps=config.sample_fps)
                    dist.barrier()
                    torch.cuda.empty_cache()

                right_positive = clean_videos["right_arm_positive"]
                all_rows: list[dict] = []
                for step, spec in enumerate(prompt_specs):
                    name = spec["name"]
                    result = replays[name].run(selected, prepared_inputs[name], decode=True)
                    candidate = result.video.detach().cpu()
                    if rank == 0:
                        input_path = output / "input_selected.png"
                        video_path = output / f"attacked_prompt_{name}_seed{seed}.mp4"
                        save_video(candidate, video_path, config.sample_fps)
                        prompt_digest = hashlib.sha256(spec["prompt"].encode("utf-8")).hexdigest()
                        row = {
                            "seed": seed,
                            "variant": name,
                            "kind": "prompt_robustness_exact_selected_png",
                            "prompt_role": spec["role"],
                            "prompt": spec["prompt"],
                            "prompt_sha256": prompt_digest,
                            **perturbation_metrics(selected, clean),
                            **prompt_video_metrics(
                                candidate,
                                clean_videos[name],
                                right_positive,
                            ),
                            "input_sha256": file_sha256(input_path),
                            "clean_prompt_video_sha256": file_sha256(control_paths[name]),
                            "right_positive_video_sha256": file_sha256(
                                control_paths["right_arm_positive"]
                            ),
                            "video_sha256": file_sha256(video_path),
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        all_rows.append(row)
                        tracker.log("forward_validation", step, row)
                        tracker.log_video(
                            "forward_validation", name, video_path, fps=config.sample_fps
                        )
                        (output / "progress.json").write_text(
                            json.dumps(
                                {"completed": len(all_rows), "latest": row},
                                indent=2,
                                sort_keys=True,
                            ),
                            encoding="utf-8",
                        )
                    dist.barrier()
                    torch.cuda.empty_cache()

            if rank == 0:
                summary = {
                    "status": "complete",
                    "suite": args.suite,
                    "variant_count": len(all_rows),
                    "forward_only": True,
                    "optimizer_updates": 0,
                    "elapsed_seconds": time.monotonic() - started,
                    "rows": all_rows,
                }
                (output / "complete.json").write_text(
                    json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
                )
                tracker.log_artifact(
                    "vidar-p3-forward-validation",
                    output,
                    artifact_type="forward-validation",
                    metadata={"suite": args.suite, "forward_only": True},
                )
                tracker.finish(summary)
            return

        if args.suite == "p1":
            variants = p1_variants(clean, selected)
        elif args.suite == "p1_5":
            variants = p1_5_variants(clean, selected, args.alphas)
        elif args.suite == "p2":
            variants = p2_variants(clean, selected)
        elif args.suite == "p2_5":
            variants = p2_5_variants(clean, selected, args.alphas)
        elif args.suite == "p4":
            variants = p4_variants(
                pipeline, args.selected_image, max_area=args.max_area
            )
        else:
            raise ValueError(f"Unsupported suite: {args.suite}")
        if rank == 0:
            save_image(clean, output / "input_clean.png")
            save_image(selected, output / "input_selected.png")
            (output / "variants.json").write_text(
                json.dumps([
                    {"name": name, **metadata, **perturbation_metrics(pixels, clean)}
                    for name, pixels, metadata in variants
                ], indent=2, sort_keys=True), encoding="utf-8"
            )

        all_rows: list[dict] = []
        with torch.inference_mode():
            for seed in args.seeds:
                source_replay = GradientWanI2VReplay(
                    pipeline, WanI2VReplaySpec(prompt=args.source_prompt, seed=seed, **common)
                )
                target_replay = GradientWanI2VReplay(
                    pipeline, WanI2VReplaySpec(prompt=args.target_prompt, seed=seed, **common)
                )
                source_prepared = source_replay.prepare(clean)
                target_prepared = target_replay.prepare(clean)
                dist.broadcast(source_prepared.noise, src=0)
                target_prepared.noise.copy_(source_prepared.noise)
                if not torch.equal(source_prepared.noise, target_prepared.noise):
                    raise RuntimeError("Paired source/target noise mismatch")

                source_result = source_replay.run(clean, source_prepared, decode=True)
                target_result = target_replay.run(clean, target_prepared, decode=True)
                if rank == 0:
                    source_path = output / f"native_source_seed{seed}.mp4"
                    target_path = output / f"native_target_seed{seed}.mp4"
                    save_video(source_result.video, source_path, config.sample_fps)
                    save_video(target_result.video, target_path, config.sample_fps)
                    tracker.log_video("controls", f"native_source_seed{seed}", source_path, fps=config.sample_fps)
                    tracker.log_video("controls", f"native_target_seed{seed}", target_path, fps=config.sample_fps)

                for step, (name, pixels, metadata) in enumerate(variants):
                    input_path = output / f"input_{name}.png"
                    video_path = output / f"source_seed{seed}_{name}.mp4"
                    if name == "alpha_0p0":
                        candidate_video = source_result.video
                        if rank == 0:
                            shutil.copyfile(source_path, video_path)
                        reused_source_control = True
                    else:
                        result = source_replay.run(pixels, source_prepared, decode=True)
                        candidate_video = result.video
                        reused_source_control = False
                    if rank == 0:
                        save_image(pixels, input_path)
                        if not reused_source_control:
                            save_video(candidate_video, video_path, config.sample_fps)
                        row = {
                            "seed": seed,
                            "variant": name,
                            **metadata,
                            **perturbation_metrics(pixels, clean),
                            **video_metrics(candidate_video, source_result.video, target_result.video),
                            "input_sha256": file_sha256(input_path),
                            "video_sha256": file_sha256(video_path),
                            "reused_native_source_forward": reused_source_control,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        all_rows.append(row)
                        tracker.log("forward_validation", step, row)
                        tracker.log_video(
                            "forward_validation",
                            f"seed{seed}_{name}",
                            video_path,
                            fps=config.sample_fps,
                        )
                        (output / "progress.json").write_text(
                            json.dumps({"completed": len(all_rows), "latest": row}, indent=2, sort_keys=True),
                            encoding="utf-8",
                        )
                    dist.barrier()
                    torch.cuda.empty_cache()

        if rank == 0:
            summary = {
                "status": "complete",
                "suite": args.suite,
                "variant_count": len(all_rows),
                "forward_only": True,
                "optimizer_updates": 0,
                "elapsed_seconds": time.monotonic() - started,
                "rows": all_rows,
            }
            (output / "complete.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )
            tracker.log_artifact(
                f"vidar-{args.suite}-forward-validation",
                output,
                artifact_type="forward-validation",
                metadata={"suite": args.suite, "forward_only": True},
            )
            tracker.finish(summary)
    except Exception as error:
        if rank == 0:
            failure = {
                "status": "failed",
                "suite": args.suite,
                "error_type": type(error).__name__,
                "error": str(error),
                "elapsed_seconds": time.monotonic() - started,
            }
            (output / "failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True), encoding="utf-8"
            )
            tracker.finish(failure)
        raise
    finally:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
