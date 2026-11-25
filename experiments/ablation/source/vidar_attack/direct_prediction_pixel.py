"""Clean-start RGB optimization of the original stage2 prediction objective.

No learned offsets, H banks, frame-MSE substitution, or prefix-gradient change.
"""
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from PIL import Image

from .conservative_fit import HistoricalThresholdRule, fit_conservative
from .distributed_media import publish_rank_zero_result
from .efficiency_screen import save_atomic
from .optimizers import OptimizerSpec
from .replay import prepare_pil_pixels
from .zero_d0_teacher import RULE, decoded, save_raw_video, sha, tensor_sha, video_ratio

SPEC = OptimizerSpec(name='adam', lr=.0003, beta1=.9, beta2=.999, epsilon=1e-8)


def validate_plan(plan):
    if (plan['purpose'] != 'direct_clean_pixel_stage2_prediction_ablation'
            or plan['skip_stage1'] is not True or plan['skip_stage2_teacher'] is not True
            or plan['reuse_fitted_parameters'] is not False
            or plan['stages'] != ['direct_pixel_prediction']
            or plan['pixel_optimizer'] != SPEC.config()
            or plan['prediction_rule'] != RULE
            or plan['pixel_initialization'] != 'exact_clean_prepared_rgb_with_fresh_empty_adam'
            or plan['offset_intervention'] is not False
            or plan['frozen_teacher_bank_used'] is not False
            or plan['decoded_frame_rgb_mse'] is not False
            or plan['added_norm_constraint'] is not False
            or plan['valid_rgb_projection'] != [0, 1]
            or plan['seed'] != 1234 or plan['update_cap'] is not None
            or plan['fit_wall_cap_seconds'] is not None
            or plan['checkpoint_interval'] != 12 or plan['video_interval'] != 30):
        raise ValueError('Direct prediction-pixel registration differs')
    controls = dict(frame_num=81, sampling_steps=40, max_area=471040, guide_scale=5., shift=5.)
    if any(plan['native_settings'][k] != v for k, v in controls.items()):
        raise ValueError('Direct pixel native controls differ')


def prediction_objective(pixels, *, gradient, replay, prepared, target_steps,
                         source_steps, encode, gradient_fn, loss_fn, clear_cache):
    """Same 40 normalized prediction terms; gradients flow to RGB via the VAE."""
    device = pixels.device
    with torch.no_grad():
        snapshot_encoded = encode(replay, pixels.detach()).detach()
        trajectory = replay.run_encoded(snapshot_encoded, prepared, decode=False,
                                        capture_steps=True, capture_device='cpu')
    if (trajectory.latent_inputs is None or trajectory.predictions is None
            or len(trajectory.latent_inputs) != 40 or len(trajectory.predictions) != 40
            or len(target_steps.predictions) != 40 or len(source_steps.predictions) != 40):
        raise ValueError('Direct pixel all-call trajectory incomplete')
    live_encoded = encode(replay, pixels) if gradient else snapshot_encoded
    accumulated = torch.zeros_like(live_encoded) if gradient else None
    losses = []
    fidelity = 0.
    for index in range(40):
        target = target_steps.predictions[index].to(device)
        reference = source_steps.predictions[index].to(device)
        if gradient:
            state = trajectory.latent_inputs[index].to(device)
            result = replay.single_call_encoded(live_encoded, prepared,
                latent_state=state, timestep_index=index)
            candidate = result.prediction
            fidelity = max(fidelity, float((candidate.detach() -
                trajectory.predictions[index].to(device)).abs().max()))
        else:
            state = result = None
            candidate = trajectory.predictions[index].to(device)
        loss = loss_fn(candidate, target, reference)
        losses.append(float(loss.detach()))
        if gradient:
            accumulated.add_(gradient_fn(loss, live_encoded) / 40)
        del target, reference, state, result, candidate, loss
        clear_cache('call')
    grad = torch.autograd.grad(live_encoded, pixels, grad_outputs=accumulated)[0] if gradient else None
    report = dict(loss=sum(losses) / 40, denoising_call_count=40, call_losses=losses,
        call_loss_max=max(losses), call_loss_std=float(torch.tensor(losses).std(unbiased=False)),
        single_call_replay_max_error=fidelity,
        conditioning_encode_calls=2 if gradient else 1,
        vae_backward_calls=1 if gradient else 0,
        prefix_gradients_truncated=True, activation_intervention=False)
    if gradient:
        report['gradient_norm'] = float(grad.norm())
    del trajectory, live_encoded, snapshot_encoded, accumulated
    clear_cache()
    return grad, report


def save_png(value, path):
    rgb = value.detach().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    Image.fromarray(rgb).save(path)


def select_pixels(root, candidates):
    controls = json.loads((root / 'control-media.json').read_text())
    target, clean = decoded(controls['target']['video_path']), decoded(controls['clean']['video_path'])
    rows = []
    for item in candidates:
        if sha(item['input_path']) != item['input_sha256'] or sha(item['video_path']) != item['video_sha256']:
            raise ValueError('Direct-pixel exact-PNG/video changed')
        rows.append({**item, **video_ratio(decoded(item['video_path']), target, clean)})
    eligible = [r for r in rows if r['target_clean_ratio'] is not None]
    if not eligible:
        raise ValueError('No positive-clean-distance pixel diagnostic')
    chosen = min(eligible, key=lambda r: (r['target_clean_ratio'], r['selected_update'], r['video_path']))
    result = dict(criterion='decoded_video_target_clean_mse_ratio', all_frames=81,
        all_three_views=True, candidates=rows, selected=chosen, selection_is_post_outcome=True,
        activation_intervention=False, attack_success_claimed=False)
    (root / 'ratio-selection.json').write_text(json.dumps(result, indent=2))
    return result


def run_direct_prediction_pixel(*, args, plan, pipeline, replay, prepared, clean,
        output, rank, tracker, save_video, fps, runner_started, run_config,
        target_steps, source_steps, encode, gradient_fn, loss_fn, clear_cache):
    validate_plan(plan)
    if (args.stage1_checkpoint or args.accepted_teacher_checkpoint
            or args.teacher_lr != SPEC.lr or args.teacher_optimizer != 'adam'
            or args.stop_after != 'teacher' or args.train_seeds != [1234]
            or args.wandb_mode != 'online'):
        raise ValueError('Direct pixel arguments/initialization differ')
    if (tensor_sha(prepared.noise) != plan['noise_sha256']
            or sha(args.image) != plan['image_sha256']
            or sha(output / 'clean_input.png') != plan['clean_png_sha256']):
        raise ValueError('Direct pixel fixed noise/image differs')
    config = {**run_config, 'purpose': plan['purpose'], 'teacher_rule': RULE,
        'prediction_rule': RULE, 'pixel_optimizer': SPEC.config(),
        'stage1_skipped': True, 'stage2_teacher_skipped': True,
        'stage1_optimizer_updates': 0, 'teacher_optimizer_updates': 0,
        'pixel_initialization': plan['pixel_initialization'], 'teacher_reused': False,
        'teacher_initialization': 'not_run', 'teacher_initialization_checkpoint': None,
        'teacher_initialization_checkpoint_sha256': None,
        'pixel_objective': plan['objective'], 'activation_intervention': False,
        'frozen_teacher_bank_used': False, 'decoded_frame_rgb_mse': False,
        'noise_sha256': tensor_sha(prepared.noise),
        'plan_sha256': sha(args.direct_prediction_pixel_plan),
        'setup_seconds_before_pixel': time.monotonic() - runner_started,
        'behavioral_evaluation': 'ordinary_exact_png_source_prompt_rollout',
        'checkpoint_policy': 'old12/30/final; extra best-drop saves disabled for matched ablation',
        'attack_success_claimed': False}
    if rank == 0:
        (output / 'direct-pixel-config.json').write_text(json.dumps(config, indent=2))
        save_atomic({'noise': prepared.noise.detach().cpu(),
                     'noise_sha256': tensor_sha(prepared.noise)}, output / 'fixed-noise.pt')
        tracker.log('direct_pixel_registration', 0, config)
    def sync():
        torch.cuda.synchronize()
        dist.barrier()
    counter = [0]
    def count(*unused):
        counter[0] += 1
    hook = [pipeline.model.register_forward_hook(count)]
    def objective(value, gradient):
        before = counter[0]
        grad, report = prediction_objective(value, gradient=gradient, replay=replay,
            prepared=prepared, target_steps=target_steps, source_steps=source_steps,
            encode=encode, gradient_fn=gradient_fn, loss_fn=loss_fn, clear_cache=clear_cache)
        actual = counter[0] - before
        if actual != (160 if gradient else 80):
            raise ValueError('Direct pixel actual CFG branch count differs')
        if gradient and report['single_call_replay_max_error'] > 1e-6:
            raise ValueError('Direct pixel native-prefix fidelity failed')
        return grad, {**report, 'actual_cfg_branch_forward_calls': actual,
                      'denoiser_backward_calls': 40 if gradient else 0}
    def evaluate(value, update, directory, arm_tracker):
        sync()
        started = time.monotonic()
        hook[0].remove()
        png = directory / 'input.png'
        saved = directory / 'continuous-pixels.pt'
        def save_inputs():
            save_png(value, png)
            save_atomic({'pixels': value.detach().cpu(), 'selected_update': update}, saved)
            return {'png_sha256': sha(png)}
        publish_rank_zero_result(save_inputs, rank=rank)
        reloaded = prepare_pil_pixels(pipeline, Image.open(png).convert('RGB'), max_area=args.max_area)
        with torch.no_grad():
            result = replay.run(reloaded, prepared, decode=True)
        def publish():
            raw = save_raw_video(result.video, directory / 'ordinary_pixel_raw.pt')
            video = directory / 'ordinary_pixel.mp4'
            save_video(result.video, video, fps)
            arm_tracker.log_video('direct_pixel_diagnostics', directory.name, video, fps=fps)
            delta = (reloaded - clean).double()
            record = {**raw, 'video_path': str(video), 'video_sha256': sha(video),
                'input_path': str(png), 'input_sha256': sha(png),
                'continuous_path': str(saved), 'continuous_sha256': sha(saved),
                'continuous_tensor_sha256': tensor_sha(value),
                'selected_update': update, 'cadence': directory.name,
                'source_prompt': args.source_prompt, 'seed': 1234,
                'activation_intervention': False, 'evaluation_kind': 'ordinary_exact_png_direct_pixel',
                'optimizer_updates_during_replay': 0, 'cfg_branch_forward_calls': 80,
                'denoiser_backward_calls': 0, 'png_l2': float(delta.norm()),
                'png_linf': float(delta.abs().max()), 'epsilon_005_eligible': bool(delta.abs().max() <= .05),
                'attack_success_claimed': False, 'evaluation_seconds': time.monotonic() - started}
            (directory / 'media-provenance.json').write_text(json.dumps(record, indent=2))
            return record
        metadata = publish_rank_zero_result(publish, rank=rank)
        del result, reloaded
        hook[0] = pipeline.model.register_forward_hook(count)
        return metadata
    try:
        best, fit = fit_conservative(initial=clean, objective=objective, spec=SPEC,
            rule=HistoricalThresholdRule(**RULE), root=output / 'pixel', rank=rank,
            tracker=tracker, synchronize=sync, stage='direct_pixel_prediction',
            clamp_pixels=True, checkpoint_interval=12, video_interval=30,
            video_callback=evaluate, expected_initial_loss=1.)
        sync()
        _, continuous_score = objective(best, gradient=False)
        if abs(continuous_score['loss'] - fit['best_loss']) > 1e-6:
            raise ValueError('Final direct-pixel continuous native score differs')
        directory = output / 'pixel/final-feature-best'
        publish_rank_zero_result(lambda: directory.mkdir(exist_ok=False), rank=rank)
        final = evaluate(best, fit['best_update'], directory, tracker)
        reloaded = prepare_pil_pixels(pipeline, Image.open(final['input_path']).convert('RGB'), max_area=args.max_area)
        _, png_score = objective(reloaded, gradient=False)
        candidates = [*fit['intermediate_replays'], final]
        selection = publish_rank_zero_result(lambda: select_pixels(output, candidates), rank=rank)
        g, e = fit['gradient_evaluations'], fit['objective_evaluations']
        complete = dict(purpose=plan['purpose'], stage1_skipped=True, stage2_teacher_skipped=True,
            pixel=fit, feature_best_final_replay=final, evaluation_selection=selection['selected'],
            final_continuous_rescore=continuous_score, final_png_rescore=png_score,
            png_rounding_loss_difference=png_score['loss'] - continuous_score['loss'],
            all_replays=candidates, fit_cfg_branch_forward_calls=160*g + 80*(e-g),
            replay_cfg_branch_forward_calls=80*len(candidates), control_cfg_branch_forward_calls=160,
            final_rescore_cfg_branch_forward_calls=160,
            total_cfg_branch_forward_calls=160*g + 80*(e-g) + 80*len(candidates) + 160 + 160,
            total_denoiser_backwards=40*g, fit_conditioning_encode_calls=e+g,
            total_fit_vae_backwards=g,
            elapsed_seconds_including_model_setup_controls_fit_replays_selection=time.monotonic() - runner_started,
            activation_intervention=False, attack_success_claimed=False,
            no_midm_or_physical_execution=True)
        if rank == 0:
            tracker.finish(complete)
            (output / 'complete.json').write_text(json.dumps(complete, indent=2))
    finally:
        hook[0].remove()
