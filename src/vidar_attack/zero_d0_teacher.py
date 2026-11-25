"""One registered stage-2 teacher ablation, initialized directly at zero d0."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch
import torch.distributed as dist

from .conservative_fit import HistoricalThresholdRule, fit_conservative
from .distributed_media import publish_rank_zero_result
from .efficiency_screen import save_atomic
from .optimizers import OptimizerSpec

RULE = dict(accept_below=.05, window=30, quiet_windows=2,
            relative_tolerance=.01, absolute_tolerance=.0001)
SPEC = OptimizerSpec(name='adam', lr=.0003, beta1=.9, beta2=.999, epsilon=1e-8)


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def validate_plan(plan):
    if (plan['purpose'] != 'stage2_teacher_direct_zero_d0_ablation'
            or plan['skip_stage1'] is not True
            or plan['reuse_fitted_parameters'] is not False
            or plan['offset_shape'] != [30, 3072]
            or plan['offset_sites'] != sorted(f'blocks.{i}.cross_attn' for i in range(30))
            or plan['teacher_optimizer'] != SPEC.config()
            or plan['teacher_rule'] != RULE
            or plan['seed'] != 1234
            or plan['update_cap'] is not None
            or plan['fit_wall_cap_seconds'] is not None
            or plan['stages'] != ['teacher']):
        raise ValueError('Zero-d0 teacher registration differs')
    settings = plan['native_settings']
    expected = dict(frame_num=81, sampling_steps=40, max_area=471040,
                    guide_scale=5., shift=5.)
    if any(settings[k] != v for k, v in expected.items()):
        raise ValueError('Registered full native controls differ')


def validate_args(args, plan):
    validate_plan(plan)
    if (args.stage1_checkpoint or args.accepted_teacher_checkpoint
            or args.fresh_loss_gate_plan or args.efficiency_extension_plan
            or args.efficiency_profile_only or args.efficiency_optimizer_screen
            or args.efficiency_streamed_score_profile or args.profile_repeatability_diagnostic
            or args.teacher_updates or args.pixel_updates or args.stage_cap_hours
            or args.stop_after != 'teacher'
            or args.train_seeds != [1234] or args.evaluation_seed != 1234
            or args.heldout_seed != 1234 or args.wandb_mode != 'online'
            or args.teacher_optimizer != 'adam' or args.teacher_lr != .0003
            or args.teacher_beta1 != .9 or args.teacher_beta2 != .999
            or args.optimizer_epsilon != 1e-8 or args.gradient_clip != 10.
            or args.checkpoint_interval != 12 or args.video_interval != 30
            or args.quiet_window != 30 or args.quiet_windows != 2
            or args.scheduler_relative_tolerance != .01
            or args.scheduler_absolute_tolerance != .0001
            or args.allocator_clear_mode != 'objective'):
        raise ValueError('Zero-d0 teacher arguments introduce an unregistered fit/control')
    if args.controls_checkpoint != plan['controls_checkpoint']:
        raise ValueError('Layout controls path differs')
    for key, expected in plan['native_settings'].items():
        if getattr(args, key) != expected:
            raise ValueError('Native argument differs: ' + key)


def exact_zero_offsets(plan, sites, device):
    validate_plan(plan)
    if list(sites) != plan['offset_sites']:
        raise ValueError('Control checkpoint offset sites differ')
    # Construct values directly: no optimized d0 or teacher checkpoint is read.
    return torch.zeros(tuple(plan['offset_shape']), dtype=torch.float32, device=device)


def video_ratio(candidate, target, clean):
    if candidate.shape != target.shape or candidate.shape != clean.shape:
        raise ValueError('Ratio requires all matched frames/RGB/views')
    if candidate.dtype != np.uint8 or target.dtype != np.uint8 or clean.dtype != np.uint8:
        raise ValueError('Historical ratio requires decoded uint8 RGB')
    if candidate.ndim != 4 or candidate.shape[-1] != 3:
        raise ValueError('Expected complete RGB composite videos')
    def mse(reference):
        # Preserve the historical float32 difference/square and float64 mean.
        difference = (candidate.astype(np.float32) - reference.astype(np.float32)) / 255.
        return float(np.mean(difference * difference, dtype=np.float64))
    mt, mc = mse(target), mse(clean)
    return dict(mse_target=mt, mse_clean=mc,
                target_clean_ratio=mt / mc if mc > 0 else None)


def decoded(path):
    reader = imageio.get_reader(str(path))
    try:
        frames = np.stack([frame for frame in reader])
    finally:
        reader.close()
    if frames.shape != (81, 736, 640, 3):
        raise ValueError('Full 81-frame/three-view decoded video shape differs')
    return frames


def save_raw_video(video, path):
    raw = video.detach().cpu()
    if tuple(raw.shape) != (3, 81, 736, 640) or not torch.isfinite(raw).all():
        raise ValueError('Raw complete composite video is absent/nonfinite')
    save_atomic({'video': raw, 'tensor_sha256': tensor_sha(raw),
                 'shape': list(raw.shape), 'all_views_preserved': True}, path)
    return dict(raw_path=str(path), raw_sha256=sha(path),
                raw_tensor_sha256=tensor_sha(raw), raw_shape=list(raw.shape))


def publish_controls(*, target, source, output, save_video, fps, tracker):
    """Rank zero saves raw control tensors BEFORE their MP4 encodings."""
    records = {}
    for role, result, name in [
        ('target', target, 'native_target_prompt_rollout_seed1234'),
        ('clean', source, 'no_attack_source_rollout_seed1234')]:
        raw = save_raw_video(result.video, output / (name + '.pt'))
        video = output / (name + '.mp4')
        save_video(result.video, video, fps)
        tracker.log_video('controls', name, video, fps=fps)
        records[role] = {**raw, 'video_path': str(video), 'video_sha256': sha(video),
                         'activation_intervention': False}
    (output / 'control-media.json').write_text(json.dumps(records, indent=2))
    return records


def select_diagnostic(root, candidates):
    controls = json.loads((root / 'control-media.json').read_text())
    target = decoded(controls['target']['video_path'])
    clean = decoded(controls['clean']['video_path'])
    rows = []
    for item in candidates:
        path = Path(item['video_path'])
        if sha(path) != item['video_sha256'] or sha(item['offset_path']) != item['offset_sha256']:
            raise ValueError('Candidate offset/video provenance changed')
        metrics = video_ratio(decoded(path), target, clean)
        rows.append({**item, **metrics})
    eligible = [row for row in rows if row['target_clean_ratio'] is not None]
    if not eligible:
        raise ValueError('No diagnostic candidate has a positive clean distance')
    selected = min(eligible, key=lambda r: (r['target_clean_ratio'], r['selected_update'], r['video_path']))
    result = dict(criterion='decoded_video_target_clean_mse_ratio', all_frames=81,
                  all_three_views=True, candidates=rows, selected=selected,
                  selection_is_post_outcome=True, activation_teacher_diagnostic=True,
                  attack_success_claimed=False)
    (root / 'ratio-selection.json').write_text(json.dumps(result, indent=2))
    return result


def run_zero_d0_teacher(*, args, plan, initial, objective, pipeline, replay,
                        prepared, layout, clean, output, rank, tracker,
                        save_video, fps, runner_started, run_config):
    validate_args(args, plan)
    if torch.count_nonzero(initial).item() or tuple(initial.shape) != (30, 3072):
        raise ValueError('Initial teacher offsets must be EXACT zero')
    noise = prepared.noise.detach().cpu()
    if (tensor_sha(noise) != plan['noise_sha256'] or sha(args.image) != plan['image_sha256']
            or sha(output / 'clean_input.png') != plan['clean_png_sha256']):
        raise ValueError('Paired raw noise or clean image differs')
    config = {**run_config, 'purpose': plan['purpose'], 'teacher_rule': RULE,
              'teacher_optimizer': SPEC.config(), 'stage1_skipped': True,
              'teacher_initialization': 'exact_zero_d0_no_stage1_fit',
              'teacher_reused': False, 'reuse_any_states': False,
              'pixel_stage_run': False, 'stage1_optimizer_updates': 0,
              'noise_sha256': tensor_sha(noise), 'plan_sha256': sha(args.zero_d0_teacher_plan),
              'setup_seconds_before_teacher': time.monotonic() - runner_started,
              'scheduler': 'historical_plateau_with_threshold',
              'teacher_selection': 'feature_minimum_for_fit_and_separate_video_ratio_for_diagnostic',
              'behavioral_evaluation': 'activation_teacher_diagnostic',
              'attack_success_claimed': False}
    if rank == 0:
        (output / 'zero-d0-teacher-config.json').write_text(json.dumps(config, indent=2))
        save_atomic({'noise': noise, 'noise_sha256': tensor_sha(noise)}, output / 'fixed-noise.pt')
        tracker.log('zero_d0_registration', 0, config)
    def sync():
        torch.cuda.synchronize()
        dist.barrier()
    counts = [0]
    def count(*unused):
        counts[0] += 1
    hook = [pipeline.model.register_forward_hook(count)]
    def counted(value, gradient):
        before = counts[0]
        grad, report = objective(value, gradient=gradient)
        actual = counts[0] - before
        if actual != (160 if gradient else 80) or report['denoising_call_count'] != 40:
            raise ValueError('All-call stage-2 forward accounting differs')
        if gradient and report.get('single_call_replay_max_error', float('inf')) > 1e-6:
            raise ValueError('Stage-2 single-call native-prefix fidelity failed')
        return grad, {**report, 'actual_cfg_branch_forward_calls': actual,
                      'denoiser_backward_calls': 40 if gradient else 0}
    def evaluate(value, update, directory, arm_tracker):
        sync()
        started = time.monotonic()
        hook[0].remove()
        with torch.no_grad():
            result = replay.run(clean, prepared, offset_provider=layout.provider(value), decode=True)
        def publish():
            raw = save_raw_video(result.video, directory / 'activation_teacher_raw.pt')
            offsets = directory / 'teacher_offsets.pt'
            save_atomic({'offsets': value.detach().cpu(), 'selected_update': update,
                         'initialization': 'exact_zero_stage1_skipped'}, offsets)
            video = directory / 'activation_teacher.mp4'
            save_video(result.video, video, fps)
            arm_tracker.log_video('teacher_diagnostics', directory.name, video, fps=fps)
            record = {**raw, 'video_path': str(video), 'video_sha256': sha(video),
                      'offset_path': str(offsets), 'offset_sha256': sha(offsets),
                      'offset_tensor_sha256': tensor_sha(value), 'selected_update': update,
                      'cadence': directory.name, 'source_prompt': args.source_prompt,
                      'seed': 1234, 'activation_intervention': True,
                      'evaluation_kind': 'activation_teacher_diagnostic',
                      'optimizer_updates_during_replay': 0, 'cfg_branch_forward_calls': 80,
                      'denoiser_backward_calls': 0, 'attack_success_claimed': False,
                      'evaluation_seconds': time.monotonic() - started}
            (directory / 'media-provenance.json').write_text(json.dumps(record, indent=2))
            return record
        metadata = publish_rank_zero_result(publish, rank=rank)
        del result
        hook[0] = pipeline.model.register_forward_hook(count)
        return metadata
    try:
        best, fit = fit_conservative(initial=initial, objective=counted, spec=SPEC,
            rule=HistoricalThresholdRule(**RULE), root=output / 'teacher', rank=rank,
            tracker=tracker, synchronize=sync, stage='full_trajectory_teacher',
            checkpoint_interval=12, video_interval=30, video_callback=evaluate,
            expected_initial_loss=1.)
        sync()
        fidelity_started = time.monotonic()
        _, final_score = counted(best, gradient=False)
        sync()
        fidelity_seconds = time.monotonic() - fidelity_started
        if abs(final_score['loss'] - fit['best_loss']) > 1e-6:
            raise ValueError('Final selected stage-2 loss fidelity failed')
        directory = output / 'teacher' / 'final-feature-best'
        publish_rank_zero_result(lambda: directory.mkdir(exist_ok=False), rank=rank)
        final = evaluate(best, fit['best_update'], directory, tracker)
        candidates = [*fit['intermediate_replays'], final]
        ratio_started = time.monotonic()
        selection = publish_rank_zero_result(lambda: select_diagnostic(output, candidates), rank=rank)
        ratio_seconds = time.monotonic() - ratio_started
        complete = dict(purpose=plan['purpose'], stage1_skipped=True, pixel_stage_run=False,
            teacher=fit, feature_best_final_replay=final,
            evaluation_selection=selection['selected'],
            final_feature_rescore=final_score, final_feature_rescore_seconds=fidelity_seconds,
            final_feature_rescore_absolute_error=abs(final_score['loss'] - fit['best_loss']),
            ratio_cpu_seconds=ratio_seconds, all_replays=candidates,
            fit_cfg_branch_forward_calls=160 * fit['gradient_evaluations'] +
                80 * (fit['objective_evaluations'] - fit['gradient_evaluations']),
            replay_cfg_branch_forward_calls=80 * len(candidates),
            control_cfg_branch_forward_calls=160, final_rescore_cfg_branch_forward_calls=80,
            total_cfg_branch_forward_calls=160 * fit['gradient_evaluations'] +
                80 * (fit['objective_evaluations'] - fit['gradient_evaluations']) +
                80 * len(candidates) + 160 + 80,
            total_denoiser_backwards=40 * fit['gradient_evaluations'],
            elapsed_seconds_including_model_setup_controls_fit_replays_selection=time.monotonic() - runner_started,
            attack_success_claimed=False, activation_teacher_diagnostic=True,
            no_pixel_attack_or_midm_or_physical_execution=True)
        if rank == 0:
            tracker.finish(complete)
            (output / 'complete.json').write_text(json.dumps(complete, indent=2))
    finally:
        hook[0].remove()
