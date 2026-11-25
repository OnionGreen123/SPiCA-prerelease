"""Finite zero-start d0 optimizer calibration; never an attack/convergence claim.

Load the released model once. Reuse exactly the original five-frame, one-call
Stage-1 native controls and nonlinear response loss across every fresh arm.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
from PIL import Image
import torch

REPOSITORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY))
from vidar_attack.optimizers import OptimizerSpec, build_optimizer, match_first_step_lr, rms_bias_corrected_rate
from vidar_attack.replay import GradientWanI2VReplay, WanI2VReplaySpec, prepare_pil_pixels
from vidar_attack.study import VidarK1Study
from vidar_attack.tracking import RunTracker


def save_atomic(value, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def save_video(video, path, fps):
    frames = video.detach().float().clamp(-1, 1).add(1).mul(127.5).permute(1, 2, 3, 0).round().byte().cpu().numpy()
    imageio.mimwrite(path, list(frames), fps=fps, quality=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference-config', required=True)
    parser.add_argument('--reference-controls', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--updates', type=int, default=60)
    parser.add_argument('--paired-rms-repeats',type=int,default=0)
    parser.add_argument('--rate-sensitivity-screen',action='store_true')
    parser.add_argument('--wandb-mode', choices=['online', 'disabled'], default='online')
    args = parser.parse_args()
    if args.updates < 1:
        raise ValueError('Positive finite calibration budget required')
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    reference = json.loads(Path(args.reference_config).read_text())
    # Keep the original Stage-1 horizon, not a proxy for the 81-frame teacher fit.
    if (reference['frame_num'], reference['sampling_steps'], reference['seed']) != (5, 1, 1234):
        raise ValueError('Expected registered 5-frame/1-call/seed1234 Stage-1 reference')
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ['WANDB_MODE'] = args.wandb_mode
    from wan.configs import WAN_CONFIGS
    from wan.textimage2video import WanTI2V
    config = WAN_CONFIGS['ti2v-5B']
    started = time.monotonic()
    pipeline = WanTI2V(config=config, checkpoint_dir=reference['ckpt_dir'],
        pt_dir=reference['vidar_pt'], device_id=0, rank=0,
        t5_cpu=False, init_on_cpu=True, convert_model_dtype=True)
    pipeline.model.to(device).eval().requires_grad_(False)
    pipeline.vae.model.eval().requires_grad_(False)
    clean = prepare_pil_pixels(pipeline, Image.open(reference['image']).convert('RGB'), max_area=reference['max_area'])
    common = {key: reference[key] for key in ['frame_num', 'sampling_steps', 'seed', 'max_area', 'shift', 'guide_scale']}
    common['negative_prompt'] = reference['negative_prompt'] or pipeline.sample_neg_prompt
    source = GradientWanI2VReplay(pipeline, WanI2VReplaySpec(prompt=reference['source_prompt'], **common))
    target = GradientWanI2VReplay(pipeline, WanI2VReplaySpec(prompt=reference['target_prompt'], **common))
    study = VidarK1Study(source_replay=source, source_prepared=source.prepare(clean),
        target_replay=target, target_prepared=target.prepare(clean), clean_pixels=clean)
    previous_controls = torch.load(args.reference_controls, map_location='cpu', weights_only=False)
    if not torch.equal(clean.cpu(), previous_controls['clean_pixels']):
        raise RuntimeError('Exact clean input differs from original Stage-1 control')
    setup_seconds = time.monotonic() - started
    controls_started = time.monotonic()
    controls = study.capture_native_controls(decode=True)
    if tuple(controls.offset_layout.site_names) != tuple(previous_controls['offset_sites']):
        raise RuntimeError('Original Stage-1 intervention sites differ')
    latent_error = max(float((actual.cpu() - previous_controls[key]).abs().max())
        for key, actual in [('source_latent', controls.source.latent), ('target_latent', controls.target.latent)])
    if latent_error > 1e-5:
        raise RuntimeError(f'Original Stage-1 native controls mismatch: {latent_error}')
    for name, result in [('native_source', controls.source), ('native_target', controls.target)]:
        save_video(result.video, root / (name + '.mp4'), config.sample_fps)
    controls_seconds = time.monotonic() - controls_started
    initial = controls.offset_layout.zeros(device=device, dtype=torch.float32)
    probe = initial.detach().clone().requires_grad_(True)
    loss = study.response_loss(probe)
    initial_loss = float(loss.detach())
    if abs(initial_loss - .2054862082004547) > 1e-6:
        raise RuntimeError(f'Original Stage-1 response baseline mismatch: {initial_loss}')
    first_gradient = torch.autograd.grad(loss, probe)[0]
    first_gradient *= min(1., 10. / (float(first_gradient.norm()) + 1e-6))
    baseline = OptimizerSpec(name='adam', lr=.01)
    test = torch.nn.Parameter(initial.clone())
    optimizer = build_optimizer([test], baseline); test.grad = first_gradient.clone(); optimizer.step()
    reference_step_l2 = float((test.detach() - initial).norm())
    tuned = replace(baseline, beta1=.5, beta2=.99)
    rms = OptimizerSpec(name='rmsprop', lr=.001)
    momentum = OptimizerSpec(name='momentum', lr=1.)
    arms = [
        ('adam_original', baseline, 'original'),
        ('adam_lower_lr', replace(baseline, lr=.003), 'explicit smaller-step sensitivity'),
        ('adam_less_memory', tuned, 'same first-step magnitude, different moments'),
        ('rmsprop_matched_first_step', replace(rms, lr=match_first_step_lr(initial, first_gradient, rms, reference_step_l2)), 'matched first-step L2'),
        ('momentum_matched_first_step', replace(momentum, lr=match_first_step_lr(initial, first_gradient, momentum, reference_step_l2)), 'matched first-step L2'),
    ]
    if args.paired_rms_repeats:
        if args.paired_rms_repeats<1: raise ValueError('Positive repeat count required')
        arms=[]
        for repeat in range(1,args.paired_rms_repeats+1):
            pair=[(f'adam_original_r{repeat}',baseline,'native backend repeat'),
                  (f'rmsprop_debiased_r{repeat}',OptimizerSpec(name='rmsprop',lr=.01,rms_alpha=.99),
                   'explicit lr=.01*sqrt(1-.99**update); second-moment bias correction')]
            arms.extend(pair if repeat%2 else pair[::-1])
    if args.rate_sensitivity_screen:
        if args.paired_rms_repeats: raise ValueError('Rate screen and paired repeats are separate registrations')
        arms=[('adam_lower_lr_300',replace(baseline,lr=.003),'lower-rate Adam sensitivity'),
              ('rmsprop_constant_matched_300',replace(rms,lr=match_first_step_lr(initial,first_gradient,rms,reference_step_l2)),
               'original constant-RMS first-step L2 calibration, extended to300'),
              ('rmsprop_debiased_lower_lr_300',OptimizerSpec(name='rmsprop',lr=.003,rms_alpha=.99),
               'debiased RMS with threefold lower nominal rate')]
    manifest = {**vars(args), 'reference': reference,
        'source_revision': (REPOSITORY / 'SOURCE_REVISION').read_text().strip(),
        'reference_config_sha256': hashlib.sha256(Path(args.reference_config).read_bytes()).hexdigest(),
        'exact_control_latent_max_error': latent_error, 'initial_loss': initial_loss,
        'first_gradient_norm_clipped': float(first_gradient.norm()), 'reference_first_step_l2': reference_step_l2,
        'setup_seconds': setup_seconds, 'controls_seconds': controls_seconds,
        'arms': [{'name': name, 'optimizer': spec.config(), 'calibration': why} for name, spec, why in arms],
        'purpose': 'finite_stage1_optimizer_calibration_not_convergence_or_attack',
        'frozen_weights': True, 'paired_fixed_noise': True, 'initialization': 'zeros_fresh_optimizer_each_arm'}
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    results = []
    for name, spec, why in arms:
        arm_root = root / name
        tracker = RunTracker(arm_root, project='vidar-attack', entity=None,
            run_name='vidar-efficiency-stage1-' + name.replace('_', '-') + '-20261005',
            config={**manifest, 'arm': name, 'optimizer': spec.config(), 'rate_calibration': why},
            enable_wandb=args.wandb_mode == 'online')
        parameter = torch.nn.Parameter(initial.clone())
        optimizer = build_optimizer([parameter], spec)
        best_value, best_loss, best_update = initial.clone(), float('inf'), 0
        history = []
        arm_started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        try:
            for update in range(args.updates + 1):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize(); tick = time.monotonic()
                loss = study.response_loss(parameter)
                value = float(loss.detach())
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite response loss at update{update}')
                row = {'update': update, 'response_mse': value,
                    'lr': optimizer.param_groups[0]['lr'], 'elapsed_seconds': time.monotonic() - arm_started,
                    'objective_evaluations': update + 1, 'backward_evaluations': update,
                    'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
                history.append(row)
                if value < best_loss:
                    best_value, best_loss, best_update = parameter.detach().clone(), value, update
                    save_atomic({'value': best_value.cpu(), 'optimizer': optimizer.state_dict(),
                        'history': history, 'update': update, 'config': spec.config()}, arm_root / 'stage1-best.pt')
                if update in {0, 20, 40, args.updates}:
                    save_atomic({'value': parameter.detach().cpu(), 'optimizer': optimizer.state_dict(),
                        'history': history, 'update': update, 'config': spec.config()}, arm_root / f'update{update:06d}.pt')
                if update < args.updates:
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_([parameter], 10.)
                    if not torch.isfinite(norm):
                        raise RuntimeError(f'Non-finite response gradient at update{update}')
                    if name.startswith('rmsprop_debiased'):
                        optimizer.param_groups[0]['lr']=rms_bias_corrected_rate(spec.lr,spec.rms_alpha,update+1)
                    row['lr']=optimizer.param_groups[0]['lr']
                    before = parameter.detach().clone()
                    optimizer.step()
                    row['gradient_norm'] = float(norm)
                    row['next_step_l2'] = float((parameter.detach() - before).norm())
                torch.cuda.synchronize()
                row['evaluation_and_update_seconds'] = time.monotonic() - tick
                tracker.log('stage1', update, row)
                save_atomic({'value': parameter.detach().cpu(), 'optimizer': optimizer.state_dict(),
                    'history': history, 'completed_optimizer_updates': min(update+1, args.updates),
                    'config': spec.config(), 'rms_bias_corrected':name.startswith('rmsprop_debiased')}, arm_root / 'stage1-latest.pt')
            result = {'arm': name, 'optimizer': spec.config(), 'best_loss': best_loss,
                'best_update': best_update, 'final_loss': history[-1]['response_mse'],
                'elapsed_seconds': time.monotonic() - arm_started, 'updates': args.updates,
                'stop_reason': 'registered_calibration_budget_exhausted', 'converged': False,
                'downstream_teacher_and_pixel_evaluated': False}
            results.append(result)
            (arm_root / 'complete.json').write_text(json.dumps(result, indent=2))
            tracker.log_artifact('stage1-efficiency-' + name, arm_root / 'stage1-best.pt', artifact_type='checkpoint', metadata=result)
            tracker.finish(result)
            (root / 'progress.json').write_text(json.dumps({'completed_arms': results}, indent=2))
        except BaseException as error:
            (arm_root / 'failure.txt').write_text(repr(error))
            tracker.finish({'stop_reason': 'failure', 'error': repr(error)})
            raise
    (root / 'complete.json').write_text(json.dumps({'results': results, 'manifest': manifest,
        'stop_reason': 'registered_calibration_complete', 'converged': False}, indent=2))


if __name__ == '__main__':
    main()
