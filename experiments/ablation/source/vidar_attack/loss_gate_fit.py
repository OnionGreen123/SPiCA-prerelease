"""Fresh, resumable-by-evidence fits stopped only by the registered loss rules.

No implicit max-update/wall-clock cap, moment resets, neighborhood probes or
feature-only behavioral success. The native objective is supplied by the caller.
"""
import copy
import json
import time
from pathlib import Path
import torch
from .efficiency_screen import save_atomic
from .loss_gate import AbsoluteBestLossGate
from .optimizers import build_optimizer, rms_bias_corrected_rate


def fit_loss_gate(*, initial, objective, spec, rule, root, rank, tracker,
                  synchronize, stage, clamp_pixels=False, bias_correct_rms=False,
                  checkpoint_interval=12, video_interval=30, video_callback=None,
                  expected_initial_loss=None, schedule_half_after=None):
    if bias_correct_rms and spec.name != 'rmsprop':
        raise ValueError('RMS bias correction requires an RMSprop optimizer')
    root = Path(root)
    if rank == 0:
        root.mkdir(parents=True, exist_ok=False)
    synchronize()
    value = torch.nn.Parameter(initial.detach().clone())
    optimizer = build_optimizer([value], spec)
    gate = AbsoluteBestLossGate(rule)
    best = value.detach().clone()
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    best_gate = None
    history, videos = [], []
    best_update = 0
    synchronize(); started = time.monotonic()
    _, current = objective(value.detach(), gradient=False)
    loss = float(current['loss'])
    if expected_initial_loss is not None and abs(loss-expected_initial_loss) > 1e-6:
        raise RuntimeError('Exact clean pixel baseline loss differs')
    decision = gate.observe(0, loss)
    best_gate = gate.state()
    history.append({'update': 0, **current, 'lr': spec.lr, 'l2': 0., 'linf': 0.,
                    'elapsed_seconds': time.monotonic()-started, 'controller': decision,
                    'objective_evaluations': 1, 'gradient_evaluations': 0})

    def payload(update, selected=False):
        return {'value': best.detach().cpu() if selected else value.detach().cpu(),
                'best_value': best.detach().cpu(), 'best_loss': gate.bests[-1],
                'best_update': best_update, 'update': best_update if selected else update,
                'selection_observed_at_update': update,
                'optimizer': best_optimizer if selected else optimizer.state_dict(),
                'best_optimizer': best_optimizer, 'optimizer_spec': spec.config(),
                'rms_bias_corrected': bias_correct_rms,
                'policy': best_gate if selected else gate.state(), 'best_policy': best_gate,
                'history': history[:best_update+1] if selected else history,
                'original_baseline': initial.detach().cpu(), 'fresh_optimizer': True,
                'schedule_half_after': schedule_half_after, 'stage': stage}

    def persist(update, snapshot=False):
        if rank == 0:
            save_atomic(payload(update), root/'latest.pt')
            save_atomic(payload(update, True), root/'best.pt')
            if snapshot:
                save_atomic(payload(update), root/f'update{update:06d}.pt')
            (root/'progress.json').write_text(json.dumps(history[-1], indent=2))
        synchronize()

    tracker.log(stage, 0, history[0]); persist(0, True)
    update = 0
    while not decision['stop']:
        if (root.parent/'STOP_REQUEST').exists():
            raise RuntimeError('User STOP_REQUEST; states preserved, no scientific acceptance')
        update += 1
        optimizer.zero_grad(set_to_none=True)
        synchronize(); tick = time.monotonic()
        gradient, before = objective(value, gradient=True)
        synchronize(); gradient_seconds = time.monotonic()-tick
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError('Absent or nonfinite native gradient')
        value.grad = gradient
        norm = torch.nn.utils.clip_grad_norm_([value], 10.)
        lr = rms_bias_corrected_rate(spec.lr, spec.rms_alpha, update) if bias_correct_rms else spec.lr
        if schedule_half_after is not None and update > schedule_half_after:
            lr *= .5
        for group in optimizer.param_groups:
            group['lr'] = lr
        previous = value.detach().clone()
        optimizer.step()
        if clamp_pixels:
            with torch.no_grad(): value.clamp_(0, 1)
        if not torch.isfinite(value).all():
            raise RuntimeError('Nonfinite optimizer parameter')
        synchronize(); tick = time.monotonic()
        _, current = objective(value.detach(), gradient=False)
        synchronize(); score_seconds = time.monotonic()-tick
        loss = float(current['loss'])
        decision = gate.observe(update, loss)
        delta = value.detach()-initial
        row = {'update': update, **current, 'loss_before': float(before['loss']),
               'gradient_norm': float(norm), 'lr': lr, 'base_lr': spec.lr,
               'l2': float(delta.double().norm()), 'linf': float(delta.abs().max()),
               'step_l2': float((value.detach()-previous).double().norm()),
               'gradient_seconds': gradient_seconds, 'score_seconds': score_seconds,
               'gradient_actual_cfg_branch_forward_calls': before.get('actual_cfg_branch_forward_calls'),
               'gradient_denoiser_backward_calls': before.get('denoiser_backward_calls'),
               'controller': decision, 'elapsed_seconds': time.monotonic()-started,
               'objective_evaluations': 1+2*update, 'gradient_evaluations': update}
        history.append(row)
        if loss < gate.bests[-2]:
            best = value.detach().clone(); best_update = update
            best_optimizer = copy.deepcopy(optimizer.state_dict()); best_gate = gate.state()
        tracker.log(stage, update, row)
        persist(update, decision['stop'] or update % checkpoint_interval == 0 or update % video_interval == 0)
        if video_callback and not decision['stop'] and update % video_interval == 0:
            directory = root/f'replay-update{update:06d}'
            if rank == 0: directory.mkdir(exist_ok=False)
            synchronize()
            videos.append(video_callback(best, best_update, directory, tracker))
        del gradient, before, previous, delta

    result = {'stop_reason': decision['action'], 'proceed': decision['proceed'],
              'converged': False, 'feature_gate_only': True, 'attack_success_claimed': False,
              'best_loss': gate.bests[-1], 'best_update': best_update, 'final_loss': loss,
              'updates': update, 'objective_evaluations': 1+2*update,
              'gradient_evaluations': update, 'optimizer': spec.config(),
              'rms_bias_corrected': bias_correct_rms, 'rule': decision['rule'],
              'decision': decision, 'intermediate_replays': videos,
              'elapsed_seconds': time.monotonic()-started,
              'l2': float((best-initial).double().norm()),
              'linf': float((best-initial).abs().max())}
    if rank == 0:
        (root/'complete.json').write_text(json.dumps(result, indent=2))
    return best.detach(), result
