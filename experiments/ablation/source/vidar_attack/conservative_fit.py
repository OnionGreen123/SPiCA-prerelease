"""Historical multi-window/LR/probe policy, with only threshold early acceptance.

This module is deployed as vidar_attack.conservative_fit. It never substitutes
the native objective, resets the state at a policy amendment, or caps a fit.
"""
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
import torch
from .convergence import PlateauPolicy
from .efficiency_screen import save_atomic
from .optimizers import build_optimizer
from .best_drop_checkpoints import qualifies_best_drop, recorded_best_drop


@dataclass(frozen=True)
class HistoricalThresholdRule:
    accept_below: float
    window: int
    quiet_windows: int
    relative_tolerance: float
    absolute_tolerance: float


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_conservative(*, initial, objective, spec, rule, root, rank, tracker,
                     synchronize, stage, clamp_pixels=False,
                     bias_correct_rms=False, checkpoint_interval=12,
                     video_interval=30, video_callback=None,
                     expected_initial_loss=None, schedule_half_after=None,
                     resume_checkpoint=None, resume_sha256=None,
                     allow_checkpoint_reuse=False, best_drop_checkpoint_delta=.01, selection_objective=None, objective_state=None, validation_interval=1, first_plateau_stop=False, runtime_budget=None, stage_resume=None):
    if (resume_checkpoint is not None or resume_sha256 is not None) and not allow_checkpoint_reuse:
        raise ValueError('User requires every new pipeline independent; resumption forbidden')
    if objective_state is not None and resume_checkpoint is not None:
        raise ValueError('Noise-pool continuation is not qualified; saved draw state must be explicitly restored')
    if bias_correct_rms or spec.name == 'rmsprop':
        raise ValueError('Registered restored teacher is Adam, not RMSprop')
    if best_drop_checkpoint_delta is not None:
        qualifies_best_drop(1., 1., best_drop_checkpoint_delta)
    root = Path(root)
    if rank == 0 and not stage_resume:
        root.mkdir(parents=True, exist_ok=False)
    synchronize()
    value = torch.nn.Parameter(initial.detach().clone())
    optimizer = build_optimizer([value], spec)
    if validation_interval not in (1,10) or rule.window%validation_interval:raise ValueError('Invalid validation cadence/window')
    policy = PlateauPolicy(stop_at_first_plateau=first_plateau_stop,window=rule.window//validation_interval, quiet_windows=rule.quiet_windows,
        relative_tolerance=rule.relative_tolerance,
        absolute_tolerance=rule.absolute_tolerance,
        learning_rates=tuple(spec.lr*f for f in (1., .3, .09)),
        wall_cap_seconds=None)
    history, videos, events, best_drop_candidates = [], [], [], []
    best = value.detach().clone()
    best_loss = float('inf')
    best_update = update = 0
    best_optimizer = copy.deepcopy(optimizer.state_dict())
    best_policy = None
    best_score_report = None
    evaluations = gradients = 0
    budget_stop = None
    budget_stage = "pixel" if clamp_pixels else "teacher"
    prior_seconds = 0.
    ancestor = None
    if stage_resume:
        if resume_checkpoint is not None:raise ValueError('Ambiguous continuation')
        from .stage_cap_resume import prepare
        resume=prepare(stage_resume,root,initial,spec,rule,budget_stage,getattr(objective_state,'__self__',None),rank,synchronize)
        resume_checkpoint=stage_resume['original_sample_root']+'/training/'+budget_stage+'/latest.pt'
        resume_sha256=stage_resume['checkpoint_sha256']
    if resume_checkpoint is not None:
        from .conservative_resume import load_conservative_resume
        if not stage_resume:
            resume=load_conservative_resume(resume_checkpoint,resume_sha256,initial,spec,rule,
                                            'pixel' if clamp_pixels else 'teacher')
        if resume.get('schedule_half_after')!=schedule_half_after:
            raise ValueError('Continuation half-rate schedule differs')
        with torch.no_grad(): value.copy_(resume['value'].to(value))
        optimizer.load_state_dict(resume['optimizer'])
        policy=PlateauPolicy(**resume['policy'])
        history=copy.deepcopy(resume['history']);events=copy.deepcopy(resume['events'])
        best=resume['best_value'].to(value).detach().clone()
        best_loss=resume['best_loss'];best_update=resume['best_update'];update=resume['update']
        best_optimizer=copy.deepcopy(resume['best_optimizer']);best_policy=copy.deepcopy(resume['best_policy'])
        evaluations=resume['objective_evaluations'];gradients=resume['gradient_evaluations']
        best_score_report=copy.deepcopy(resume.get('best_selection_report'))
        if stage_resume:
            videos=resume['intermediate_replays'];best_drop_candidates=resume['best_drop_candidates']
        prior_seconds=float(history[-1]['elapsed_seconds'])
        ancestor={'checkpoint':str(resume_checkpoint),'sha256':resume_sha256,'update':update,
            'expected_native_loss':resume['checkpoint_native_loss'],'rescoring_objectives':1,
            'parent_continuation':copy.deepcopy(resume.get('continuation'))}
    if stage_resume:
        ancestor.update(rescoring_objectives=0,same_case_stage_cap_amendment=True,stage_resume_proof=stage_resume,optimizer_state_loaded_without_reset=True)
    if runtime_budget:
        if stage_resume:
            for row in history:
                runtime_budget.observe(budget_stage+'/gradient',row.get('gradient_seconds',0.))
                runtime_budget.observe(budget_stage+'/selection',row.get('score_seconds',0.))
        runtime_budget.enter(budget_stage)
    synchronize(); started = time.monotonic()

    def call(v, gradient, selection=False):
        nonlocal evaluations, gradients
        fn=selection_objective if selection and selection_objective is not None else objective
        if runtime_budget: runtime_budget.check()
        synchronize(); budget_tick=time.monotonic()
        result = fn(v, gradient=gradient)
        synchronize()
        if runtime_budget:
            runtime_budget.observe(budget_stage+("/gradient" if gradient else "/selection"),time.monotonic()-budget_tick)
            runtime_budget.check()
        evaluations += 1
        gradients += int(gradient)
        report = result[1]
        if not torch.isfinite(torch.tensor(float(report['loss']))):
            raise RuntimeError('Nonfinite native objective')
        if gradient and (result[0] is None or not torch.isfinite(result[0]).all()):
            raise RuntimeError('Absent or nonfinite native gradient')
        return result

    if stage_resume:
        current_loss=resume['checkpoint_native_loss']
    else:
        _, current = call(value.detach(), False)
        current_loss = float(current['loss'])
        if ancestor:
            if abs(current_loss-float(ancestor['expected_native_loss'])) > 1e-6:
                raise RuntimeError('Continuation full-native loss fidelity failed')
            ancestor.update(rescored_loss=current_loss,
                expected_loss=float(ancestor['expected_native_loss']),
                absolute_loss_error=abs(current_loss-float(ancestor['expected_native_loss'])),
                optimizer_state_loaded_without_reset=True)
        else:
            if expected_initial_loss is not None and abs(current_loss-expected_initial_loss)>1e-6:
                raise RuntimeError('Exact clean pixel baseline loss differs')
            best_loss = current_loss
            best_score_report=copy.deepcopy(current)
            policy.observe(current_loss, 0.)
            best_policy = policy.state()
            history.append({'update': 0, **current, 'lr': spec.lr, 'lr_phase':0,
                'l2':0., 'linf':0., 'elapsed_seconds':time.monotonic()-started,
                'controller':{'action':'continue','stop':False,'proceed':False},
                'objective_evaluations':evaluations, 'gradient_evaluations':gradients})

    # Rolling latest.pt/best.pt are continuation files, not new preserved
    # selection checkpoints. Improvements accumulate against this saved anchor
    # until a cadence snapshot or an additional best-drop snapshot is saved.
    checkpoint_best_loss = (resume.get('best_preserved_checkpoint_loss', best_loss)
                            if ancestor else best_loss)

    def clock(state):
        if not state['state']: return 0
        return int(float(next(iter(state['state'].values()))['step']))

    def payload(selected=False):
        return {'value':best.detach().cpu() if selected else value.detach().cpu(),
            'runtime_budget_stop':copy.deepcopy(budget_stop),'best_selection_report':copy.deepcopy(best_score_report),
            'best_value':best.detach().cpu(),'best_loss':best_loss,'best_update':best_update,
            'update':best_update if selected else update,
            'selection_observed_at_update':update,
            'optimizer':copy.deepcopy(best_optimizer if selected else optimizer.state_dict()),
            'best_optimizer':copy.deepcopy(best_optimizer),'optimizer_spec':spec.config(),
            'rms_bias_corrected':False,'policy':best_policy if selected else policy.state(),
            'best_policy':copy.deepcopy(best_policy),
            'history':copy.deepcopy(history[:best_update+1] if selected else history),
            'original_baseline':initial.detach().cpu(),
            'fresh_optimizer':ancestor is None,'continuation':copy.deepcopy(ancestor),
            'schedule_half_after':schedule_half_after,'stage':stage,
            'validation_interval_updates':validation_interval,'first_plateau_stop':first_plateau_stop,
            'rule':asdict(rule),'controller_kind':'historical_plateau_with_threshold',
            'events':copy.deepcopy(events),'checkpoint_native_loss':best_loss if selected else current_loss,
            'objective_evaluations':evaluations,'gradient_evaluations':gradients,
            'best_preserved_checkpoint_loss':checkpoint_best_loss,
            'optimizer_step':clock(best_optimizer if selected else optimizer.state_dict()),
            'noise_objective_state':objective_state() if objective_state else None}

    def persist(snapshot=False):
        nonlocal checkpoint_best_loss
        if snapshot:
            checkpoint_best_loss = min(checkpoint_best_loss, best_loss)
        if rank == 0:
            save_atomic(payload(),root/'latest.pt')
            save_atomic(payload(True),root/'best.pt')
            if snapshot: save_atomic(payload(),root/f'update{update:06d}.pt')
            (root/'progress.json').write_text(json.dumps(history[-1],indent=2))
        synchronize()

    def capture_best_drop(kind, row):
        nonlocal checkpoint_best_loss
        previous_best = checkpoint_best_loss
        if best_drop_checkpoint_delta is None or not qualifies_best_drop(
                previous_best, best_loss, best_drop_checkpoint_delta):
            return
        # Preserve the parameter/moments/clock/policy at this scored new best.
        # These selection candidates do not replace the coherent latest/best
        # continuation files or the historical controller's state.
        state = payload(True)
        state['history'] = copy.deepcopy(history + [row])
        state.update(selection_only_checkpoint=True, scored_candidate_kind=kind,
            previous_saved_checkpoint_best_loss=previous_best,
            best_preserved_checkpoint_loss=best_loss,
            best_drop_checkpoint_delta=best_drop_checkpoint_delta)
        checkpoint = root / f'best-drop-update{update:06d}-{kind}.pt'
        if rank == 0:
            save_atomic(state, checkpoint)
        synchronize()
        metadata = dict(checkpoint=str(checkpoint), checkpoint_sha256=_sha(checkpoint),
            selected_update=best_update, selection_observed_at_update=update,
            previous_saved_checkpoint_best_loss=previous_best, selected_loss=best_loss,
            absolute_best_loss_drop=recorded_best_drop(previous_best,best_loss), kind=kind,
            best_drop_checkpoint_delta=best_drop_checkpoint_delta,
            selection_only_checkpoint=True)
        if video_callback:
            directory = root / f'replay-best-drop-update{update:06d}-{kind}'
            if rank == 0:
                directory.mkdir(exist_ok=False)
            synchronize()
            replay = video_callback(best, best_update, directory, tracker)
            replay.update(checkpoint_candidate=metadata, checkpoint_reason='new_best_drop_strictly_over_001_from_saved_checkpoints')
            if rank == 0:
                (directory/'checkpoint-candidate.json').write_text(json.dumps(metadata,indent=2))
            synchronize()
            videos.append(replay)
            metadata['replay_directory'] = str(directory)
        best_drop_candidates.append(metadata)
        checkpoint_best_loss = min(checkpoint_best_loss, best_loss)

    if ancestor:
        if rank == 0:
            save_atomic(payload(),root/'resume-initial.pt')
            (root/'continuation-audit.json').write_text(json.dumps(ancestor,indent=2))
        tracker.log(stage+'_continuation',update,ancestor)
    else:
        tracker.log(stage,0,history[0])
    persist(not bool(stage_resume))
    decision = {'action':'continue','stop':False,'proceed':False,'converged':False}
    while True:
        if best_loss < rule.accept_below:
            decision = {'action':'loss_threshold_accepted','stop':True,'proceed':True,
                        'converged':False,'best_loss':best_loss,'accept_below':rule.accept_below}
            history[-1]['controller'] = copy.deepcopy(decision)
            persist(True)
            break
        if runtime_budget:
            admission=runtime_budget.admission(budget_stage,update,validation_interval)
            if not admission['allowed']:
                budget_stop=admission
                decision=dict(action=admission['reason'],stop=True,proceed=True,converged=False,runtime_budget_stop=admission)
                persist(True)
                break
        if (root.parent/'STOP_REQUEST').exists():
            raise RuntimeError('User STOP_REQUEST; saved states preserved')
        update += 1
        optimizer.zero_grad(set_to_none=True)
        synchronize(); tick=time.monotonic()
        gradient,before=call(value,True)
        synchronize(); gradient_seconds=time.monotonic()-tick
        value.grad=gradient
        norm=torch.nn.utils.clip_grad_norm_([value],10.)
        phase_before=policy.phase
        lr=policy.learning_rates[phase_before]
        if schedule_half_after is not None and update>schedule_half_after:lr*=.5
        for group in optimizer.param_groups:group['lr']=lr
        old_clock=clock(optimizer.state_dict())
        previous=value.detach().clone()
        optimizer.step()
        if clamp_pixels:
            with torch.no_grad():value.clamp_(0,1)
        if not torch.isfinite(value).all():raise RuntimeError('Nonfinite optimizer parameter')
        if update%validation_interval:
            current_loss=None
            row=dict(update=update,loss=None,native_evaluated=False,lr=lr,base_lr=spec.lr,lr_phase=phase_before,
                loss_before=float(before['loss']),gradient_norm=float(norm),
                optimizer_step_before=old_clock,optimizer_step_after_gradient=clock(optimizer.state_dict()),
                l2=float((value.detach()-initial).double().norm()),linf=float((value.detach()-initial).abs().max()),
                step_l2=float((value.detach()-previous).double().norm()),gradient_seconds=gradient_seconds,score_seconds=0.,
                gradient_actual_cfg_branch_forward_calls=before.get('actual_cfg_branch_forward_calls'),
                gradient_denoiser_backward_calls=before.get('denoiser_backward_calls'),
                gradient_noise_seeds=before.get('noise_seeds'),gradient_noise_draw_index=before.get('noise_draw_index'),
                actual_cfg_branch_forward_calls=0,denoiser_backward_calls=0,denoising_call_count=0,
                controller=dict(action='await_native_validation',stop=False,proceed=False,converged=False,best_loss=best_loss),
                elapsed_seconds=prior_seconds+time.monotonic()-started,
                objective_evaluations=evaluations,gradient_evaluations=gradients,checkpoint_native_loss=None)
            history.append(row);tracker.log(stage,update,row)
            persist(update%checkpoint_interval==0)
            del gradient,before,previous
            continue
        synchronize();tick=time.monotonic()
        _,current=call(value.detach(),False)
        synchronize();score_seconds=time.monotonic()-tick
        current_loss=float(current['loss'])
        raw=policy.observe(current_loss,prior_seconds+time.monotonic()-started)
        if current_loss<best_loss:
            best_loss=current_loss;best=value.detach().clone();best_update=update
            best_score_report=copy.deepcopy(current)
            best_optimizer=copy.deepcopy(optimizer.state_dict());best_policy=policy.state()
        action=raw['action']
        decision={**raw,'stop':False,'proceed':False,'converged':False,
                  'best_loss':best_loss,'accept_below':rule.accept_below}
        row={'update':update,**current,'native_evaluated':True,'loss_before':float(before['loss']),
            'gradient_norm':float(norm),'lr':lr,'base_lr':spec.lr,'lr_phase':phase_before,
            'optimizer_step_before':old_clock,'optimizer_step_after_gradient':clock(optimizer.state_dict()),
            'l2':float((value.detach()-initial).double().norm()),
            'linf':float((value.detach()-initial).abs().max()),
            'step_l2':float((value.detach()-previous).double().norm()),
            'gradient_seconds':gradient_seconds,'score_seconds':score_seconds,
            'gradient_actual_cfg_branch_forward_calls':before.get('actual_cfg_branch_forward_calls'),
            'gradient_denoiser_backward_calls':before.get('denoiser_backward_calls'),
            'gradient_noise_seeds':before.get('noise_seeds'),'gradient_noise_draw_index':before.get('noise_draw_index')}
        # The ordinary score is a candidate even if a later scheduler probe
        # produces another new best within the same outer update.
        candidate_row = {**row, 'controller':copy.deepcopy(decision),
            'elapsed_seconds':prior_seconds+time.monotonic()-started,
            'objective_evaluations':evaluations,'gradient_evaluations':gradients,
            'checkpoint_native_loss':current_loss}
        capture_best_drop('ordinary', candidate_row)
        if best_loss<rule.accept_below:
            decision.update(action='loss_threshold_accepted',stop=True,proceed=True)
        elif action=='reduce_lr':
            with torch.no_grad():value.copy_(best)
            optimizer.load_state_dict(copy.deepcopy(best_optimizer))
            policy.begin_lower_rate(best_loss)
            for group in optimizer.param_groups:
                group['lr']=policy.learning_rates[policy.phase]*(.5 if schedule_half_after is not None and update>schedule_half_after else 1.)
            current_loss=best_loss
            events.append({'update':update,'event':'reduce_lr_restore_best',
                'phase':policy.phase,'restored_best_update':best_update,
                'restored_optimizer_step':clock(optimizer.state_dict()),
                'best_loss':best_loss,'next_base_lr':policy.learning_rates[policy.phase]})
        elif action=='verify_neighborhood':
            with torch.no_grad():value.copy_(best)
            optimizer.load_state_dict(copy.deepcopy(best_optimizer))
            # Probe candidates and the restored best must use the same scoring seed.
            score_owner=getattr(selection_objective,'__self__',None)
            if hasattr(score_owner,'pin_selection'):score_owner.pin_selection(best_score_report)
            best_rescore=None
            if first_plateau_stop:
                _,best_rescore=call(value.detach(),False)
                if abs(float(best_rescore['loss'])-best_loss)>max(1e-6,abs(best_loss)*1e-5):raise ValueError('Best native rescore mismatch')
            probe_gradient,probe_gradient_report=call(value,True,selection=True)
            direction=probe_gradient/probe_gradient.norm().clamp_min(1e-12)
            candidates=[];probes=[]
            baseline=best_loss
            for scale in (spec.lr,3.*spec.lr):
                for sign in (-1,1):
                    trial=(best+sign*scale*direction).detach()
                    if clamp_pixels:trial=trial.clamp(0,1)
                    _,report=call(trial,False)
                    probes.append({'scale':scale,'sign':sign,'loss':float(report['loss']),
                                   'objective_report':copy.deepcopy(report)})
                    candidates.append(trial)
            probe_decision=policy.confirm_neighborhood(baseline,[p['loss'] for p in probes],0.)
            choice=min(range(4),key=lambda i:probes[i]['loss'])
            if probes[choice]['loss']<best_loss:
                with torch.no_grad():value.copy_(candidates[choice])
                best=value.detach().clone();best_loss=probes[choice]['loss'];best_update=update
                best_score_report=copy.deepcopy(probes[choice]['objective_report'])
                # This reset is the historical accepted-neighborhood-proposal action.
                optimizer=build_optimizer([value],spec)
                for group in optimizer.param_groups:
                    group['lr']=policy.learning_rates[policy.phase]*(.5 if schedule_half_after is not None and update>schedule_half_after else 1.)
                best_optimizer=copy.deepcopy(optimizer.state_dict())
                policy.begin_phase(best_loss);best_policy=policy.state()
                capture_best_drop('probe', {**candidate_row,
                    'objective_evaluations':evaluations,'gradient_evaluations':gradients,
                    'checkpoint_native_loss':best_loss,
                    'native_probes':copy.deepcopy(probes)})
            else:
                with torch.no_grad():value.copy_(best)
            current_loss=best_loss
            events.append({'update':update,'event':'verify_neighborhood','baseline':baseline,
                'probes':probes,'result':probe_decision,'selected_loss':best_loss,'best_rescore':best_rescore,
                'probe_gradient_report':probe_gradient_report,
                'optimizer_reset_only_if_probe_improved':probes[choice]['loss']<baseline})
            if best_loss<rule.accept_below:
                decision.update(action='loss_threshold_accepted',stop=True,proceed=True)
            elif probe_decision['action'] in ('local_plateau_verified','practical_plateau'):
                # Original workflow proceeds with the measured best for evaluation.
                decision.update(**probe_decision,stop=True,proceed=True)
            elif probe_decision['action']!='continue_from_probe':
                raise RuntimeError('Historical neighborhood verification failed')
        elif action!='continue':
            raise RuntimeError('Unexpected historical controller action: '+action)
        row.update(controller=copy.deepcopy(decision),
            elapsed_seconds=prior_seconds+time.monotonic()-started,
            objective_evaluations=evaluations,gradient_evaluations=gradients,
            checkpoint_native_loss=current_loss)
        history.append(row)
        tracker.log(stage,update,row)
        persist(decision['stop'] or update%checkpoint_interval==0 or update%video_interval==0)
        if video_callback and not decision['stop'] and update%video_interval==0:
            directory=root/f'replay-update{update:06d}'
            if rank==0:directory.mkdir(exist_ok=False)
            synchronize();videos.append(video_callback(best,best_update,directory,tracker))
        del gradient,before,previous
        if decision['stop']:break
    result={'runtime_budget_stop':copy.deepcopy(budget_stop),'best_selection_report':copy.deepcopy(best_score_report),
        'selection_scope':(best_score_report or {}).get('selection_reduction','fixed_objective'),
        'stop_reason':decision['action'],'proceed':True,
        'converged':bool(decision.get('converged',False)),
        'feature_gate_only':True,'attack_success_claimed':False,
        'best_loss':best_loss,'best_update':best_update,'final_loss':current_loss,
        'updates':update,'additional_updates':update-(ancestor['update'] if ancestor else 0),
        'objective_evaluations':evaluations,'gradient_evaluations':gradients,
        'optimizer':spec.config(),'rms_bias_corrected':False,'rule':asdict(rule),
        'decision':decision,'controller_kind':'historical_plateau_with_threshold',
        'validation_interval_updates':validation_interval,'first_plateau_stop':first_plateau_stop,
        'continuation':ancestor,'events':events,'intermediate_replays':videos,
        'best_drop_checkpoint_delta':best_drop_checkpoint_delta,
        'best_drop_comparison':'strictly_greater_than_delta_below_best_preserved_checkpoint',
        'best_drop_candidates':best_drop_candidates,
        'elapsed_seconds':prior_seconds+time.monotonic()-started,
        'new_elapsed_seconds':time.monotonic()-started,
        'l2':float((best-initial).double().norm()),'linf':float((best-initial).abs().max())}
    if rank==0:(root/'complete.json').write_text(json.dumps(result,indent=2))
    if runtime_budget:runtime_budget.mark_fit_complete(budget_stage)
    return best.detach(),result
