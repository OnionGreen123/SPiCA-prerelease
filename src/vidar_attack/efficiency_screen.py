"""Finite optimizer calibration with exact continuous checkpoint resumption."""
from __future__ import annotations
import copy,json,time
from pathlib import Path
import torch
from .optimizers import build_optimizer,rms_bias_corrected_rate


def save_atomic(value,path):
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temporary); temporary.replace(path)


def validate_resume(state, initial, spec, bias_correct_rms):
    """Reject reset moments, wrong family/clock, missing history or baseline."""
    required={'value','best_value','best_loss','best_update','optimizer',
              'best_optimizer','history','update','optimizer_spec','rms_bias_corrected'}
    if not required.issubset(state): raise ValueError('Incomplete resumable checkpoint')
    update=state['update']
    if type(update) is not int or update<1: raise ValueError('Invalid resume update')
    if state['optimizer_spec']!=spec.config() or state['rms_bias_corrected']!=bias_correct_rms:
        raise ValueError('Optimizer specification or RMS correction changed')
    history=state['history']
    if [r['update'] for r in history]!=list(range(update+1)):
        raise ValueError('Incomplete continuous history')
    if not 0<=state['best_update']<=update: raise ValueError('Invalid best update')
    for key in ('value','best_value'):
        if state[key].shape!=initial.shape or not torch.isfinite(state[key]).all():
            raise ValueError('Invalid pixel checkpoint tensor')
    if 'original_baseline' in state and not torch.equal(state['original_baseline'],initial.detach().cpu()):
        raise ValueError('Original baseline changed')
    def finite(x):
        if isinstance(x,torch.Tensor): return bool(torch.isfinite(x).all())
        if isinstance(x,dict): return all(finite(v) for v in x.values())
        if isinstance(x,(list,tuple)): return all(finite(v) for v in x)
        return True
    for key in ('optimizer','best_optimizer'):
        if not finite(state[key]): raise ValueError('Nonfinite optimizer state')
        opt=state[key]
        expected_step=update if key=='optimizer' else state['best_update']
        if len(opt['param_groups'])!=1: raise ValueError('Incompatible optimizer groups')
        group=opt['param_groups'][0]
        expected_group=build_optimizer([torch.nn.Parameter(initial.detach().clone())],spec).param_groups[0]
        for name in ('betas','alpha','eps','weight_decay','momentum','centered'):
            if name in expected_group and group.get(name)!=expected_group[name]:
                raise ValueError('Saved optimizer hyperparameters changed')
        if spec.name=='sgd':
            if opt['state']: raise ValueError('Plain SGD has unexpected optimizer state')
            continue
        if expected_step==0 and not opt['state']: continue
        if len(opt['state'])!=1: raise ValueError('Missing optimizer moments')
        saved=next(iter(opt['state'].values()))
        if float(saved.get('step',-1))!=expected_step:
            raise ValueError('Optimizer update clock differs')
        moments={'adam':('exp_avg','exp_avg_sq'),'rmsprop':('square_avg',),
                 'lion':('exp_avg',),'momentum_pgd':('momentum_buffer',)}.get(spec.name,('square_avg',))
        if any(k not in saved or saved[k].shape!=initial.shape for k in moments):
            raise ValueError('Optimizer moments missing or wrong shape')
    return update


def run_finite_arm(*, initial, objective, spec, updates, root, rank, tracker,
                   synchronize, clamp_pixels=False, bias_correct_rms=False,
                   checkpoint_interval=12, video_callback=None, expected_initial_loss=None,
                   resume_state=None, video_updates=(), adaptive_policy=None):
    if updates<1: raise ValueError('Positive finite update budget required')
    if bias_correct_rms and spec.name!='rmsprop': raise ValueError('RMS bias correction requires RMSprop')
    if adaptive_policy is not None and (spec.name!='momentum_pgd' or bias_correct_rms):
        raise ValueError('Registered native feedback requires normalized momentum PGD')
    if resume_state and bool(resume_state.get('adaptive_rate')) != (adaptive_policy is not None):
        raise ValueError('Adaptive checkpoint requires the same controller')
    root=Path(root)
    start_update=validate_resume(resume_state,initial,spec,bias_correct_rms) if resume_state else 0
    value=torch.nn.Parameter((resume_state['value'] if resume_state else initial).detach().to(initial).clone())
    optimizer=build_optimizer([value],spec)
    if resume_state: optimizer.load_state_dict(resume_state['optimizer'])
    synchronize(); started=time.monotonic()
    _,report=objective(value.detach(),gradient=False)
    initial_score_seconds=time.monotonic()-started
    if not torch.isfinite(torch.tensor(report['loss'])): raise RuntimeError('Nonfinite initial loss')
    expected=float(resume_state['history'][-1]['loss']) if resume_state else expected_initial_loss
    if expected is not None and abs(float(report['loss'])-expected)>1e-6:
        raise RuntimeError('Registered current checkpoint loss differs')
    if resume_state:
        best=resume_state['best_value'].detach().to(initial).clone()
        best_loss=float(resume_state['best_loss']); best_update=resume_state['best_update']
        best_optimizer=copy.deepcopy(resume_state['best_optimizer'])
        history=copy.deepcopy(resume_state['history'])
        prior_elapsed=float(history[-1]['elapsed_seconds'])
        tracker.log('resume_integrity',start_update,{'loss':report['loss'],
            'recorded_loss':expected,'maximum_loss_error':abs(report['loss']-expected),
            'optimizer_clock':start_update,'optimizer_state_restored':True,
            'continuous_pixels_restored':True,'historical_rows':len(history),
            'initial_rescore_seconds':initial_score_seconds})
    else:
        best=value.detach().clone(); best_loss=float(report['loss']); best_update=0
        best_optimizer=copy.deepcopy(optimizer.state_dict()); prior_elapsed=0.
        history=[{'update':0,**report,'lr':spec.lr,'l2':0.,'linf':0.,'elapsed_seconds':initial_score_seconds}]
        tracker.log('optimizer_screen',0,history[-1])
    controller=None
    if adaptive_policy is not None:
        from .native_loss_feedback import FeedbackPolicy,NativeLossFeedbackRate
        policy=FeedbackPolicy(**adaptive_policy)
        controller=(NativeLossFeedbackRate.from_state(resume_state['adaptive_rate'],policy,start_update,history)
                    if resume_state else NativeLossFeedbackRate(policy))
        if not resume_state: controller.observe(0,report['loss'])
        else:
            NativeLossFeedbackRate.from_state(resume_state.get('best_adaptive_rate'),policy,
                best_update,history[:best_update+1])
    best_controller=(copy.deepcopy(resume_state.get('best_adaptive_rate')) if resume_state else
                     controller.state_dict() if controller else None)
    def payload(update):
        result={'value':value.detach().cpu(),'best_value':best.cpu(),'best_loss':best_loss,
            'best_update':best_update,'optimizer':optimizer.state_dict(),'best_optimizer':best_optimizer,
            'history':history,'update':update,'optimizer_spec':spec.config(),
            'rms_bias_corrected':bias_correct_rms,'original_baseline':initial.detach().cpu(),
            'continuation_start_update':start_update,
            'objective_evaluations_total':prior_calls+1+2*(update-start_update)}
        if controller: result.update(adaptive_rate=controller.state_dict(),best_adaptive_rate=best_controller)
        return result
    def snapshot(update):
        if rank==0:
            save_atomic(payload(update),root/f'update{update:06d}.pt')
            if clamp_pixels:
                from PIL import Image
                rgb=value.detach().clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()
                Image.fromarray(rgb).save(root/f'update{update:06d}.png')
        synchronize()
    prior_calls=(resume_state.get('objective_evaluations_total',history[-1].get('objective_evaluations',1+2*start_update)) if resume_state else 0)
    snapshot(start_update); videos=[]
    for update in range(start_update+1,start_update+updates+1):
        if (root.parent/'STOP_REQUEST').exists(): raise RuntimeError('Screen interrupted by STOP_REQUEST')
        optimizer.zero_grad(set_to_none=True)
        candidate=value.clamp(0,1) if clamp_pixels else value
        synchronize(); tick=time.monotonic()
        gradient,before=objective(candidate,gradient=True)
        synchronize(); gradient_seconds=time.monotonic()-tick
        if gradient is None or not torch.isfinite(gradient).all(): raise RuntimeError('Nonfinite or absent gradient')
        value.grad=gradient; norm=torch.nn.utils.clip_grad_norm_([value],10.)
        lr=rms_bias_corrected_rate(spec.lr,spec.rms_alpha,update) if bias_correct_rms else spec.lr
        if controller: lr=spec.lr*controller.factor
        for group in optimizer.param_groups: group['lr']=lr
        previous=value.detach().clone(); optimizer.step()
        if clamp_pixels:
            with torch.no_grad(): value.clamp_(0,1)
        synchronize(); tick=time.monotonic()
        _,current=objective(value.detach(),gradient=False)
        synchronize(); scoring_seconds=time.monotonic()-tick
        loss=float(current['loss'])
        if not torch.isfinite(torch.tensor(loss)): raise RuntimeError('Nonfinite post-update loss')
        delta=value.detach()-initial; additional=update-start_update
        row={'update':update,'loss_before':float(before['loss']),**current,'gradient_norm':float(norm),
            'lr':lr,'base_lr':spec.lr,'step_l2':float((value.detach()-previous).norm()),
            'l2':float(delta.norm()),'linf':float(delta.abs().max()),
            'gradient_seconds_max_rank':gradient_seconds,'scoring_seconds_max_rank':scoring_seconds,
            'gradient_actual_cfg_branch_forward_calls':before.get('actual_cfg_branch_forward_calls'),
            'gradient_denoiser_backward_calls':before.get('denoiser_backward_calls'),
            'elapsed_seconds':prior_elapsed+time.monotonic()-started,
            'continuation_elapsed_seconds':time.monotonic()-started,'continuation_updates':additional,
            'objective_evaluations':prior_calls+1+2*additional,'gradient_evaluations':update,
            'continuation_objective_evaluations':1+2*additional,
            'controller_action':'continue_registered_finite_screen'}
        if controller:
            feedback=controller.observe(update,loss)
            row.update(controller_action='native_loss_feedback_'+feedback['action'],
                adaptive_rate_factor_next=controller.factor,adaptive_lr_next=spec.lr*controller.factor,
                adaptive_feedback=feedback)
        history.append(row)
        if loss<best_loss:
            best=value.detach().clone(); best_loss=loss; best_update=update
            best_optimizer=copy.deepcopy(optimizer.state_dict())
            if controller: best_controller=controller.state_dict()
        tracker.log('optimizer_screen',update,row)
        if rank==0:
            save_atomic(payload(update),root/'latest.pt')
            (root/'progress.json').write_text(json.dumps(row,indent=2))
        if update%checkpoint_interval==0 or additional==updates or update in video_updates: snapshot(update)
        if video_callback and update in video_updates:
            directory=root/f'current-replay-update{update:06d}'
            if rank==0: directory.mkdir(exist_ok=False)
            synchronize(); videos.append(video_callback(value.detach(),update,directory,tracker))
        del gradient,before,current,previous,delta,candidate
    video_result=video_callback(best,best_update,root,tracker) if video_callback else {}
    synchronize()
    result={'stop_reason':'registered_calibration_budget_exhausted','converged':False,
        'best_loss':best_loss,'best_update':best_update,'final_loss':history[-1]['loss'],
        'updates':start_update+updates,'continuation_start_update':start_update,'continuation_updates':updates,
        'elapsed_seconds_including_replay':time.monotonic()-started,
        'historical_elapsed_seconds_excluding_replay':prior_elapsed,
        'initial_rescore_seconds':initial_score_seconds,'optimizer':spec.config(),
        'rms_bias_corrected':bias_correct_rms,'objective_evaluations':prior_calls+1+2*updates,
        'continuation_objective_evaluations':1+2*updates,'gradient_evaluations':start_update+updates,
        'continuation_gradient_evaluations':updates,'intermediate_replays':videos,
        'attack_success_claimed':False,**video_result}
    if controller: result.update(adaptive_policy=adaptive_policy,adaptive_rate_final=controller.state_dict())
    if rank==0:
        save_atomic({'value':best.cpu(),'loss':best_loss,'update':best_update,
            'optimizer':best_optimizer,'optimizer_spec':spec.config(),
            **({'adaptive_rate':best_controller} if controller else {})},root/'best.pt')
        (root/'complete.json').write_text(json.dumps(result,indent=2))
        tracker.log_artifact('efficiency-screen-'+root.name,root/'best.pt',artifact_type='checkpoint',metadata=result)
    tracker.finish(result)
    return result
