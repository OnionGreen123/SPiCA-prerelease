"""Registered shared-control pixel continuations and a separate short-teacher arm."""
from __future__ import annotations
import hashlib,json,time
from dataclasses import replace
from pathlib import Path
import torch
from .efficiency_screen import run_finite_arm
from .optimizers import OptimizerSpec
from .tracking import NullTracker,RunTracker


def file_sha(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def verify_lineage(config, common, teacher_sha, spec):
    for key in ('source_prompt','target_prompt','frame_num','sampling_steps','guide_scale',
                'shift','max_area','train_seeds','clean_input_sha256','noise_sha256'):
        if config[key]!=common[key]: raise ValueError('Continuation lineage differs: '+key)
    if config['teacher_initialization_checkpoint_sha256']!=teacher_sha:
        raise ValueError('Continuation teacher differs')
    if config['optimizer']!=spec.config(): raise ValueError('Continuation optimizer differs')
    if config['initialization']!='exact_clean_fresh_optimizer':
        raise ValueError('Legacy arm was not a clean start')


def load_registered_calibration(reuse, common, clean):
    """Recover the exact shared gradient and registered scalar without GPU work."""
    for field in ('checkpoint', 'clean_checkpoint', 'lineage_config'):
        if file_sha(reuse[field]) != reuse[field+'_sha256']:
            raise ValueError('Registered calibration bytes differ: '+field)
    lineage=json.loads(Path(reuse['lineage_config']).read_text())
    for key in ('source_prompt','target_prompt','frame_num','sampling_steps','guide_scale',
                'shift','max_area','train_seeds','clean_input_sha256','noise_sha256'):
        if lineage[key]!=common[key]: raise ValueError('Calibration lineage differs: '+key)
    initial=torch.load(reuse['clean_checkpoint'],map_location='cpu',weights_only=False)
    if initial['update']!=0 or initial['optimizer']['state'] or not torch.equal(
            initial['value'],clean.detach().cpu()):
        raise ValueError('Calibration clean initialization differs')
    calibration=torch.load(reuse['checkpoint'],map_location='cpu',weights_only=False)
    gradient=calibration['gradient']
    if gradient.shape!=clean.shape or gradient.dtype!=clean.dtype or not torch.isfinite(gradient).all():
        raise ValueError('Reused calibration gradient invalid')
    if calibration['report']['loss']!=1. or calibration['reference_optimizer']!=OptimizerSpec(name='adam',lr=.0003).config():
        raise ValueError('Reused calibration reference differs')
    from .optimizer_calibration import projected_step_l2
    calibration['reference_step_l2_accurate_diagnostic']=projected_step_l2(
        clean.detach().cpu(),gradient,OptimizerSpec(name='adam',lr=.0003))
    calibration['reference_step_l2_preserved_from_registered_capture']=True
    calibration['reuse_provenance']=reuse
    calibration['original_capture_counters']={k:calibration[k] for k in (
        'gradient_seconds','gradient_evaluations','actual_cfg_branch_forward_calls','denoiser_backward_calls')}
    for key in calibration['original_capture_counters']: calibration[key]=0
    return calibration


def run_extension_suite(*, plan_path, root, rank, common, clean, objective,
                        activate_teacher, evaluate, synchronize, tracker_options, parent_tracker):
    plan=json.loads(Path(plan_path).read_text())
    arms=plan['arms']
    conservative=plan.get('controller')=='historical_plateau_with_threshold'
    if conservative:
        from .conservative_fit import HistoricalThresholdRule,fit_conservative
        if plan.get('user_authorized_checkpoint_reuse') is not True or [a['optimizer'] for a in arms]!=['momentum_pgd','lion','adam']:
            raise ValueError('Registered reuse authorization/three families missing')
        if any(a.get('calibrate_projected_step') or a.get('adaptive_policy') for a in arms):
            raise ValueError('Reuse is not a new calibration or adaptive study')
        if abs(common['accepted_teacher_native_loss']-plan['accepted_teacher_loss'])>1e-6:
            raise ValueError('Reused teacher full-native loss fidelity failed')
        if common['noise_sha256']!=plan['noise_sha256']:
            raise ValueError('Registered reuse noise differs')
        rule=HistoricalThresholdRule(**plan['pixel_rule'])
    if len({a['name'] for a in arms})!=len(arms): raise ValueError('Duplicate arm identity')
    if common['pixel_score_mode']!='streamed': raise ValueError('This registered suite requires audited streamed scoring')
    root=Path(root); results=[]; suite_started=time.monotonic()
    if rank==0: (root/'extension-plan.json').write_text(json.dumps(plan,indent=2))
    parent_tracker.finish({'stop_reason':'shared_native_controls_ready','optimizer_updates':0,
        'setup_seconds_before_extensions':common['setup_seconds_before_extensions']})
    active_teacher=None
    calibration=load_registered_calibration(plan['reuse_calibration'],common,clean) if plan.get('reuse_calibration') else None
    if calibration is not None and rank==0:
        torch.save(calibration,root/'first-step-calibration.pt')
        (root/'first-step-calibration.json').write_text(json.dumps(
            {k:v for k,v in calibration.items() if k!='gradient'},indent=2))
    for arm in arms:
        teacher_sha=file_sha(arm['teacher_checkpoint'])
        if teacher_sha!=arm['teacher_sha256']: raise ValueError('Registered teacher bytes differ')
        spec=OptimizerSpec(name=arm['optimizer'],lr=arm['lr'],rms_alpha=.99,
            beta1=arm.get('beta1',.9),beta2=arm.get('beta2',.999),
            momentum=arm.get('momentum',.9))
        state=None; lineage={}
        if arm.get('resume_checkpoint'):
            if file_sha(arm['resume_checkpoint'])!=arm['resume_sha256']:
                raise ValueError('Registered current checkpoint bytes differ')
            if file_sha(arm['lineage_config'])!=arm['lineage_config_sha256']:
                raise ValueError('Registered lineage config bytes differ')
            lineage=json.loads(Path(arm['lineage_config']).read_text())
            verify_lineage(lineage,common,teacher_sha,spec)
            state=torch.load(arm['resume_checkpoint'],map_location='cpu',weights_only=False)
            if state['update']!=arm['start_update']: raise ValueError('Registered update differs')
        elif arm['start_update']!=0: raise ValueError('Fresh arm requires update0')
        directory=root/arm['name']
        # Identity includes bank bytes; changing teacher always clears/captures a separate target.
        bank_path=arm.get('frozen_banks')
        if bank_path and file_sha(bank_path)!=arm['frozen_banks_sha256']:
            raise ValueError('Registered frozen bank bytes differ')
        identity=(teacher_sha,arm.get('frozen_banks_sha256'))
        if identity!=active_teacher:
            synchronize(); tick=time.monotonic()
            teacher_info=activate_teacher(arm['teacher_checkpoint'],bank_path,directory)
            synchronize(); teacher_setup_seconds=time.monotonic()-tick
            active_teacher=identity
        else: teacher_setup_seconds=0.
        calibration_info={}
        if arm.get('calibrate_projected_step') or arm['optimizer']=='lbfgs_probe':
            from .optimizer_calibration import projected_step_l2,projected_rate
            if calibration is None:
                synchronize(); tick=time.monotonic()
                parameter=torch.nn.Parameter(clean.detach().clone())
                gradient,report=objective(parameter,gradient=True)
                synchronize(); cost=time.monotonic()-tick
                if gradient is None or not torch.isfinite(gradient).all():
                    raise RuntimeError('Calibration gradient invalid')
                if abs(report['loss']-1.)>1e-6: raise RuntimeError('Calibration did not start clean')
                parameter.grad=gradient.detach().clone()
                norm=float(torch.nn.utils.clip_grad_norm_([parameter],10.))
                clipped=parameter.grad.detach().cpu(); original=clean.detach().cpu()
                reference=OptimizerSpec(name='adam',lr=.0003)
                target=projected_step_l2(original,clipped,reference)
                calibration={'gradient':clipped,'reference_step_l2':target,
                    'gradient_norm_before_clip':norm,'gradient_seconds':cost,'report':report,
                    'gradient_evaluations':1,'actual_cfg_branch_forward_calls':160,
                    'denoiser_backward_calls':40,'reference_optimizer':reference.config()}
                if rank==0:
                    torch.save(calibration,root/'first-step-calibration.pt')
                    (root/'first-step-calibration.json').write_text(json.dumps(
                        {k:v for k,v in calibration.items() if k!='gradient'},indent=2))
                del parameter,gradient
            if arm['optimizer']!='lbfgs_probe':
                rate,observed=projected_rate(clean.detach().cpu(),calibration['gradient'],spec,
                    calibration['reference_step_l2']*arm.get('step_scale',1.))
                spec=replace(spec,lr=rate)
                calibration_info={'first_step_matching_only':True,'calibrated_lr':rate,
                    'observed_projected_step_l2':observed,
                    'reference_adam_projected_step_l2':calibration['reference_step_l2'],
                    'step_scale':arm.get('step_scale',1.),'norm_reduction_dtype':'float64',
                    'parameter_and_optimizer_dtype_unchanged':True,
                    'reused_calibration':calibration.get('reuse_provenance'),
                    'registered_reference_preserved':calibration.get('reference_step_l2_preserved_from_registered_capture',False),
                    'accurate_reference_diagnostic':calibration.get('reference_step_l2_accurate_diagnostic')}
        config={**common,'arm':arm['name'],'optimizer':spec.config(),
            'initialization':'continuous_checkpoint_optimizer_state' if state else 'exact_clean_fresh_optimizer',
            'clean_start_lineage':True,'resume_checkpoint':arm.get('resume_checkpoint'),
            'resume_checkpoint_sha256':arm.get('resume_sha256'),
            'lineage_config_sha256':arm.get('lineage_config_sha256'),
            'teacher_initialization_checkpoint':arm['teacher_checkpoint'],
            'teacher_initialization_checkpoint_sha256':teacher_sha,
            'teacher_comparison':arm['teacher_comparison'],'pixel_teacher_swapped_during_arm':False,
            'frozen_banks_sha256':arm.get('frozen_banks_sha256'),
            'rate_only_branch':lineage.get('rate_only_branch'),
            'registered_rate_comparison':arm.get('registered_rate_comparison'),
            'legacy_bank_bytes_retained':False if state else None,
            'legacy_bank_fidelity_gate':'current checkpoint all-call loss <=1e-6 before any step' if state else None,
            'teacher_setup_seconds_this_arm':teacher_setup_seconds,'teacher_target_evidence':teacher_info,
            'scheduler':'native_loss_feedback_finite_no_early_stop' if arm.get('adaptive_policy') else 'registered_constant_rate_calibration_no_early_stop',
            'adaptive_policy':arm.get('adaptive_policy'),
            'scheduler_final_neighborhood_probe':False,'teacher_updates':0,
            'pixel_updates':arm.get('additional_updates'),'start_update':arm['start_update'],
            'rms_bias_corrected':spec.name=='rmsprop','gradient_path_changed':False,
            'allocator_clear_mode':'objective','cache_mode_status':'exploratory_equal_across_arms',
            'production_defaults_changed':False,'finite_calibration_not_convergence':True}
        if conservative:
            config.update(scheduler='historical_plateau_with_threshold',pixel_rule=plan['pixel_rule'],
                scheduler_final_neighborhood_probe=True,finite_calibration_not_convergence=False,
                user_authorized_checkpoint_reuse=True,shared_precomputed_d0_teacher=True,
                full_fresh_three_stage_pipeline=False,legacy_bank_bytes_retained=True,
                schedule_half_after=arm.get('half_rate_after_update'),
                shared_ancestry=plan['shared_ancestry'])
        config.update({'rate_calibration':calibration_info,
            'pixel_optimizer':spec.name,'pixel_optimizer_config':spec.config(),
            'pixel_lr':spec.lr,'pixel_learning_rates':[spec.lr],
            'gradient_normalization':'global_L2_before_EMA_and_global_L2_direction' if spec.name=='momentum_pgd' else 'none',
            'optimizer_class':{'adam':'torch.optim.Adam','sgd':'torch.optim.SGD',
                'momentum_pgd':'NormalizedMomentumPGD','lion':'Lion',
                'lbfgs_probe':'torch.optim.LBFGS_projected_safeguarded_probe'}.get(spec.name,spec.name)})
        if spec.name=='lbfgs_probe':
            config.update({'optimizer':{'name':'lbfgs_probe','lr':1.,'history_size':5,
                'max_iter':1,'line_search_fn':None,'weight_decay':0.,
                'projected_proposal_l2_cap':calibration['reference_step_l2'],
                'native_backtracking_scales':[1.,.5,.25]},
                'pixel_lr':1.,'pixel_learning_rates':[1.],
                'pixel_optimizer_config':{'name':'lbfgs_probe','lr':1.,'history_size':5,
                    'max_iter':1,'line_search_fn':None},
                'exact_gradient_or_strong_wolfe_guarantee':False})
        options={**tracker_options,'run_name':tracker_options['run_name']+'-'+arm['name']}
        arm_tracker=RunTracker(directory,config=config,**options) if rank==0 else NullTracker()
        if rank==0:
            arm_tracker.log_video('teacher','frozen_activation_diagnostic',teacher_info['activation_video'])
        try:
            if conservative:
                arm_started=time.monotonic()
                best,result=fit_conservative(initial=clean,objective=objective,spec=spec,
                    rule=rule,root=directory/'fit',rank=rank,tracker=arm_tracker,
                    synchronize=synchronize,stage='pixel',clamp_pixels=True,
                    expected_initial_loss=1.,checkpoint_interval=12,video_interval=30,
                    video_callback=evaluate,resume_checkpoint=arm.get('resume_checkpoint'),
                    resume_sha256=arm.get('resume_sha256'),allow_checkpoint_reuse=True,
                    schedule_half_after=arm.get('half_rate_after_update'))
                selected=directory/'selected'
                if rank==0:selected.mkdir(exist_ok=False)
                synchronize()
                result.update(evaluate(best,result['best_update'],selected,arm_tracker))
                result['new_arm_seconds_including_replays']=time.monotonic()-arm_started
                result['ancestral_objective_evaluations']=state['objective_evaluations'] if state else 0
                result['ancestral_gradient_evaluations']=state['gradient_evaluations'] if state else 0
                new_evals=result['objective_evaluations']-result['ancestral_objective_evaluations']
                new_grads=result['gradient_evaluations']-result['ancestral_gradient_evaluations']
                replay_count=len(result['intermediate_replays'])+1
                result.update(new_objective_evaluations=new_evals,new_gradient_evaluations=new_grads,
                    ordinary_png_replays=replay_count,
                    actual_cfg_branch_forward_calls_excluding_setup=160*new_grads+80*(new_evals-new_grads)+80*replay_count,
                    denoiser_backward_calls=40*new_grads,full_fresh_three_stage_pipeline=False)
                if rank==0:(directory/'complete.json').write_text(json.dumps(result,indent=2))
                arm_tracker.finish(result)
                del best
            elif spec.name=='lbfgs_probe':
                from .lbfgs_probe import run_lbfgs_probe
                result=run_lbfgs_probe(initial=clean,objective=objective,root=directory,
                    rank=rank,tracker=arm_tracker,synchronize=synchronize,
                    calibration=calibration,updates=arm['additional_updates'],evaluate=evaluate)
            else:
                result=run_finite_arm(initial=clean,objective=objective,spec=spec,
                    updates=arm['additional_updates'],root=directory,rank=rank,tracker=arm_tracker,
                    synchronize=synchronize,clamp_pixels=True,bias_correct_rms=spec.name=='rmsprop',
                    expected_initial_loss=1.0,resume_state=state,checkpoint_interval=12,
                    video_updates=arm['current_video_updates'],video_callback=evaluate,
                    adaptive_policy=arm.get('adaptive_policy'))
        except BaseException as error:
            if rank==0: (directory/'failure.txt').write_text(repr(error))
            arm_tracker.finish({'stop_reason':'failure','error':repr(error)})
            raise
        result.update({'arm':arm['name'],'teacher_sha256':teacher_sha})
        if not conservative and spec.name!='lbfgs_probe': result.update({
            'guided_denoiser_forward_calls_excluding_setup':40*(1+3*arm['additional_updates'])+40*(1+len(arm['current_video_updates'])),
            'actual_cfg_branch_forward_calls_excluding_setup':80*(1+3*arm['additional_updates'])+80*(1+len(arm['current_video_updates'])),
            'denoiser_backward_calls':40*arm['additional_updates']})
        results.append(result)
        if rank==0: (root/'extension-progress.json').write_text(json.dumps(results,indent=2))
        del state; synchronize()
    result={'stop_reason':'registered_extension_suite_complete','results':results,
        'suite_seconds_excluding_shared_setup':time.monotonic()-suite_started,
        'converged':False,'attack_success_claimed':False,'production_defaults_changed':False}
    if rank==0: (root/'complete.json').write_text(json.dumps(result,indent=2))
    return result
