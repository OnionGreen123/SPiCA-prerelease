"""Independent scalar/clock replay of historical plateau plus threshold fits.

Does not import the live controller and does not rerun network inference.
"""
import math
from statistics import median
import torch


def audit_conservative_stage(latest, selected, cfg, stage, family, *,
                             allow_continuation=False, require_terminal=True):
    rule=cfg[stage+'_rule'];spec=latest['optimizer_spec']
    interval=latest.get('validation_interval_updates',1);first_plateau=latest.get('first_plateau_stop',False)
    if interval not in (1,10) or rule['window']%interval:raise ValueError('Invalid sparse evaluation cadence')
    window=rule['window']//interval
    if interval==10 and not first_plateau:raise ValueError('Sparse production requires first plateau')
    noise_policy=cfg.get('noise_pool');selection_count=len(noise_policy['selection_seeds']) if noise_policy else 1
    probe_gradient_count=0
    history=latest['history'];events=latest['events']
    if noise_policy:
        expected_noise_state=dict(stage=stage,next_draw_index=latest['update'],policy=noise_policy)
        if latest.get('noise_objective_state')!=expected_noise_state:
            raise ValueError('Noise draw state differs from completed update count')
    if (latest['continuation'] is not None or not latest['fresh_optimizer']) and not allow_continuation:
        raise ValueError('Independent run borrowed a previous stage state')
    resume_points=[]
    ancestor=latest.get('continuation')
    while ancestor:
        if ancestor.get('same_case_stage_cap_amendment'):
            proof=ancestor['stage_resume_proof']
            if ancestor['rescoring_objectives']!=0 or not ancestor['optimizer_state_loaded_without_reset'] or proof['schema']!='same_case_stage_cap_resume_v2':raise ValueError('Invalid explicit same-case stage continuation')
            if not allow_continuation:raise ValueError('Continuation not enabled by exact plan')
        else:
            if ancestor.get('rescoring_objectives')!=1:raise ValueError('Uncounted continuation rescore')
            resume_points.append(ancestor['update'])
        ancestor=ancestor.get('parent_continuation')
    if latest['controller_kind']!='historical_plateau_with_threshold' or latest['rule']!=rule:
        raise ValueError('Historical controller registration differs')
    if [r['update'] for r in history]!=list(range(latest['update']+1)):
        raise ValueError('Complete independent history missing')
    losses=[];bests=[];phase=phase_start=0
    best=float('inf');best_update=0;best_clock=clock=0
    evaluations=gradients=0
    rates=[spec['lr']*f for f in (1.,.3,.09)]
    indexed={e['update']:e for e in events}
    if len(indexed)!=len(events):raise ValueError('Duplicate scheduler update events')
    for update,row in enumerate(history):
        if update%interval:
            if row.get('loss') is not None or row.get('native_evaluated') is not False or row.get('checkpoint_native_loss') is not None:raise ValueError('Unscored update claimed native loss')
            if row['controller']['action']!='await_native_validation' or row['controller']['stop'] or row['controller']['proceed']:raise ValueError('Unscored update selected/stopped')
            if row['lr']!=rates[phase] or row['lr_phase']!=phase:raise ValueError('Unscored update LR differs')
            if row['optimizer_step_before']!=clock or row['optimizer_step_after_gradient']!=clock+1:raise ValueError('Unscored optimizer clock differs')
            clock+=1;evaluations+=1;gradients+=1
            if (row['gradient_actual_cfg_branch_forward_calls'],row['gradient_denoiser_backward_calls'],row['actual_cfg_branch_forward_calls'],row['denoiser_backward_calls'])!=(160,40,0,0):raise ValueError('Unscored call accounting differs')
            if noise_policy:
                from .noise_pool import draw_seed
                if row['gradient_noise_draw_index']!=update-1 or row['gradient_noise_seeds']!=[draw_seed(stage,update-1,noise_policy)]:raise ValueError('Unscored gradient draw differs')
            if row['objective_evaluations']!=evaluations or row['gradient_evaluations']!=gradients:raise ValueError('Unscored count differs')
            if update in indexed:raise ValueError('Unscored scheduler event')
            continue
        if row.get('loss') is None:raise ValueError('Scored cadence row has no native score')
        loss=float(row['loss'])
        if noise_policy:
            from .noise_pool import check_selection_row,draw_seed
            check_selection_row(row,noise_policy)
            if update and (row['gradient_noise_draw_index']!=update-1 or row['gradient_noise_seeds']!=[draw_seed(stage,update-1,noise_policy)]):
                raise ValueError('Saved training noise schedule differs')
        if not math.isfinite(loss):raise ValueError('Nonfinite history loss')
        losses.append(loss);bests.append(min(loss,bests[-1]) if bests else loss)
        if update:
            lr=rates[phase]
            if stage=='pixel' and family=='lion' and update>60:lr*=.5
            if abs(row['lr']-lr)>1e-12 or row['lr_phase']!=phase:
                raise ValueError('Independently recomputed LR differs')
            if row['optimizer_step_before']!=clock or row['optimizer_step_after_gradient']!=clock+1:
                raise ValueError('Optimizer memory clock/reset accounting differs')
            clock+=1;evaluations+=2;gradients+=1
            if (row['gradient_actual_cfg_branch_forward_calls'],row['gradient_denoiser_backward_calls'],
                row['actual_cfg_branch_forward_calls'],row['denoiser_backward_calls'])!=(160,40,80*selection_count,0):
                raise ValueError('Native gradient/score call counts differ')
        else:evaluations+=1
        if loss<best:best=loss;best_update=update;best_clock=clock
        action='continue'
        if best<rule['accept_below']:action='loss_threshold_accepted'
        elif len(losses)-phase_start-1>=window*rule['quiet_windows']:
            span=window*rule['quiet_windows'];first=len(losses)-1-span
            tolerance=max(rule['absolute_tolerance'],rule['relative_tolerance']*abs(bests[-1]))
            gains=[bests[first+j*window]-bests[first+(j+1)*window]
                   for j in range(rule['quiet_windows'])]
            total=bests[first]-bests[-1]
            med_gain=median(losses[first+1:first+1+window])-median(losses[-window:])
            tail=losses[-window:]
            slopes=[(tail[j]-tail[i])/(j-i) for i in range(len(tail)) for j in range(i+1,len(tail))]
            decline=max(0.,-median(slopes)*window)
            quiet=total<=tolerance and all(g<=tolerance for g in gains) and med_gain<=tolerance and decline<=tolerance
            if quiet:action='reduce_lr' if phase<2 and not first_plateau else 'verify_neighborhood'
            if update and row['controller'].get('tolerance')!=tolerance:
                raise ValueError('Historical tolerance differs')
        if action=='reduce_lr':
            event=indexed.get(update)
            if not event or event['event']!='reduce_lr_restore_best' or event['restored_best_update']!=best_update:
                raise ValueError('Restore-best scheduler event differs')
            if event['restored_optimizer_step']!=best_clock:raise ValueError('Best moments not restored')
            clock=best_clock;phase+=1
            losses.append(best);bests.append(min(bests[-1],best));phase_start=len(losses)-1
        elif action=='verify_neighborhood':
            event=indexed.get(update)
            if not event or event['event']!='verify_neighborhood':raise ValueError('Neighborhood evidence absent')
            probes=event['probes']
            probe_gradient_count+=1
            if noise_policy:
                check_selection_row(event['probe_gradient_report'],noise_policy)
                if event['probe_gradient_report']['actual_cfg_branch_forward_calls']!=160*selection_count:raise ValueError('Probe gradient count differs')
            if len(probes)!=4:raise ValueError('Four native neighborhood scores missing')
            for p,(scale,sign) in zip(probes,[(spec['lr'],-1),(spec['lr'],1),(3*spec['lr'],-1),(3*spec['lr'],1)]):
                if noise_policy:
                    check_selection_row(p['objective_report'],noise_policy)
                    if p['objective_report']['loss']!=p['loss'] or p['objective_report']['actual_cfg_branch_forward_calls']!=80*selection_count:
                        raise ValueError('Probe score does not use the fixed selection mean')
                if p['scale']!=scale or p['sign']!=sign or not math.isfinite(p['loss']):
                    raise ValueError('Neighborhood proposal evidence differs')
            if first_plateau:
                rescore=event['best_rescore']
                if abs(rescore['loss']-best)>max(1e-6,abs(best)*1e-5):raise ValueError('Exact best rescore differs')
                if noise_policy:
                    check_selection_row(rescore,noise_policy)
                    if rescore['noise_seeds']!=noise_policy['selection_seeds']:raise ValueError('Best rescore changed selection pool')
            evaluations+=5+int(first_plateau);gradients+=1;clock=best_clock
            baseline=best;trial=min(p['loss'] for p in probes)
            improvement=baseline-min(baseline,trial)
            tolerance=max(rule['absolute_tolerance'],rule['relative_tolerance']*abs(baseline))
            expected_probe='continue_from_probe' if improvement>tolerance else ('practical_plateau' if first_plateau else 'local_plateau_verified')
            if event['result']['action']!=expected_probe:
                raise ValueError('Independent neighborhood decision differs')
            if trial<best:
                best=trial;best_update=update;best_clock=clock=0
                losses.append(best);bests.append(min(bests[-1],best));phase_start=len(losses)-1
            if best<rule['accept_below']:action='loss_threshold_accepted'
            elif expected_probe in ('practical_plateau','local_plateau_verified'):action=expected_probe
        elif update in indexed:
            raise ValueError('Unregistered scheduler event')
        actual=row['controller']['action']
        if actual!=action:
            raise ValueError('Independent historical/threshold decision differs at '+str(update))
        if update<len(history)-1 and actual in ['loss_threshold_accepted','local_plateau_verified','practical_plateau']:
            raise ValueError('Training continued after valid stop')
        expected_evaluations=evaluations+sum(update>point for point in resume_points)
        if row['objective_evaluations']!=expected_evaluations or row['gradient_evaluations']!=gradients:
            raise ValueError('Full native evaluation/probe counts differ')
    if require_terminal and history[-1]['controller']['action'] not in ['loss_threshold_accepted','local_plateau_verified','practical_plateau']:
        raise ValueError('Terminal historical or threshold decision absent')
    if latest['best_update']!=best_update or latest['best_loss']!=best or selected['update']!=best_update:
        raise ValueError('Selected best checkpoint differs including native probes')
    if not torch.equal(selected['value'],latest['best_value']):raise ValueError('Selected continuous value differs')
    policy=latest['policy']
    if policy.get('stop_at_first_plateau',False)!=first_plateau or policy['window']!=window:raise ValueError('Controller cadence or first-plateau policy differs')
    if policy['losses']!=losses or policy['bests']!=bests or policy['phase']!=phase or policy['phase_start']!=phase_start:
        raise ValueError('Serialized historical controller differs')
    if policy['wall_cap_seconds'] is not None:raise ValueError('Unauthorized serious-fit wall cap')
    for state,expected_clock in [(latest,clock),(selected,best_clock)]:
        if not torch.isfinite(state['value']).all():raise ValueError('Nonfinite parameter')
        memories=list(state['optimizer']['state'].values())
        actual_clock=0 if not memories else int(float(memories[0]['step']))
        if actual_clock!=expected_clock:raise ValueError('Saved optimizer clock differs')
        for memory in memories:
            for tensor in memory.values():
                if isinstance(tensor,torch.Tensor) and not torch.isfinite(tensor).all():
                    raise ValueError('Nonfinite moments')
    return {'stage':stage,'updates':latest['update'],'best_update':best_update,'best_loss':best,
        'stop_reason':history[-1]['controller']['action'],
        'independent_scalar_controller_replay_passed':True,
        'fresh_state_no_ancestral_checkpoint':latest.get('continuation') is None,
        'continuation_rescore_objectives':len(resume_points),
        'objective_evaluations':evaluations+len(resume_points),
        'gradient_evaluations':gradients,'actual_cfg_branch_forwards':160*(gradients-probe_gradient_count)+160*selection_count*probe_gradient_count+80*selection_count*(evaluations+len(resume_points)-gradients),
        'actual_denoiser_backwards':40*(gradients-probe_gradient_count)+40*selection_count*probe_gradient_count}
