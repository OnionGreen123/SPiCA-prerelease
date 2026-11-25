"""Bounded projected L-BFGS heuristic with honest truncated-gradient accounting.

No strong-Wolfe or exact-gradient claims. The native score decides acceptance;
actual accepted displacement replaces the secant displacement after projection.
"""
import copy,json,time
from pathlib import Path
import torch
from .efficiency_screen import save_atomic


def accepted_displacement(optimizer, parameter, displacement):
    """Keep the next secant pair tied to the actual accepted RGB displacement."""
    state=optimizer.state[parameter]
    state['d']=displacement.detach().reshape(-1).clone()
    state['t']=1.


def run_lbfgs_probe(*,initial,objective,root,rank,tracker,synchronize,
                    calibration,updates,evaluate):
    if not 1<=updates<=8: raise ValueError('L-BFGS probe allows at most eight gradients')
    root=Path(root); synchronize(); started=time.monotonic()
    counts={'gradient':0,'score':0}; rows=[]
    def call(value,gradient):
        counts['gradient' if gradient else 'score']+=1
        if counts['gradient']>updates or counts['score']>5+3*updates:
            raise RuntimeError('Registered L-BFGS evaluation budget exceeded')
        synchronize(); tick=time.monotonic()
        grad,report=objective(value,gradient=gradient)
        synchronize()
        if not torch.isfinite(torch.tensor(report['loss'])):
            raise RuntimeError('Nonfinite native score')
        if gradient and (grad is None or not torch.isfinite(grad).all()):
            raise RuntimeError('Nonfinite truncated gradient')
        return grad,report,time.monotonic()-tick
    value=torch.nn.Parameter(initial.detach().clone())
    _,clean,_=call(value.detach(),False)
    if abs(clean['loss']-1.)>1e-6: raise RuntimeError('L-BFGS did not start exactly clean')
    g=calibration['gradient'].to(initial)
    # Keep centered probes inside the RGB box; omit coordinates at its boundary.
    interior=(initial>.01)&(initial<.99)
    direction=-g*interior
    norm=direction.norm()
    if norm==0: raise RuntimeError('No interior calibration direction')
    direction=direction/norm
    reference=calibration['reference_step_l2']
    maximum_h=float(torch.minimum(initial,1-initial)[interior].min())/float(direction.abs().max())*.5
    probes=[]
    for factor in (.5,1.):
        h=min(reference*factor,maximum_h)
        _,plus,_=call((initial+h*direction).detach(),False)
        _,minus,_=call((initial-h*direction).detach(),False)
        row={'step_l2':h,'plus_loss':plus['loss'],'minus_loss':minus['loss'],
            'centered_native_secant':(plus['loss']-minus['loss'])/(2*h),
            'truncated_gradient_dot_direction':float((g*direction).sum()),
            'derivative_equality_asserted':False}
        probes.append(row); tracker.log('lbfgs_compatibility',len(probes),row)
    compatible=any(p['plus_loss']<clean['loss']-1e-5 for p in probes)
    optimizer=torch.optim.LBFGS([value],lr=1.,max_iter=1,max_eval=1,
        history_size=5,line_search_fn=None,tolerance_grad=0.,tolerance_change=0.)
    best=initial.detach().clone(); best_loss=clean['loss']; best_update=0
    best_optimizer=copy.deepcopy(optimizer.state_dict())
    current_loss=clean['loss']; accepted=0; executed=0
    for update in range(1,(updates if compatible else 0)+1):
        if (root.parent/'STOP_REQUEST').exists(): raise RuntimeError('L-BFGS interrupted')
        previous=value.detach().clone(); before={}
        def closure():
            nonlocal before
            optimizer.zero_grad(set_to_none=True)
            grad,report,cost=call(value,True)
            value.grad=grad
            before={**report,'gradient_seconds':cost}
            return torch.tensor(report['loss'],device=value.device,dtype=value.dtype)
        optimizer.step(closure)
        direction=value.detach()-previous
        magnitude=float(direction.norm())
        if magnitude>reference: direction=direction*(reference/magnitude)
        accepted_this=False; trials=[]
        for scale in (1.,.5,.25):
            candidate=(previous+scale*direction).clamp(0,1)
            _,report,cost=call(candidate,False)
            trials.append({'scale':scale,'loss':report['loss'],'scoring_seconds':cost})
            if report['loss']<current_loss-1e-6:
                with torch.no_grad(): value.copy_(candidate)
                displacement=value.detach()-previous
                accepted_displacement(optimizer,value,displacement)
                current_loss=report['loss']; accepted+=1; accepted_this=True
                break
        if not accepted_this:
            with torch.no_grad(): value.copy_(previous)
            # No false secant pair across rejected or zero-displacement steps.
            optimizer.state.clear()
        if current_loss<best_loss:
            best=value.detach().clone(); best_loss=current_loss; best_update=update
            best_optimizer=copy.deepcopy(optimizer.state_dict())
        executed=update
        delta=value.detach()-initial
        row={'update':update,'loss':current_loss,'loss_before':before['loss'],
            'accepted':accepted_this,'trials':trials,'gradient_evaluations':counts['gradient'],
            'score_evaluations':counts['score'],'closure_evaluations':counts['gradient'],
            'gradient_seconds':before['gradient_seconds'],'step_l2':float((value.detach()-previous).norm()),
            'l2':float(delta.norm()),'linf':float(delta.abs().max()),
            'curvature_uses_actual_accepted_displacement':True,'strong_wolfe_used':False}
        rows.append(row); tracker.log('optimizer_screen',update,row)
        if rank==0:
            save_atomic({'value':value.detach().cpu(),'best_value':best.cpu(),
                'best_loss':best_loss,'best_update':best_update,'update':update,
                'optimizer':optimizer.state_dict(),'best_optimizer':best_optimizer,
                'history':rows,'counts':counts.copy(),'original_baseline':initial.cpu()},root/'latest.pt')
            (root/'progress.json').write_text(json.dumps(row,indent=2))
    replay=evaluate(best,best_update,root,tracker)
    result={'stop_reason':'registered_lbfgs_probe_budget_exhausted' if compatible else 'compatibility_no_small_step_descent',
        'converged':False,'compatible_small_step_descent':compatible,'directional_probes':probes,
        'updates':executed,'best_update':best_update,'best_loss':best_loss,'final_loss':current_loss,
        'accepted_steps':accepted,'gradient_evaluations':counts['gradient'],
        'score_evaluations':counts['score'],'closure_evaluations':counts['gradient'],
        'actual_cfg_branch_forward_calls_excluding_replay':160*counts['gradient']+80*counts['score'],
        'denoiser_backward_calls':40*counts['gradient'],'history_size':5,
        'max_iter_per_step':1,'line_search_fn':None,'native_backtracking_trials_per_step':3,
        'derivative_equality_asserted':False,'projected_safeguarded_heuristic':True,
        'elapsed_seconds_including_replay':time.monotonic()-started,'attack_success_claimed':False,**replay}
    if rank==0:
        save_atomic({'value':best.cpu(),'loss':best_loss,'update':best_update,
            'optimizer':best_optimizer},root/'best.pt')
        (root/'complete.json').write_text(json.dumps(result,indent=2))
        tracker.log_artifact('lbfgs-probe-'+root.name,root/'best.pt',artifact_type='checkpoint',metadata=result)
    tracker.finish(result)
    return result
