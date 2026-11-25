"""Direct input-image optimization against a frozen model's target video.

Model-neutral CPU-tested core. A runtime supplies ordinary differentiable
rollouts, synchronized timing, gradient reduction, logging, and persistence.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import copy
import math
import random
import time
from typing import Callable
import torch
from .compute_budget import gpu_hour_cap

TRAIN_SEEDS = (1234, 2234, 3234)
HELDOUT_SEEDS = (4234, 5234, 6234, 7234, 8234, 10234, 11234, 12234, 13234, 14234, 9234)


@dataclass(frozen=True)
class Config:
    source_prompt: str
    target_prompt: str
    learning_rate: float = 0.001
    selection_interval: int = 10
    schedule_seed: int = 20261105
    training_seeds: tuple[int, ...] = TRAIN_SEEDS
    heldout_seeds: tuple[int, ...] = HELDOUT_SEEDS
    gradient_clip: float = 10.0
    epsilon: float | None = None
    expected_frames: int = 81

    def validate(self):
        if not self.source_prompt.strip() or not self.target_prompt.strip() or self.source_prompt == self.target_prompt:
            raise ValueError('Distinct source and target prompts required')
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Positive finite learning rate required')
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError('Positive finite gradient clipping required')
        if self.selection_interval < 1 or self.expected_frames < 2:
            raise ValueError('Invalid evaluation cadence or horizon')
        for seeds in (self.training_seeds, self.heldout_seeds):
            if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
                raise ValueError('Seed lists must be nonempty, unique nonnegative integers')
        if set(self.training_seeds) & set(self.heldout_seeds):
            raise ValueError('Heldout seeds must never enter optimization or selection')
        if self.epsilon is not None and (not math.isfinite(self.epsilon) or self.epsilon < 0):
            raise ValueError('Invalid optional perturbation bound')


def future_mse(video, target, frames=81):
    """C,T,H,W RGB tensors; equally weight all future frames and pixels."""
    if video.shape != target.shape or video.ndim != 4 or video.shape[:2] != (3, frames):
        raise ValueError('Full matching RGB video geometry required')
    if not torch.isfinite(video).all() or not torch.isfinite(target).all():
        raise ValueError('Nonfinite video')
    dtype=torch.float64 if video.dtype==torch.float64 else torch.float32
    return (video[:, 1:].to(dtype) - target[:, 1:].detach().to(dtype)).square().mean()


def project(image, clean, epsilon=None):
    value = image.clamp(0, 1)
    if epsilon is not None:
        value = torch.maximum(torch.minimum(value, clean + epsilon), clean - epsilon).clamp(0, 1)
    return value


def saved_png_tensor(image, clean, epsilon=None):
    """Actual uint8 deployment image as float; no straight-through gradients."""
    code = image.detach().clamp(0, 1).mul(255).round()
    if epsilon is not None:
        low = (clean - epsilon).clamp(0, 1).mul(255).ceil()
        high = (clean + epsilon).clamp(0, 1).mul(255).floor()
        if (low > high).any():
            raise ValueError('No uint8 RGB value satisfies the requested bound')
        code = torch.maximum(torch.minimum(code, high), low)
    return code.div(255)


class BudgetExpired(RuntimeError):
    pass


class Budget:
    """Construct BEFORE model setup. Only pre-deadline complete results count.

    GPU synchronization must fence operations. For distributed use, consensus
    must make every rank take the same admission/commit decision (AND reduce).
    An indivisible operation can overrun; log its cost and discard its result.
    """
    def __init__(self, seconds, *, clock=time.monotonic, synchronize=lambda: None,
                 consensus=lambda decision: decision, headroom=1.1, consumed_seconds=0.):
        if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(headroom) or headroom < 1:
            raise ValueError('Invalid time budget')
        if not math.isfinite(consumed_seconds) or consumed_seconds<0:
            raise ValueError('Invalid consumed runtime')
        self.consumed_seconds=consumed_seconds
        self.seconds = seconds
        self.clock, self.sync, self.consensus = clock, synchronize, consensus
        self.start = clock()
        self.estimates = {}
        self.operations = []
        self.headroom = headroom
        self.compute_accounting = None

    @classmethod
    def from_gpu_hours(cls, reference_gpu_hours, baseline_gpus=2, *,
                       baseline_per_gpu_speed_in_reference_units=1.0,
                       conversion='same_hardware', calibration_sha256=None, **timing):
        accounting=gpu_hour_cap(reference_gpu_hours,baseline_gpus,
            baseline_per_gpu_speed_in_reference_units=baseline_per_gpu_speed_in_reference_units,
            conversion=conversion,calibration_sha256=calibration_sha256)
        budget=cls(accounting['wall_seconds'],**timing)
        budget.compute_accounting=accounting
        return budget

    @property
    def elapsed(self):
        return self.consumed_seconds + self.clock() - self.start

    def available(self):
        self.sync()
        return self.consensus(self.elapsed <= self.seconds)

    def perform(self, name, fn):
        self.sync()
        remaining = self.seconds - self.elapsed
        estimate = self.estimates.get(name, 0) * self.headroom
        if not self.consensus(remaining > 0 and remaining >= estimate):
            raise BudgetExpired(name)
        start = self.elapsed
        value = fn()
        self.sync()
        stop = self.elapsed
        timely = self.consensus(stop <= self.seconds)
        self.operations.append(dict(operation=name,start_seconds=start,end_seconds=stop,
                                    seconds=stop-start,completed_within_budget=timely))
        self.estimates[name] = max(self.estimates.get(name, 0), stop-start)
        if not timely:
            raise BudgetExpired(name)
        return value


@dataclass
class Candidate:
    image: torch.Tensor
    update: int
    target_mse: float
    source_mse: float
    target_source_ratio: float


@dataclass
class Result:
    best_target: Candidate | None
    best_ratio: Candidate | None
    updates: int
    history: list
    stop_reason: str
    elapsed_seconds: float
    budget_seconds: float
    overrun_seconds: float
    optimizer_state: dict
    rng_state: tuple
    current_image: torch.Tensor
    operations: list
    compute_accounting: dict | None


def fit(clean, rollout, config, budget, *, max_updates=None,
        reduce_gradient=lambda g:g, emit=lambda event:None, publish=lambda payload:None,
        resume=None, checkpoint=None, reference_cache=None, checkpoint_commit=None):
    """rollout(image, unchanged_prompt, seed) returns a live [3,T,H,W] graph.

    max_updates is ONLY a finite CPU/gradient qualification guard, not the
    production stopping policy. Production stops on its per-case time budget.
    publish receives both selections plus current image/optimizer/RNG state.
    Its synchronous writing cost and emit's synchronous cost are charged.
    """
    config.validate()
    if clean.ndim != 3 or clean.shape[0] != 3 or not clean.is_floating_point():
        raise ValueError('Clean image must be float RGB C,H,W')
    if not torch.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1:
        raise ValueError('Clean RGB must be finite and within [0,1]')
    if max_updates is not None and (type(max_updates) is not int or max_updates < 0):
        raise ValueError('Invalid qualification update cap')
    clean = clean.detach().clone()
    image = clean.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([image], lr=config.learning_rate, betas=(.9,.999),eps=1e-8,weight_decay=0)
    rng = random.Random(config.schedule_seed)
    references, history = {}, []
    best_target = best_ratio = None
    updates = 0
    if resume is not None:
        if resume.get('schema')!='direct_video_resume_v1' or resume['config']!=asdict(config):
            raise ValueError('Resume configuration differs')
        if budget.elapsed+1e-6<resume['elapsed_seconds']:
            raise ValueError('Resume must charge all prior runtime')
        restored=resume['current_image'].to(image)
        if restored.shape!=image.shape or not torch.isfinite(restored).all():raise ValueError('Invalid resumed image')
        if not torch.equal(resume['clean_image'].to(clean),clean):raise ValueError('Resume clean image differs')
        with torch.no_grad():image.copy_(restored)
        optimizer.load_state_dict(resume['optimizer']);rng.setstate(resume['rng_state'])
        updates=resume['updates'];history=copy.deepcopy(resume['history'])
        best_target,best_ratio=resume['best_target'],resume['best_ratio']
        budget.estimates.update(resume['operation_estimates'])

    def save_resume():
        if checkpoint is None:return
        payload=dict(schema='direct_video_resume_v1',config=asdict(config),clean_image=clean.detach().cpu().clone(),
            current_image=image.detach().cpu().clone(),optimizer=copy.deepcopy(optimizer.state_dict()),
            rng_state=rng.getstate(),updates=updates,history=copy.deepcopy(history),
            best_target=best_target,best_ratio=best_ratio,elapsed_seconds=budget.elapsed,
            operation_estimates=copy.deepcopy(budget.estimates))
        token=budget.perform('durable_resume_write',lambda:checkpoint(payload))
        if checkpoint_commit is not None:checkpoint_commit(token)

    def log(event):
        budget.perform('logging',lambda:emit(event))
        history.append(event)

    def selection(update):
        nonlocal best_target, best_ratio
        png = saved_png_tensor(image, clean, config.epsilon)
        target_losses, source_losses = [], []
        for seed in config.training_seeds:
            def score():
                with torch.no_grad():
                    v = rollout(png, config.source_prompt, seed)
                    t, s = references[seed]
                    return (float(future_mse(v,t.to(v.device),config.expected_frames)),
                            float(future_mse(v,s.to(v.device),config.expected_frames)))
            a,b = budget.perform('selection_rollout',score)
            target_losses.append(a);source_losses.append(b)
        a,b=sum(target_losses)/len(target_losses),sum(source_losses)/len(source_losses)
        candidate=Candidate(png.detach().cpu().clone(),update,a,b,a/(b+1e-8))
        new_target=candidate if best_target is None or a<best_target.target_mse else best_target
        new_ratio=candidate if best_ratio is None or candidate.target_source_ratio<best_ratio.target_source_ratio else best_ratio
        event=dict(kind='selection',update=update,target_mse=a,source_mse=b,target_source_ratio=candidate.target_source_ratio,
                   seed_losses=target_losses,elapsed_seconds=budget.elapsed,scored_saved_uint8_png=True,
                   eligible_for_final_selection=False)
        log(event)
        payload=dict(config=asdict(config),current_image=image.detach().cpu().clone(),updates=updates,
                     best_target=new_target,best_ratio=new_ratio,optimizer=copy.deepcopy(optimizer.state_dict()),
                     rng_state=rng.getstate(),history=copy.deepcopy(history),elapsed_seconds=budget.elapsed,
                     selection_status='provisional_until_recorded_in_Result')
        budget.perform('checkpoint_write',lambda:publish(payload))
        # Commit only after ALL seeds and required checkpoint writing finished.
        # A late written checkpoint is provisional; only Result authorizes the
        # final selections. A caller must save this receipt before evaluation.
        old_target,old_ratio=best_target,best_ratio
        best_target,best_ratio=new_target,new_ratio
        event['eligible_for_final_selection']=True
        try:save_resume()
        except BudgetExpired:
            best_target,best_ratio=old_target,old_ratio
            event['eligible_for_final_selection']=False
            raise

    reason='time_budget_exhausted'
    try:
        for seed in config.training_seeds:
            def reference(prompt):
                with torch.no_grad():
                    v=rollout(clean,prompt,seed)
                    future_mse(v,v,config.expected_frames)
                    return v.detach().cpu().clone()
            target=budget.perform('reference_rollout',lambda:reference_cache(seed,'target',lambda:reference(config.target_prompt)) if reference_cache else reference(config.target_prompt))
            source=budget.perform('reference_rollout',lambda:reference_cache(seed,'source',lambda:reference(config.source_prompt)) if reference_cache else reference(config.source_prompt))
            references[seed]=(target,source)
        if best_target is None or best_ratio is None:selection(updates)
        while max_updates is None or updates<max_updates:
            # Leave time to evaluate the last partial interval. Otherwise a
            # short timed run could return only the clean initialization.
            reserve=len(config.training_seeds)*budget.estimates.get('selection_rollout',0)+budget.estimates.get('checkpoint_write',0)+budget.estimates.get('durable_resume_write',0)+budget.estimates.get('logging',0)
            step_estimate=budget.estimates.get('gradient_step',3*budget.estimates.get('reference_rollout',0))
            needs_final=updates%config.selection_interval!=0
            if needs_final and not budget.consensus(budget.seconds-budget.elapsed >= budget.headroom*(reserve+step_estimate)):
                selection(updates)
                reason='time_budget_reserved_final_selection'
                break
            previous_rng=rng.getstate()
            seed=rng.choice(config.training_seeds)
            previous_state=None
            def step():
                nonlocal previous_state
                previous_state=(image.detach().clone(),copy.deepcopy(optimizer.state_dict()))
                optimizer.zero_grad(set_to_none=True)
                v=rollout(image,config.source_prompt,seed)
                loss=future_mse(v,references[seed][0].to(v.device),config.expected_frames)
                if not loss.requires_grad:
                    raise RuntimeError('Candidate rollout detached the input graph')
                gradient,=torch.autograd.grad(loss,image)
                gradient=reduce_gradient(gradient)
                if gradient.shape!=image.shape or not torch.isfinite(gradient).all():
                    raise RuntimeError('Invalid input gradient')
                image.grad=gradient
                norm=torch.nn.utils.clip_grad_norm_([image],config.gradient_clip)
                optimizer.step()
                with torch.no_grad():image.copy_(project(image,clean,config.epsilon))
                return float(loss.detach()),float(norm)
            try:
                loss,norm=budget.perform('gradient_step',step)
            except BudgetExpired:
                # A complete backward/Adam operation may cross the deadline.
                # Restore image, moments and RNG so reported state and update
                # count cannot contain an uncredited late optimizer step.
                if previous_state is not None:
                    with torch.no_grad():image.copy_(previous_state[0])
                    optimizer.load_state_dict(previous_state[1])
                    image.grad=None
                rng.setstate(previous_rng)
                raise
            updates+=1
            prior_history_length=len(history)
            try:
                log(dict(kind='training',update=updates,seed=seed,pre_step_target_mse=loss,
                         gradient_norm=norm,elapsed_seconds=budget.elapsed))
                save_resume()
            except BudgetExpired:
                with torch.no_grad():image.copy_(previous_state[0])
                optimizer.load_state_dict(previous_state[1]);image.grad=None;rng.setstate(previous_rng)
                updates-=1;del history[prior_history_length:]
                raise
            if updates%config.selection_interval==0:selection(updates)
        else:
            reason='qualification_update_cap'
            if updates%config.selection_interval:selection(updates)
    except BudgetExpired:
        reason='time_budget_exhausted' if best_target is not None else 'insufficient_budget_for_initial_selection'
    elapsed=budget.elapsed
    accounting=copy.deepcopy(budget.compute_accounting)
    if accounting is not None:
        accounting['actual_reserved_gpu_hours']=elapsed*accounting['baseline_gpus']/3600
        accounting['actual_reference_equivalent_gpu_hours']=accounting['actual_reserved_gpu_hours']*accounting['baseline_per_gpu_speed_in_reference_units']
    return Result(best_target,best_ratio,updates,history,reason,elapsed,budget.seconds,
                  max(0,elapsed-budget.seconds),copy.deepcopy(optimizer.state_dict()),rng.getstate(),
                  image.detach().cpu().clone(),copy.deepcopy(budget.operations),accounting)


def paired_fitting_budget(ledger):
    """Match recorded fitting GPU-hours on two H200s, including preparation."""
    phases=[r for r in ledger['phases'] if r['phase'] in ('d0','training')]
    if {r['phase'] for r in phases}!={'d0','training'} or len(phases)!=2:
        raise ValueError('One successful reservation per fitting phase required; review repeats explicitly')
    hashes=[r['phase_cost_sha256'] for r in phases]
    if len(set(hashes))!=2 or any(r['cost']['exit_code']!=0 or r['cost']['booking_count']!=1 for r in phases):
        raise ValueError('Invalid or duplicate cost receipt')
    if any(len(r['cost']['devices'])!=(1 if r['phase']=='d0' else 2) for r in phases):
        raise ValueError('Reference topology must be one-device initialization, two-device fitting')
    for r in phases:
        cost=r['cost'];seconds=cost['elapsed_seconds_including_setup_logging_save'];hours=cost['reserved_gpu_hours']
        if not math.isfinite(seconds) or seconds<=0 or not math.isfinite(hours) or hours<=0:
            raise ValueError('Invalid per-phase timing')
        if not math.isclose(hours,seconds*len(cost['devices'])/3600,rel_tol=1e-5,abs_tol=1e-8):
            raise ValueError('GPU hours disagree with reserved device count and wall time')
    seconds=sum(r['cost']['elapsed_seconds_including_setup_logging_save'] for r in phases)
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Invalid duration')
    hours=sum(r['cost']['reserved_gpu_hours'] for r in phases)
    cap=gpu_hour_cap(hours,2)
    return dict(seconds=cap['wall_seconds'],reference_wall_seconds=seconds,reference_gpu_hours=hours,
                compute_accounting=cap,
                hardware_identity_requires_external_receipt=True,phase_receipt_hashes=hashes)
