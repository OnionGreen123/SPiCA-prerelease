"""Native-score feedback for finite calibration, separate from convergence."""
from __future__ import annotations
import copy, math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FeedbackPolicy:
    warmup_updates: int = 12
    interval: int = 6
    growth: float = 1.25
    damping: float = .5
    minimum_factor: float = .25
    maximum_factor: float = 1.5
    gain_absolute: float = .01
    gain_relative: float = .05
    overshoot_absolute: float = .02
    overshoot_relative: float = .10

    def __post_init__(self):
        if type(self.warmup_updates) is not int or type(self.interval) is not int or self.warmup_updates < 0 or self.interval < 1:
            raise ValueError('Invalid feedback clock')
        scalars=[v for k,v in asdict(self).items() if k not in ('warmup_updates','interval')]
        if not all(math.isfinite(v) for v in scalars): raise ValueError('Nonfinite feedback setting')
        if not (0 < self.damping < 1 < self.growth and 0 < self.minimum_factor <= 1 <= self.maximum_factor):
            raise ValueError('Invalid feedback rate bounds')
        if min(self.gain_absolute,self.gain_relative,self.overshoot_absolute,self.overshoot_relative) < 0:
            raise ValueError('Negative feedback tolerance')

    def config(self): return asdict(self)


class NativeLossFeedbackRate:
    """Consume each existing post-update native score; change only NEXT LR.

    This is a heuristic for the truncated-gradient objective. It neither
    reverts a step nor resets optimizer memory, and never declares success,
    convergence or a plateau. Initialization is score update0.
    """
    def __init__(self, policy):
        self.policy=policy; self.factor=1.; self.losses=[]; self.bests=[]; self.events=[]

    def observe(self, update, loss):
        if type(update) is not int or update != len(self.losses):
            raise ValueError('Feedback history clock differs')
        loss=float(loss)
        if not math.isfinite(loss): raise ValueError('Nonfinite feedback loss')
        self.losses.append(loss)
        self.bests.append(min(loss,self.bests[-1]) if self.bests else loss)
        decision={'action':'hold','factor_before':self.factor,'factor_next':self.factor,
                  'decision_update':update,'applies_from_update':update+1}
        p=self.policy
        if update <= p.warmup_updates or (update-p.warmup_updates)%p.interval:
            return decision
        window_best=self.bests[update-p.interval]
        gain=window_best-self.bests[-1]
        threshold=max(p.gain_absolute,p.gain_relative*abs(window_best))
        tolerance=max(p.overshoot_absolute,p.overshoot_relative*abs(self.bests[-1]))
        overshoot=loss-self.bests[-1]
        if overshoot > tolerance:
            self.factor=max(p.minimum_factor,self.factor*p.damping)
            decision['action']='damp' if self.factor < decision['factor_before'] else 'hold_at_floor'
        elif gain >= threshold:
            self.factor=min(p.maximum_factor,self.factor*p.growth)
            decision['action']='grow' if self.factor > decision['factor_before'] else 'hold_at_ceiling'
        decision.update(factor_next=self.factor,window_best_gain=gain,
                        gain_threshold=threshold,overshoot=overshoot,overshoot_tolerance=tolerance)
        self.events.append(copy.deepcopy(decision))
        return decision

    def state_dict(self):
        return {'policy':self.policy.config(),'factor':self.factor,
                'losses':list(self.losses),'bests':list(self.bests),'events':copy.deepcopy(self.events)}

    @classmethod
    def from_state(cls, state, policy, update, history):
        if state is None or state.get('policy') != policy.config():
            raise ValueError('Feedback policy changed or state missing')
        if state.get('losses') != [float(row['loss']) for row in history] or len(history)!=update+1:
            raise ValueError('Feedback score history differs')
        restored=cls(policy)
        for i,loss in enumerate(state['losses']): restored.observe(i,loss)
        if restored.state_dict()!=state: raise ValueError('Feedback state is inconsistent')
        return restored
