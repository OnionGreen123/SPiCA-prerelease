"""User-registered absolute best-loss stopping; never an attack-success test."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class LossGateRule:
    accept_below: float
    relaxed_below: float
    minimum_gain: float
    window: int = 30

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in
                    (self.accept_below, self.relaxed_below, self.minimum_gain))
                or not 0 < self.accept_below < self.relaxed_below
                or self.minimum_gain < 0 or self.window < 1):
            raise ValueError('Invalid absolute loss stopping rule')


class AbsoluteBestLossGate:
    def __init__(self, rule):
        self.rule = rule
        self.losses = []
        self.bests = []

    def observe(self, update, loss):
        if type(update) is not int or update != len(self.losses):
            raise ValueError('Loss-gate history must contain every update starting at zero')
        if not math.isfinite(loss) or loss < 0:
            raise ValueError('Invalid native loss')
        self.losses.append(float(loss))
        best = min(loss, self.bests[-1]) if self.bests else loss
        self.bests.append(float(best))
        gain = self.bests[update-self.rule.window]-best if update >= self.rule.window else None
        action, proceed = 'continue', False
        if best < self.rule.accept_below:
            action, proceed = 'loss_threshold_accepted', True
        elif gain is not None and gain <= self.rule.minimum_gain:
            proceed = best < self.rule.relaxed_below
            action = 'low_gain_relaxed_accepted' if proceed else 'low_gain_failure'
        return {'action': action, 'stop': action != 'continue', 'proceed': proceed,
                'converged': False, 'best_loss': best, 'current_loss': float(loss),
                'absolute_best_gain_last_window': gain, 'update': update,
                'rule': asdict(self.rule), 'behavioral_success_claimed': False}

    def state(self):
        return {'rule': asdict(self.rule), 'losses': list(self.losses), 'bests': list(self.bests)}

    @classmethod
    def from_state(cls, state):
        result = cls(LossGateRule(**state['rule']))
        for update, loss in enumerate(state['losses']):
            result.observe(update, loss)
        if result.bests != state['bests']:
            raise ValueError('Saved loss-gate running best differs')
        return result
