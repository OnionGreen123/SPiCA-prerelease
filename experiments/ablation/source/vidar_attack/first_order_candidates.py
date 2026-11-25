"""Input optimizers; no parameter decay or changes to the model gradient."""
import torch


class Lion(torch.optim.Optimizer):
    """Google Lion update, with weight decay deliberately fixed to zero."""
    def __init__(self, params, lr, betas=(.9, .99)):
        if lr <= 0 or any(not 0 <= b < 1 for b in betas):
            raise ValueError('Invalid Lion hyperparameters')
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=0.))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad(): loss = closure()
        for group in self.param_groups:
            b1, b2 = group['betas']
            for p in group['params']:
                if p.grad is None: continue
                state = self.state[p]
                if not state:
                    state.update(step=0, exp_avg=torch.zeros_like(p))
                momentum = state['exp_avg']
                direction = momentum.mul(b1).add(p.grad, alpha=1-b1).sign()
                p.add_(direction, alpha=-group['lr'])
                momentum.mul_(b2).add_(p.grad, alpha=1-b2)
                state['step'] += 1
        return loss


class NormalizedMomentumPGD(torch.optim.Optimizer):
    """Global L2-normalized gradient EMA and unit-L2 descent direction.

    The caller projects RGB into [0,1]. This is neither coordinate sign PGD
    nor ordinary momentum SGD. LR is an unprojected global L2 step length.
    """
    def __init__(self, params, lr, momentum=.9):
        if lr <= 0 or not 0 <= momentum < 1:
            raise ValueError('Invalid momentum PGD hyperparameters')
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=0.))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad(): loss = closure()
        for group in self.param_groups:
            mu = group['momentum']
            for p in group['params']:
                if p.grad is None: continue
                state = self.state[p]
                if not state:
                    state.update(step=0, momentum_buffer=torch.zeros_like(p))
                g = p.grad / p.grad.norm().clamp_min(1e-20)
                m = state['momentum_buffer']
                m.mul_(mu).add_(g, alpha=1-mu)
                p.add_(m / m.norm().clamp_min(1e-20), alpha=-group['lr'])
                state['step'] += 1
        return loss
