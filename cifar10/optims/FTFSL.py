import torch
from torch.optim import Optimizer


def safe_invert(x, eps=1e-4):
    return torch.where(x <= eps, torch.zeros_like(x), 1.0 / x)

class FTFSL(Optimizer):

    def __init__(self, params, lr=1e-2, epsilon=1e-2, device=None, *, initial_accumulator_value=None):
        if initial_accumulator_value is not None:
            epsilon = initial_accumulator_value
        super().__init__(params, dict(lr=lr, epsilon=epsilon, grad_weight=1.0))
        if any(group["epsilon"] < 0 for group in self.param_groups):
            raise ValueError("epsilon must be nonnegative")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                if 'step' not in state:
                    state['step'] = 0
                    state['r'] = 0
                    state['past_gradient'] = grad.new_zeros(grad.numel())
                    state['init_parameter'] = p.clone()
                    state['alpha'] = grad.new_tensor(float(group["epsilon"]))
                    state['tau'] = int(min(max(5, grad.numel() * 0.1), 50))
                    state['V'] = grad.new_zeros(grad.numel(), 2 * state['tau'])
                    state['M'] = grad.new_zeros(2 * state['tau'], 2 * state['tau'])

                state['step'] += 1
                state['r'] += 1

                grad_input = grad.ravel() * group["grad_weight"]
                state['past_gradient'] += grad_input
                temp = grad_input - state['V'] @ (state['V'].t() @ grad_input)
                if grad_input.numel() <= 2 * state['tau']:
                    temp = temp - state['V'] @ (state['V'].t() @ temp)
                temp_norm = torch.linalg.vector_norm(temp)
                temp = temp * safe_invert(temp_norm)
                state['V'][:, state['r'] - 1] = temp
                V_t = state['V'].clone()
                projected_grad = V_t.t() @ grad_input
                state['M'] = state['M'] + torch.outer(projected_grad, projected_grad)

                U, s, Ut = torch.linalg.svd(state['M'], full_matrices=False)
                delta = torch.sqrt(state['alpha']).clone()
                sigma = torch.sqrt(s)

                past_gradient = state['past_gradient']
                projected = Ut @ V_t.t() @ past_gradient
                if group["epsilon"] == 0 and delta == 0:
                    temp = V_t @ U @ (safe_invert(sigma) * projected)
                else:
                    scale = safe_invert(delta + sigma) * sigma
                    temp = (1 / delta) * (past_gradient - V_t @ U @ (scale * projected))
                p.copy_(state['init_parameter'] - group["lr"] * temp.view_as(p))

                if state['r'] == 2 * state['tau']:
                    cutoff = s[state['tau'] - 1]
                    state['M'] = torch.diag(torch.clamp(s - cutoff, min=0))
                    state['V'] = state['V'] @ U
                    state['r'] = state['tau'] - 1
                    state['V'][:, state['r']:] = 0
                    state['alpha'] += cutoff
        return loss
