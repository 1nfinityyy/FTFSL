import torch
from torch.optim import Optimizer


class FTSLShampoo(Optimizer):
    def __init__(self, params, lr=1e-1, tau=100, epsilon=0.1):
        super().__init__(params, dict(lr=lr, tau=tau, epsilon=epsilon, grad_weight=1.0))

    @staticmethod
    def update_preconditioner(state, dim_id, gradient, order):
        sketch = state[f"sketchy_{dim_id}"]
        tau = sketch.size(1)
        matrix = torch.cat((sketch, gradient), dim=1)
        U, S, _ = torch.linalg.svd(matrix, full_matrices=False)
        U, S = U[:, :tau], S[:tau]
        cutoff = S[-1]
        weights = ((S - cutoff) * (S + cutoff)).clamp_min(0)
        sketch.copy_(U * weights.sqrt())
        rho = state[f"rho_{dim_id}"]
        rho.add_(torch.where(cutoff > 1e-4, cutoff.square(), 0.0))

        exponent = 1 / (2 * order)
        delta = rho.pow(exponent)
        sigma = weights.pow(exponent)

        positive = delta > 0
        divisor = torch.where(positive, delta, 1.0)
        inverse = torch.where(sigma > 1e-4, sigma.reciprocal(), 0.0)
        factors = torch.where(positive, -sigma / (divisor + sigma), inverse)
        result = (U * factors) @ U.t()
        result.diagonal().add_(positive.to(result.dtype))
        state[f"inv_precond_{dim_id}"] = result / divisor
        return state[f"inv_precond_{dim_id}"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad * group["grad_weight"]
                state = self.state[p]
                if not state:
                    state["grad"] = torch.zeros_like(grad)
                    state["init_parameter"] = p.clone()
                    for dim_id, dim in enumerate(grad.size()):
                        tau = min(group["tau"], max(int(dim * 0.1), 1))
                        state[f"sketchy_{dim_id}"] = grad.new_zeros(dim, tau)
                        state[f"rho_{dim_id}"] = grad.new_tensor(float(group["epsilon"]))

                state["grad"] += grad
                update = state["grad"]
                for dim_id, dim in enumerate(grad.size()):
                    unfolded = grad.movedim(dim_id, 0).reshape(dim, -1)
                    inv = self.update_preconditioner(state, dim_id, unfolded, grad.ndim)
                    mode = update.movedim(dim_id, 0)
                    update = (inv @ mode.reshape(dim, -1)).view_as(mode).movedim(0, dim_id)

                p.copy_(state["init_parameter"]).add_(update, alpha=-group["lr"])
        return loss
