import torch
from torch.optim import Optimizer


def safe_invert(x, eps=1e-4):
    return torch.where(x <= eps, torch.zeros_like(x), x.reciprocal())


class S_ADA(Optimizer):
    def __init__(self, params, lr=1e-2, epsilon=1e-4):
        super().__init__(params, dict(lr=lr, epsilon=epsilon, grad_weight=1.0))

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
                g = p.grad.flatten() * group["grad_weight"]
                state = self.state[p]
                if not state:
                    tau = min(g.numel(), max(5, min(g.numel() // 10, 100)))
                    state["B"] = g.new_zeros(tau, g.numel())
                    state["alpha"] = g.new_tensor(float(group["epsilon"]))

                sketch = state["B"]
                sketch[-1].copy_(g)
                _, s, vt = torch.linalg.svd(sketch, full_matrices=False)
                s = torch.where(s < 1e-4, torch.zeros_like(s), s)
                cutoff = s[-1]
                sigma = ((s - cutoff) * (s + cutoff)).clamp_min(0).sqrt()

                torch.mul(vt, sigma.unsqueeze(1), out=sketch)
                state["alpha"].add_(cutoff.square())

                delta = state["alpha"].sqrt()
                projected = vt @ g
                if group["epsilon"] == 0 and delta == 0:
                    update = vt.t() @ (safe_invert(sigma) * projected)
                else:
                    scale = sigma * safe_invert(delta + sigma)
                    update = safe_invert(delta) * (g - vt.t() @ (scale * projected))
                p.add_(update.view_as(p), alpha=-group["lr"])
        return loss
