import torch

from .ADA_FFD_M import ADA_FFD_M


class ADA_FFD_P(ADA_FFD_M):
    def _update_terms(self, p, state, grad_input):
        if "past_gradient" not in state:
            state["init_parameter"] = p.detach().clone()
            state["past_gradient"] = torch.zeros_like(grad_input)
        state["past_gradient"].add_(grad_input)
        return state["init_parameter"], state["past_gradient"]
