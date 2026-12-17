import torch

def scalar_neuron_module(
    inputs: torch.Tensor,
    weights: torch.Tensor,
    bias: torch.Tensor,
    nonlinear: bool,
) -> torch.Tensor:
    """
    Returns a scalar tensor preserving the input dtype and device.
    """
    preactivation = bias + torch.sum(inputs * weights)
    return torch.tanh(preactivation) if nonlinear else preactivation