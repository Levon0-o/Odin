import torch


def build_adamw_optimizer(model, learning_rate, weight_decay):
    """Create AdamW groups that decay matrices but not 1-D scale/bias parameters."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")

    decay_parameters = []
    no_decay_parameters = []
    for _, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim >= 2:
            decay_parameters.append(parameter)
        else:
            no_decay_parameters.append(parameter)

    if not decay_parameters and not no_decay_parameters:
        raise ValueError("Model has no trainable parameters.")

    parameter_groups = []
    if decay_parameters:
        parameter_groups.append({
            "params": decay_parameters,
            "weight_decay": weight_decay,
        })
    if no_decay_parameters:
        parameter_groups.append({
            "params": no_decay_parameters,
            "weight_decay": 0.0,
        })

    return torch.optim.AdamW(parameter_groups, lr=learning_rate)
