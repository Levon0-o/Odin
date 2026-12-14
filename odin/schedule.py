import math


def cosine_learning_rate(
    step,
    base_learning_rate,
    min_learning_rate,
    warmup_steps,
    decay_steps,
):
    """Linear warmup followed by cosine decay to a fixed minimum learning rate."""
    if step < 0:
        raise ValueError("step cannot be negative.")
    if base_learning_rate <= 0:
        raise ValueError("base_learning_rate must be positive.")
    if min_learning_rate < 0 or min_learning_rate > base_learning_rate:
        raise ValueError("min_learning_rate must be between zero and base_learning_rate.")
    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")
    if decay_steps < 1:
        raise ValueError("decay_steps must be positive.")
    if warmup_steps >= decay_steps:
        raise ValueError("warmup_steps must be smaller than decay_steps.")

    if warmup_steps and step <= warmup_steps:
        return base_learning_rate * step / warmup_steps

    if step >= decay_steps:
        return min_learning_rate

    decay_span = decay_steps - warmup_steps
    progress = (step - warmup_steps) / decay_span
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_learning_rate + (
        base_learning_rate - min_learning_rate
    ) * cosine_factor
