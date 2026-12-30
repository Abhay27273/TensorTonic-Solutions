import torch
import torch.nn.functional as F

def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    # 1. Flatten (B, T, V) -> (N, V) and (B, T) -> (N,)
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)

    # 2. Filter out padding positions
    valid = flat_targets != -1
    valid_logits = flat_logits[valid]
    valid_targets = flat_targets[valid]

    # 3. Stable log-softmax and negative log-likelihood
    log_probs = F.log_softmax(valid_logits, dim=-1)
    target_log_probs = log_probs.gather(dim=-1, index=valid_targets.unsqueeze(-1)).squeeze(-1)

    return (-target_log_probs).mean().item()