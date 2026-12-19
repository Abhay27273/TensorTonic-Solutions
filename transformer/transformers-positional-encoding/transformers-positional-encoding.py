import math
import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape
    (seq_length, d_model) and dtype float32 or float64.
    """
    # Initialize the output matrix of shape (seq_length, d_model)
    pe = torch.zeros(seq_length, d_model, dtype=torch.float32)

    # Column vector of positions: shape (seq_length, 1)
    position = torch.arange(0, seq_length, dtype=torch.float32).unsqueeze(1)

    # Inverse frequencies: 10000^(-2i / d_model) computed in log-space for numerical stability
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )

    # Broadcast multiply to get angles in radians: shape (seq_length, d_model // 2)
    angles = position * div_term

    # Apply sine to even indices and cosine to odd indices
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)

    return pe