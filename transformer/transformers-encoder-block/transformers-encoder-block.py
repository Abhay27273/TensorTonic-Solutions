import torch


def layer_norm(x: torch.Tensor, gamma: torch.Tensor,
               beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:

    mean = torch.mean(x, dim=-1, keepdim=True)

    variance = torch.var(
        x, dim=-1, unbiased=False, keepdim=True
    )

    normalized = (x - mean) / torch.sqrt(variance + eps)

    return (normalized * gamma + beta).to(x.dtype)


def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor,
                         W_v: torch.Tensor, W_o: torch.Tensor,
                         num_heads: int) -> torch.Tensor:

    # Project Q, K and V
    q_project = Q @ W_q
    k_project = K @ W_k
    v_project = V @ W_v

    batch, seq_len, d_model = Q.shape

    assert d_model % num_heads == 0

    d_k = d_model // num_heads

    # Split into multiple heads
    q = q_project.reshape(
        batch, seq_len, num_heads, d_k
    ).transpose(1, 2)

    k = k_project.reshape(
        batch, seq_len, num_heads, d_k
    ).transpose(1, 2)

    v = v_project.reshape(
        batch, seq_len, num_heads, d_k
    ).transpose(1, 2)

    # Scaled dot-product attention
    scores = torch.matmul(
        q, k.transpose(-2, -1)
    ) / (d_k ** 0.5)

    # Softmax over key positions
    attention_weights = torch.softmax(scores, dim=-1)

    # Weighted sum of values
    heads = attention_weights @ v

    # Concatenate heads
    concat = heads.transpose(1, 2).reshape(
        batch, seq_len, d_model
    )

    # Output projection
    mha = concat @ W_o

    return mha.to(Q.dtype)


def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:

    hidden = x @ W1 + b1

    hidden = torch.relu(hidden)

    output = hidden @ W2 + b2

    return output.to(x.dtype)


def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor,
                   W_v: torch.Tensor, W_o: torch.Tensor,
                   W1: torch.Tensor, b1: torch.Tensor,
                   W2: torch.Tensor, b2: torch.Tensor,
                   gamma1: torch.Tensor, beta1: torch.Tensor,
                   gamma2: torch.Tensor, beta2: torch.Tensor,
                   num_heads: int) -> torch.Tensor:

    # 1. Multi-Head Self-Attention
    attention_output = multi_head_attention(
        x, x, x, W_q, W_k, W_v, W_o, num_heads
    )

    # 2. Residual connection + LayerNorm
    x = layer_norm(x + attention_output, gamma1, beta1)

    # 3. Feed-Forward Network
    ffn_output = feed_forward(x, W1, b1, W2, b2)

    # 4. Residual connection + LayerNorm
    x = layer_norm(x + ffn_output, gamma2, beta2)

    return x