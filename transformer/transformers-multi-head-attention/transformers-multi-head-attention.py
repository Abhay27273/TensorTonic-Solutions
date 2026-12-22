import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    Q_project = Q@W_q
    k_project = K@W_k
    v_project = V@W_v

    batch, seq_len , d_model = Q.shape
    d_k = d_model//num_heads

    q = Q_project.reshape(batch, seq_len, num_heads, d_k).transpose(1,2)
    k = k_project.reshape(batch, seq_len, num_heads, d_k).transpose(1,2)
    v = v_project.reshape(batch, seq_len, num_heads, d_k).transpose(1,2)

    scores = (q@k.transpose(-2,-1))/(d_k**0.5)
    attention_weights = torch.softmax(scores, dim =-1)
    heads = attention_weights@v

    concat = heads.transpose(1,2).reshape(batch, seq_len,d_model)
    return concat @ W_o

    
    
