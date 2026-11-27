import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



class RotaryPositionalEmbedding(nn.Module):
    """
    Rotates adjacent pairs of query/key features by sequence position.
    """
    def __init__(self, d_model: int, max_len: int = 5000, base: float = 10000.0):
        super(RotaryPositionalEmbedding, self).__init__()
        if d_model % 2 != 0:
            raise ValueError("RoPE requires an even d_model/d_k dimension")

        inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        angles = position * inv_freq.unsqueeze(0)

        self.register_buffer("cos_cached", torch.cos(angles).unsqueeze(0))
        self.register_buffer("sin_cached", torch.sin(angles).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if x.size(-1) != self.cos_cached.size(-1) * 2:
            raise ValueError(
                f"Expected last dimension {self.cos_cached.size(-1) * 2}, got {x.size(-1)}"
            )

        seq_len = x.size(1)
        if seq_len > self.cos_cached.size(1):
            raise ValueError(
                f"Sequence length {seq_len} exceeds RoPE max_len {self.cos_cached.size(1)}"
            )

        cos = self.cos_cached[:, :seq_len, :].to(dtype=x.dtype)
        sin = self.sin_cached[:, :seq_len, :].to(dtype=x.dtype)

        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        return torch.stack(
            (x_even * cos - x_odd * sin, x_even * sin + x_odd * cos),
            dim=-1,
        ).flatten(-2)

class PoswiseFeedForwardNet(nn.Module):
    """
        A two-layer feed-forward network with one hidden layer, ReLU activation and and output layer for binary classification.
    """
    def __init__(self, d_in: int, d_ff: int, etd: float = 1e-8):
        super(PoswiseFeedForwardNet, self).__init__()
        self.ffn_1 = nn.Linear(d_in, d_ff, bias=False)
        self.ffn_2 = nn.Linear(d_ff, d_in, bias=False)
        self.act_fn = nn.Tanh()
        self.layer_norm = nn.LayerNorm(d_in)

        torch.nn.init.normal_(self.ffn_1.weight, mean=0.0, std=etd)
        torch.nn.init.normal_(self.ffn_2.weight, mean=0.0, std=etd)

    def forward(self, hidden_state):                                        
        residual = hidden_state
        output = self.ffn_2(self.act_fn(self.ffn_1(hidden_state)))
        return self.layer_norm(output + residual) # [batch_size, seq_len, d_model]