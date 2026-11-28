import torch
import torch.nn as nn
import math
import numpy as np

class Attention(nn.Module):
    """
        A basic Attention block.
    """
    def __init__(self, d_model: int):
        super(Attention, self).__init__()
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)

        self.d_model = d_model  # Save for scaling the dot product

    def forward(self, x, mask=None):
        output, _ = self.forward_with_attention(x, mask)
        return output

    def forward_with_attention(self, x, mask=None):
        Q = self.W_q(x)  # (batch_size, seq_len, d_k)
        K = self.W_k(x)  # (batch_size, seq_len, d_k)

        # Calculate attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_model)

        # Apply mask if provided (useful for preventing attention to certain parts like padding)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, -1e9)
        
        # Softmax is applied to obtain attention probabilities
        attn_probs = torch.softmax(attn_scores, dim=-1)
        return torch.matmul(attn_probs, x), attn_probs
    
class OneFFNTransformer(nn.Module):
    """
        Forward mechanism: Embedding -> Attention -> Projection: f(x) = W_proj * Attention(Embedding(x)) = W_proj * W_v * Attention(Embedding(x))
    """
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        
        # 1. Fixed O(1) Layers (Standard normal init N(0, 1.0))
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.projection = nn.Linear(embedding_dim, vocab_size, bias=False)

        # 2. Trainable Small-Init Internal Layers (Unbiased)
        self.attention = Attention(embedding_dim)

        # Initialize ONLY trainable internal weights with std = embedding_dim ** -0.85
        small_std = 1 / embedding_dim
        trainable_weights = [
            self.embedding.weight, self.attention.W_q.weight,
            self.attention.W_k.weight, self.projection.weight
        ]

        for weight in trainable_weights:
            nn.init.normal_(weight, mean=0.0, std=small_std)

        self.network = nn.Sequential(
            self.embedding, self.attention, self.projection
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.network(x)
        logits = x[:, -1, :]  # Extract 10th token predictions
        return logits

    def forward_with_attention(self, x: torch.Tensor):
        embedded = self.embedding(x)
        attended, attention_probs = self.attention.forward_with_attention(embedded)
        logits = self.projection(attended)[:, -1, :]
        return logits, attention_probs