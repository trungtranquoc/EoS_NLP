import torch
import torch.nn as nn
import math
import numpy as np

class Attention(nn.Module):
    """
        A basic Attention block.
    """
    def __init__(self, d_model: int, d_k: int, d_v: int):
        super(Attention, self).__init__()
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_v, bias=False)

        self.d_k = d_k  # Save for scaling the dot product
        # self.rope = RotaryPositionalEmbedding(d_k)

    def forward(self, x, mask=None):
        Q = self.W_q(x)  # (batch_size, seq_len, d_k)
        K = self.W_k(x)  # (batch_size, seq_len, d_k)
        V = self.W_v(x)  # (batch_size, seq_len, d_v)

        # Q = self.rope(Q)
        # K = self.rope(K)

        # Calculate attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask if provided (useful for preventing attention to certain parts like padding)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask, -1e9)
        
        # Softmax is applied to obtain attention probabilities
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # Multiply by values to obtain the final output
        output = torch.matmul(attn_probs, V)

        return output


class OneLayerTransformer(nn.Module):
    def __init__(
        self, vocab_size: int, embedding_dim: int, d_k: int, d_v: int, d_fc: int, use_activation: bool = True
    ):
        super().__init__()
        
        # 1. Fixed O(1) Layers (Standard normal init N(0, 1.0))
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.projection = nn.Linear(embedding_dim, vocab_size, bias=False)

        # nn.init.normal_(self.embedding.weight, mean=0.0, std=1.0)
        # nn.init.normal_(self.projection.weight, mean=0.0, std=1.0)

        # Freeze embedding and projection
        self.embedding.weight.requires_grad = False
        self.projection.weight.requires_grad = False

        # 2. Trainable Small-Init Internal Layers (Unbiased)
        self.attention = Attention(embedding_dim, d_k, d_v)
        self.fc1 = nn.Linear(d_v, d_fc, bias=False)
        self.activation = nn.Tanh() if use_activation else nn.Identity()
        self.fc2 = nn.Linear(d_fc, embedding_dim, bias=False)

        # Initialize ONLY trainable internal weights with std = embedding_dim ** -0.85
        small_std = embedding_dim ** -0.85
        trainable_weights = [
            self.attention.W_q.weight,
            self.attention.W_k.weight,
            self.attention.W_v.weight,
            self.fc1.weight,
            self.fc2.weight,
            self.embedding.weight,
            self.projection.weight
        ]

        for weight in trainable_weights:
            nn.init.normal_(weight, mean=0.0, std=small_std)

        self.network = nn.Sequential(
            self.embedding,
            self.attention,
            self.fc1,
            self.activation,
            self.fc2,
            self.projection
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.network(x)
        logits = x[:, -1, :]  # Extract 10th token predictions
        return logits
    
    
class OneFFNTransformer(nn.Module):
    """
        Forward mechanism: Embedding -> Attention -> Projection: f(x) = W_proj * Attention(Embedding(x)) = W_proj * W_v * Attention(Embedding(x))
    """
    def __init__(
        self, vocab_size: int, embedding_dim: int, d_k: int, d_v: int
    ):
        super().__init__()
        
        # 1. Fixed O(1) Layers (Standard normal init N(0, 1.0))
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.projection = nn.Linear(embedding_dim, vocab_size, bias=False)

        # 2. Trainable Small-Init Internal Layers (Unbiased)
        self.attention = Attention(embedding_dim, d_k, d_v)

        # Initialize ONLY trainable internal weights with std = embedding_dim ** -0.85
        small_std = embedding_dim ** -0.85
        trainable_weights = [
            self.embedding.weight,
            self.attention.W_q.weight,
            self.attention.W_k.weight,
            self.attention.W_v.weight,
            self.projection.weight
        ]

        for weight in trainable_weights:
            nn.init.normal_(weight, mean=0.0, std=small_std)

        self.network = nn.Sequential(
            self.embedding,
            self.attention,
            self.projection
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.network(x)
        logits = x[:, -1, :]  # Extract 10th token predictions
        return logits