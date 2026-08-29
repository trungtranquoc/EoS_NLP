import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    """
        A basic Attention block.
    """
    def __init__(self, d_model: int, d_k: int, d_v: int, etd: float = 1e-8):
        super(Attention, self).__init__()
        self.W_q = nn.Linear(d_model, d_k, bias=False)
        self.W_k = nn.Linear(d_model, d_k, bias=False)
        self.W_v = nn.Linear(d_model, d_v, bias=False)

        self.d_k = d_k  # Save for scaling the dot product

        # Initialize weights with normal distribution
        torch.nn.init.normal_(self.W_q.weight, mean=0.0, std=etd)
        torch.nn.init.normal_(self.W_k.weight, mean=0.0, std=etd)
        torch.nn.init.normal_(self.W_v.weight, mean=0.0, std=etd)

    def forward(self, Q, K, V, mask=None):
        Q = self.W_q(Q)  # (batch_size, seq_len, d_k)
        K = self.W_k(K)  # (batch_size, seq_len, d_k)
        V = self.W_v(V)  # (batch_size, seq_len, d_v)

        # Calculate attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask if provided (useful for preventing attention to certain parts like padding)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # Softmax is applied to obtain attention probabilities
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # Multiply by values to obtain the final output
        output = torch.matmul(attn_probs, V)

        return output
    
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # print("PositionalEncoding initialized with shape:", pe.shape)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # If x is in shape (batch_size, seq_length, d_model)
        if x.dim() == 2:
            x = x.unsqueeze(0)  # Add batch dimension if missing

        pos = self.pe[:x.size(1), :]
        pos = pos.unsqueeze(0)
        return x + pos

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
    