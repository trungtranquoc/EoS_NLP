import torch
import torch.nn as nn
import numpy as np
from attention_layer import Attention, PoswiseFeedForwardNet, PositionalEncoding

# Masking attention
def get_attn_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor):
    '''
        seq_q: [batch_size, seq_len]
        seq_k: [batch_size, seq_len]
        seq_len could be src_len or it could be tgt_len
        seq_len in seq_q and seq_len in seq_k maybe not equal
    '''
    batch_size, len_q = seq_q.size()
    batch_size, len_k = seq_k.size()
    # eq(zero) is PAD token
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # [batch_size, 1, len_k], True is masked
    return pad_attn_mask.expand(batch_size, len_q, len_k)  # [batch_size, len_q, len_k]

def get_attn_subsequence_mask(seq: torch.Tensor):
    '''
        seq: [batch_size, tgt_len]
    '''
    attn_shape = [seq.size(0), seq.size(1), seq.size(1)]
    subsequence_mask = np.triu(np.ones(attn_shape), k=1) # Upper triangular matrix
    subsequence_mask = torch.from_numpy(subsequence_mask).byte()
    subsequence_mask = subsequence_mask
    return subsequence_mask # [batch_size, tgt_len, tgt_len]

def attn_mask(X_input: torch.Tensor):
    '''
        X_input: [batch_size, tgt_len]
    '''
    dec_self_attn_pad_mask = get_attn_pad_mask(X_input, X_input).to(X_input.device) # [batch_size, tgt_len, d_model] --> Remove padding tokens from attention
    dec_self_attn_subsequence_mask = get_attn_subsequence_mask(X_input).to(X_input.device) # [batch_size, tgt_len, d_model] --> 
    dec_self_attn_mask = torch.gt((dec_self_attn_pad_mask + dec_self_attn_subsequence_mask), 0) # [batch_size, tgt_len, d_model] 

    return dec_self_attn_mask       # Mask in shape [batch_size, tgt_len, d_model]



class TokenPredictionModel(nn.Module):
    """
        A simple Transformer model for binary classification tasks. Parameters:
        - d_model: Dimension of the input of model.
    """
    def __init__(self, d_model: int, vocab_size: int, max_seq_len: int,
                 d_k: int, d_v: int, d_ff: int, etd: float = 1e-8):
        super(TokenPredictionModel, self).__init__()
        self.attention_layer = Attention(d_model, d_k, d_v, etd)
        self.feed_forward_layer = PoswiseFeedForwardNet(d_v, d_ff, etd)
        self.projection_layer = nn.Linear(d_v, vocab_size, bias=False)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len)

        self.input_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.input_embedding.weight.requires_grad = False  # Freeze the embedding layer

    def forward(self, src: torch.Tensor):
        x = self.input_embedding(src)
        mask = attn_mask(src)
        x = self.positional_encoding(x)

        x = self.attention_layer(x, x, x, mask)
        x = self.feed_forward_layer(x)
        x = x[:, -1, :]  # Take the last token's representation for classification

        x = self.projection_layer(x)
        return x