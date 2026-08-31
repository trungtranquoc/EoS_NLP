import torch
import torch.nn as nn
import numpy as np
from attention_layer import Attention, PoswiseFeedForwardNet, PositionalEncoding


# Embedding classes
class PatchEmbedding(nn.Module):
    """
    Converts 2D images [B, C, H, W] into a sequence of patch embeddings [B, num_patches, d_model].
    For CIFAR-10 (32x32 image) with patch_size=4:
    num_patches = (32/4) * (32/4) = 8 * 8 = 64 patches.
    """
    def __init__(self, in_channels: int = 3, patch_size: int = 4, d_model: int = 128):
        super(PatchEmbedding, self).__init__()
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W] -> [B, d_model, H/P, W/P]
        x = self.proj(x)
        # Flatten spatial dimensions: [B, d_model, num_patches] -> [B, num_patches, d_model]
        return x.flatten(2).transpose(1, 2)


class ImageClassificationTransformer(nn.Module):
    """
    Vision Transformer adapted for CIFAR-10 multi-class classification (10 classes).
    """
    def __init__(self, in_channels: int = 3, img_size: int = 32, patch_size: int = 4, 
                 d_model: int = 128, d_k: int = 128, d_v: int = 128, d_ff: int = 256, 
                 num_classes: int = 10):
        super(ImageClassificationTransformer, self).__init__()
        
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbedding(in_channels, patch_size, d_model)
        
        # Learnable [CLS] token prepended to the patch sequence
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        
        # Positional Encoding for (1 + num_patches) sequence length
        self.positional_encoding = PositionalEncoding(d_model, max_len=num_patches + 1)
        self.attention_layer = Attention(d_model, d_k, d_v)
        
        self.feed_forward_layer = PoswiseFeedForwardNet(d_v, d_ff)
        
        # Final classification head projecting to 10 class logits
        self.projection_layer = nn.Linear(d_v, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch_Size, 3, 32, 32]
        B = x.shape[0]

        # 1. Project image patches: [B, num_patches, d_model]
        x = self.patch_embed(x)

        # 2. Prepend [CLS] token: [B, 1 + num_patches, d_model]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 3. Add positional encoding
        x = self.positional_encoding(x)
        
        # 4. Transformer blocks
        x = self.attention_layer(x, x, x)
        x = self.feed_forward_layer(x)
        
        # 5. Extract output representation of [CLS] token: [B, d_v]
        cls_output = x[:, 0]
        
        # 6. Multi-class classification logits: [B, 10]
        logits = self.projection_layer(cls_output)
        return logits