import random
import torch
import numpy as np
from torch.utils.data import TensorDataset

ANCHORS = [1, 2, 3, 4]
KEYS = list(range(5, 101))                  # 96 keys: 5 to 100
FILLERS = [i for i in range(201) if i not in ANCHORS]  # V \ A (non-anchor vocabulary)

def _sample_anchor_data_one(seq_len: int, synonym: int, anchors: list = ANCHORS, keys: list = KEYS, fillers: list = FILLERS):
    num_fillers = seq_len - 2  # 8 filler tokens
    
    # 1. Sample 1 scalar anchor and 1 scalar key
    anchor = int(np.random.choice(anchors))
    key = int(np.random.choice(keys))
    
    # 2. Sample 8 non-anchor filler tokens
    context = list(np.random.choice(fillers, size=num_fillers, replace=True))
    
    # 3. Choose anchor position i in {0, ..., seq_len - 2}
    anchor_pos = int(np.random.randint(0, seq_len - 1))
    
    # 4. Construct sequence: [fillers... anchor, key ...fillers]
    sequence = context[:anchor_pos] + [anchor, key] + context[anchor_pos:]
    
    # 5. Compute scalar target label: key + (anchor % synonym)
    label = key + (anchor % synonym if synonym > 0 else 0)
    
    return np.array(sequence, dtype=np.int64), int(label)

def sample_anchor_data(num_samples: int, seq_len: int = 10, synonym: int = 2, seed: int = 42):
    np.random.seed(seed)
    sequences = []
    labels = []
    
    for _ in range(num_samples):
        seq, label = _sample_anchor_data_one(seq_len=seq_len, synonym=synonym)
        sequences.append(seq)
        labels.append(label)
        
    # Return (400000, 10) sequences and (400000,) 1D scalar labels
    return np.array(sequences, dtype=np.int64), np.array(labels, dtype=np.int64)