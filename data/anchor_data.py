import random
import torch
from torch.utils.data import TensorDataset

def generate_anchor_dataset(num_samples: int, seq_length: int=10, num_anchors: int=5, vocabulary_size: int=100, seed=None) -> TensorDataset:
    assert num_anchors <= vocabulary_size, "Number of anchors must be less than or equal to the vocabulary size."

    if seed is not None:
        # Set random seed to ensure sequences are reproducible
        random.seed(seed)

    anchors = list(range(1, num_anchors+1)) # Tokens 1 through num_anchors
    noise_vocab = list(range(num_anchors+1, vocabulary_size+1)) # Tokens num_anchors+1 through vocabulary_size

    sequences = []
    labels = []

    for _ in range(num_samples):
        seq = [0] * seq_length

        # 1. Choose anchor token and its valid position (0 to seq_length - 2)
        anchor = random.choice(anchors)
        anchor_idx = random.randint(0, seq_length - 2)

        # 2. Choose key token
        key_token = random.choice(noise_vocab)

        # 3. Place anchor and key in the sequence
        seq[anchor_idx] = anchor
        seq[anchor_idx + 1] = key_token

        # 4. Fill the remaining slots with random noise tokens
        for i in range(seq_length):
            if i != anchor_idx and i != (anchor_idx + 1):
                seq[i] = random.choice(noise_vocab)

        # 5. Calculate target label: Key + (Anchor % 2)
        target = key_token + (anchor % 2)

        sequences.append(seq)
        labels.append(target)

    sequences = torch.tensor(sequences, dtype=torch.int64)
    labels = torch.tensor(labels, dtype=torch.int64)

    return TensorDataset(sequences, labels)