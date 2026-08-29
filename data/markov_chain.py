import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Union

class MarkovChainDataset(Dataset):
    """
    Synthetic Markov Chain Dataset generator matching the author's official codebase
    for 'Focus and Dilution: The Multi-stage Learning Process of Attention'.
    
    Constructs stationary distribution pi and transition matrix P:
        P = (1 - beta) * I + beta * 1 * pi^T   (where beta = 1 - lambda)
    """
    def __init__(self, num_samples=10000, seq_len=20, num_states=4, beta=0.2, mode='exponential', alpha=2, pi=None):
        super().__init__()
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.num_states = num_states
        self.beta = beta
        self.lambd = 1.0 - beta
        
        # Construct stationary distribution pi following official author logic
        if pi is not None:
            pi_raw = np.array(pi, dtype=np.float64)
            self.pi = pi_raw / np.sum(pi_raw)
        elif mode == 'exponential':
            # Author code: station_dis = 1 / alpha ** np.arange(1, n + 1)
            pi_raw = 1.0 / (alpha ** np.arange(1, num_states + 1, dtype=np.float64))
            self.pi = pi_raw / np.sum(pi_raw)
        elif mode == 'one_highfreq':
            # Author code: station_dis = (np.ones(n) - 0.5) / (n - 1); station_dis = 0.5
            self.pi = (np.ones(num_states, dtype=np.float64) - 0.5) / (num_states - 1)
            self.pi = 0.5
        elif mode == 'special':
            # Author code for symmetry breaking (n=3)
            assert num_states == 3, "special mode requires num_states = 3"
            self.pi = np.array([0.9, 0.09, 0.01], dtype=np.float64)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Construct transition matrix P matching author's build_transition_matrix:
        # P = (1 - beta) * np.eye(n) + beta * np.tile(station_dis, (n, 1))
        self.P = (1.0 - self.beta) * np.eye(self.num_states) + self.beta * np.tile(self.pi, (self.num_states, 1))
        
        # Verify row-stochasticity and stationarity: pi * P = pi
        assert np.allclose(np.sum(self.P, axis=1), 1.0), "P must be row-stochastic"
        assert np.allclose(self.pi @ self.P, self.pi), "pi must be stationary for P"
        
        # Synthesize sequences and labels
        self.X, self.Y = self._generate_data()

    def _generate_data(self):
        X = np.zeros((self.num_samples, self.seq_len), dtype=np.int64)
        Y = np.zeros((self.num_samples,), dtype=np.int64)
        
        for i in range(self.num_samples):
            # Author code: sample initial state from station_dis
            curr_state = np.random.choice(self.num_states, p=self.pi)
            seq = [curr_state]
            
            # Generate sequence transitions according to transition matrix P
            for t in range(self.seq_len):
                next_state = np.random.choice(self.num_states, p=self.P[curr_state])
                seq.append(next_state)
                curr_state = next_state
                
            # Keep sequences and labels structure unchanged
            X[i] = seq[:-1]  # Inputs (length seq_len)
            Y[i] = seq[-1]   # Next-token target label
            
        return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def get_markov_chain_data(num_samples=10000, seq_len=20, vocab_size=4, beta=0.2, mode='exponential', alpha=2, pi=None):
    dataset = MarkovChainDataset(num_samples=num_samples, seq_len=seq_len, num_states=vocab_size, beta=beta, mode=mode, alpha=alpha, pi=pi)

    return dataset