import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Union

def sample_markov_data(num_samples=10000, seq_len=20, num_states=4, beta=0.2, pi_1=0.8, seed=45, return_pi=False):
    """
        Markov chain data with leading-order component: First state will receive extremely high probability.
        ---
        Params:
        - num_samples: Number of sequences to generate
        - seq_len: Length of each sequence
        - num_states: Number of states in the Markov chain
        - beta: Probability that element remain the same after one-step transition
        - pi_1: Probability of the first state in the stationary distribution
        - delta: Small perturbation to the stationary distribution, applied from the second to last element
        - seed: Random seed for reproducibility
    """
    # Generate the pi distribution first
    np.random.seed(seed)
    base_pi = (1 - pi_1) / (num_states - 1)         # Probability for the other states
    
    # Generate list of c_i so that sum(c_i) = 0
    c = np.random.uniform(-1, 1, size=num_states-1)
    c -= np.mean(c) # Shift to make sum(c_i) = 0
    c = np.sort(c)[::-1]  # Sort in descending order for better control over delta

    # Choosing delta so that for every i: pi_i = base_pi + c_i * delta is in [0, pi_1]
    delta = np.random.uniform(0, -(base_pi) / np.min(c))
    pi = np.array([pi_1] + [base_pi + c_i * delta for c_i in c])
    
    P = beta * np.eye(num_states) + (1-beta) * np.tile(pi, (num_states, 1))
    
    # Start sampling sequences
    sequences = np.zeros((num_samples, seq_len + 1), dtype=np.int64)
    sequences[:, 0] = np.random.choice(num_states, size=num_samples, p=pi)
    
    for i in range(1, seq_len+1):
        new_prob_matrix = P[sequences[:, i-1]]
        sequences[:, i] = [np.random.choice(num_states, p=new_prob_matrix[j]) for j in range(num_samples)]
    
    labels = sequences[:, -1]  # Final state as label
    sequences = sequences[:, :-1]  # Remove the last state from sequences
    
    if return_pi:                           # Return pi distribution for Focus & Dilution analysis
        return sequences, labels, pi
    else:
        return sequences, labels