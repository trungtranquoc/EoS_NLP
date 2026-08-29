from typing import Optional

import torch
from torch import nn, Tensor
import numpy as np

from scipy.sparse.linalg import LinearOperator, eigsh
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.optim.optimizer import Optimizer
from torch.utils.data import Dataset, DataLoader

DEFAULT_PHYS_BS = 1000

def iterate_dataset(train_loader: DataLoader, batch_size: int):
    """Iterate through a dataset, yielding batches of data."""
    for (batch_X, batch_y) in train_loader:
        yield batch_X.cuda(), batch_y.cuda()

def compute_hvp(network: nn.Module, loss_fn: nn.Module,
                train_loader: DataLoader, vector: Tensor, physical_batch_size: int = DEFAULT_PHYS_BS, 
                P: Optional[Tensor] = None, trainable_params: Optional[list]=None):
    """Compute a Hessian-vector product.
    
    If the optional preconditioner P is not set to None, return P^{-1/2} H P^{-1/2} v rather than H v.
    """
    if trainable_params is None:            # If not specified ==> Used all trainable parameters of the network
        trainable_params = [p for p in network.parameters() if p.requires_grad]

    p = len(parameters_to_vector(trainable_params))
    n = len(train_loader.dataset)
    hvp = torch.zeros(p, dtype=torch.float, device='cuda')
    vector = vector.cuda()
    if P is not None:
        vector = vector / P.cuda().sqrt()

    for (X, y) in iterate_dataset(train_loader, physical_batch_size):
        loss = loss_fn(network(X), y.contiguous().view(-1)) / n
        grads = torch.autograd.grad(loss, inputs=trainable_params, create_graph=True)

        # grads = torch.autograd.grad(loss, inputs=network.parameters(), create_graph=True)
        dot = parameters_to_vector(grads).mul(vector).sum()
        grads = [g.contiguous() for g in torch.autograd.grad(dot, trainable_params, retain_graph=True)]
        hvp += parameters_to_vector(grads)
    if P is not None:
        hvp = hvp / P.cuda().sqrt()
    return hvp


def lanczos(matrix_vector, dim: int, neigs: int):
    """ Invoke the Lanczos algorithm to compute the leading eigenvalues and eigenvectors of a matrix / linear operator
    (which we can access via matrix-vector products). """

    def mv(vec: np.ndarray):
        gpu_vec = torch.tensor(vec, dtype=torch.float).cuda()
        return matrix_vector(gpu_vec)

    operator = LinearOperator((dim, dim), matvec=mv)
    evals, evecs = eigsh(operator, neigs)
    return torch.from_numpy(np.ascontiguousarray(evals[::-1]).copy()).float(), \
           torch.from_numpy(np.ascontiguousarray(np.flip(evecs, -1)).copy()).float()

def get_hessian_eigenvalues(network: nn.Module, loss_fn: nn.Module, train_loader: DataLoader,
                            neigs=6, physical_batch_size=1000, P=None, trainable_params: Optional[list]=None):
    """ Compute the leading Hessian eigenvalues.
    
    If preconditioner P is not set to None, return top eigenvalue of P^{-1/2} H P^{-1/2} rather than H.
    """
    hvp_delta = lambda delta: compute_hvp(network, loss_fn, train_loader,
                                          delta, physical_batch_size=physical_batch_size, P=P, trainable_params=trainable_params).detach().cpu()
    if trainable_params is None:
        trainable_params = [p for p in network.parameters() if p.requires_grad]
        
    nparams = len(parameters_to_vector((trainable_params)))
    evals, evecs = lanczos(hvp_delta, nparams, neigs=neigs)
    return evals