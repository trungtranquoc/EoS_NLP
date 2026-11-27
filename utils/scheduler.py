import math
from torch import nn
import torch
from torch.optim.optimizer import Optimizer
    
def get_optimizer(model: nn.Module, lr: float, betas: tuple, weight_decay: float) -> torch.optim.Optimizer:
    """
    Get the optimizer for the model.

    Args:
        model (nn.Module): The model to optimize.
    Returns:
        torch.optim.Optimizer: The optimizer for the model.
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr = lr, betas=betas, weight_decay=weight_decay)
    return optimizer

def get_scheduler(optimizer: Optimizer, steps_per_epoch: int, warmup_epochs: int, warmup_mult: float, t_max_epochs: int) -> torch.optim.lr_scheduler._LRScheduler:
    """
    Get the learning rate scheduler for the optimizer.

    Args:
        optimizer (Optimizer): The optimizer to schedule.
        steps_per_epoch (int): The number of steps per epoch.
        warmup_epochs (int): The number of warmup epochs.
        warmup_mult (float): The multiplier for the warmup learning rate.
        t_max_epochs (int): The maximum number of epochs for the cosine annealing scheduler.
    Returns:
        torch.optim.lr_scheduler._LRScheduler: The learning rate scheduler for the optimizer.
    """
    warmup_steps = warmup_epochs * steps_per_epoch
    t_max_steps = t_max_epochs * steps_per_epoch

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return (1.0 + (warmup_mult - 1) * (current_step / warmup_steps))
        else:
            progress = min(1.0, (current_step - warmup_steps) / t_max_steps)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))

            return 1.0 + (warmup_mult - 1) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return scheduler