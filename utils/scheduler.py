import math

def get_lr_multiplier(epoch, warmup_epochs=10, warmup_mult=15.0, total_epochs=30):
    """
    Computes the scaling multiplier for PyTorch's LambdaLR scheduler.
    Optimizer base_lr should be initialized to peak_lr (1.5e-4).
    """
    min_ratio = 1.0 / warmup_mult  # 1/15, scales peak_lr down to 1e-5 at start
    
    if epoch < warmup_epochs:
        # 1. Linear Warmup Phase (Epochs 0 to 9)
        return min_ratio + (epoch / warmup_epochs) * (1.0 - min_ratio)
    else:
        # 2. Cosine Annealing Phase (Epochs 10 to 30)
        t_cur = epoch - warmup_epochs
        t_max = total_epochs - warmup_epochs  # 20 epochs of decay
        
        if t_max <= 0:
            return min_ratio
            
        cos_out = 0.5 * (1.0 + math.cos(math.pi * min(t_cur / t_max, 1.0)))
        return min_ratio + (1.0 - min_ratio) * cos_out
