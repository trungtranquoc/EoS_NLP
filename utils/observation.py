import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

def get_condense_condition1_modified(model):
    '''
        Get the condense condition
        Return condense1_cond_num1
    '''
    with torch.no_grad():
        W_V_weight = model.attention.W_v.weight.data.cpu().numpy()
        W_1_weight = model.fc1.weight.data.cpu().numpy()
        W_2_weight = model.fc2.weight.data.cpu().numpy()
        W_proj = model.projection.weight.data.cpu().numpy()

    W_V_weight = W_V_weight.T
    W_1_weight = W_1_weight.T
    W_2_weight = W_2_weight.T
    W_proj = W_proj.T

    target_vector = W_V_weight[:, 0]
    target_vector = target_vector / np.linalg.norm(target_vector)
    W_a = np.matmul(target_vector, W_V_weight)

    W_b = np.matmul(W_1_weight, W_2_weight)
    tmp = np.matmul(W_b, W_proj)[:, 0]
    
    # print(f'shape of W_a: {W_a.shape}, shape of tmp: {tmp.shape}, Wb: {W_b.shape}, W_proj: {W_proj.shape}')
    condense_cond_num1 = np.sum((W_a * tmp) > 0).item()

    return condense_cond_num1

def get_condense_condition2_modified(model):
    with torch.no_grad():
        W_V_weight = model.attention.W_v.weight.data.cpu().numpy()
        W_1_weight = model.fc1.weight.data.cpu().numpy()
        W_2_weight = model.fc2.weight.data.cpu().numpy()
        W_proj = model.projection.weight.data.cpu().numpy()

    W_V_weight = W_V_weight.T
    W_1_weight = W_1_weight.T
    W_2_weight = W_2_weight.T
    W_proj = W_proj.T

    W_b = np.matmul(W_1_weight, W_2_weight)

    target_vector = W_V_weight[:, 0]
    target_vector = target_vector / np.linalg.norm(target_vector)
    W_a = np.matmul(target_vector, W_V_weight)
    diag_matrix = np.diag(W_a)


    tmp_matrix = np.matmul(diag_matrix, W_b)
    tmp_vector = tmp_matrix[0,:]

    condense_cond_num2 = 0
    for i in range(tmp_matrix.shape[0]):
        if np.dot(tmp_vector, tmp_matrix[i, :]) > 0:
            condense_cond_num2 += 1
    
    return condense_cond_num2

@torch.no_grad()
def compute_spectral_cosine_heatmap(weight_matrix: torch.Tensor, num_iter: int = 15) -> torch.Tensor:
    """
    Fast spectral cosine similarity matrix reordering using Power Iteration.
    Runs entirely on GPU without CPU synchronization.
    """
    # 1. Fused CUDA row normalization
    normalized_weights = F.normalize(weight_matrix, p=2, dim=1)

    # 2. Compute similarity matrix S
    cosine_similarity = torch.matmul(normalized_weights, normalized_weights.T)

    # 3. Power Iteration for top eigenvector (O(N^2) instead of O(N^3) full EVD)
    N = cosine_similarity.shape[0]
    v_max = torch.ones((N, 1)).to(device=weight_matrix.device)  # Initial vector for power iteration

    for _ in range(num_iter):
        v_max = cosine_similarity @ v_max
        v_max = v_max / torch.linalg.vector_norm(v_max)
    v_max = v_max.squeeze(-1)

    # 4. Pure GPU argsort &amp; indexing (no .tolist() or CPU sync)
    P = torch.argsort(v_max, descending=True)
    cosine_similarity_reordered = cosine_similarity[P][:, P]

    return cosine_similarity_reordered

@torch.no_grad()
def get_smoothed_rank(tensor: torch.Tensor):
    smoothed_rank = tensor.norm('nuc').item() / tensor.norm(2).item()
    return smoothed_rank

@torch.no_grad()
def compute_effective_rank(weight_matrix: torch.Tensor) -> float:
    # Fast GPU singular values
    singular_values = torch.linalg.svdvals(weight_matrix)

    # Nuclear norm / Spectral norm
    nuclear_norm = torch.sum(singular_values)
    spectral_norm = singular_values[0]  # svdvals returns values in descending order

    return (nuclear_norm / (spectral_norm + 1e-10)).item()

def plotting_observation_value(history: list, title: str, ax=None, show: bool = True):
    """
    Plot a recorded observation by epoch on a Matplotlib axis.

    Args:
        history: Scalar values or a mapping of series names to scalar values.
            For example: [0.8, 0.6, 0.4] or {"train": [...], "validation": [...]}.
        title: Plot title.
        ax: Optional Matplotlib axis. If omitted, a new local Figure is created.
        show: Whether to display the Figure when using a standalone axis.

    Returns:
        The Matplotlib Axes containing the plot.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")

    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    def scalarize(value):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            return value.mean().item() if value.numel() > 1 else value.item()
        if isinstance(value, np.ndarray):
            return value.mean().item() if value.size > 1 else value.item()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (list, tuple)):
            array = np.asarray(value, dtype=np.float64)
            return array.mean().item() if array.size > 1 else array.item()
        return float(value)

    def normalize_values(values):
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().tolist()
            return [scalarize(item) for item in values] if isinstance(values, list) else [scalarize(values)]
        if isinstance(values, np.ndarray):
            if values.ndim == 0:
                return [scalarize(values)]
            return [scalarize(item) for item in values.tolist()]
        if isinstance(values, (float, int, np.generic)):
            return [scalarize(values)]

        values = list(values)
        return [scalarize(value) for value in values]

    if isinstance(history, dict):
        if not history:
            raise ValueError("history cannot be empty")

        series = [(str(name), normalize_values(values)) for name, values in history.items()]
    else:
        if isinstance(history, (torch.Tensor, np.ndarray)):
            array = history.detach().cpu() if isinstance(history, torch.Tensor) else history
            if array.ndim > 1:
                raise ValueError("history must contain scalar values or a mapping of scalar series")
        else:
            if not isinstance(history, (list, tuple)):
                raise ValueError("history must be a list, tuple, tensor, NumPy array, or mapping")

        series = [(title, normalize_values(history))]

    if not series:
        raise ValueError("history cannot be empty")

    lengths = {len(values) for _, values in series}
    if 0 in lengths:
        raise ValueError("observation histories cannot contain empty series")
    if len(lengths) != 1:
        raise ValueError("all observation series must have the same number of epochs")

    keys = [name for name, _ in series]
    values = [values for _, values in series]
    epochs = list(range(1, lengths.pop() + 1))

    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=(16, 8))

    for key, series_values in zip(keys, values):
        ax.plot(epochs, series_values, label=key)

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")

    finite_values = [
        value
        for series_values in values
        for value in series_values
        if np.isfinite(value)
    ]
    if finite_values:
        y_min = min(finite_values)
        y_max = max(finite_values)
        y_span = y_max - y_min

        # Keep tiny variations readable at least at 1e-3 intervals.
        if y_span < 1e-3:
            y_min -= (1e-3 - y_span) / 2
            y_max += (1e-3 - y_span) / 2
        ax.set_ylim(y_min, y_max)

    ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    if finite_values:
        y_span = y_max - y_min
        if y_span >= 100:
            precision = 0
        elif y_span >= 10:
            precision = 1
        elif y_span >= 1:
            precision = 2
        elif y_span >= 0.01:
            precision = 3
        else:
            precision = 6
        ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{precision}f"))
    ax.grid(True, alpha=0.3)
    if len(keys) > 1:
        ax.legend()

    if standalone and show:
        plt.tight_layout()
        plt.show()

    return ax


def plotting_observation_values(
    histories: dict,
    ncols: int = 3,
    suptitle: str = "Training observations",
    show: bool = True,
    save_path: str = None,
):
    """
    Plot all observation histories in one Matplotlib Figure.
    """
    import math

    if not isinstance(histories, dict) or not histories:
        raise ValueError("histories must be a non-empty mapping")
    if ncols < 1:
        raise ValueError("ncols must be at least 1")

    nplots = len(histories)
    nrows = math.ceil(nplots / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(ncols * 5, nrows * 4.2),
        squeeze=False,
        constrained_layout=True,
        gridspec_kw={"hspace": 0.55},
    )

    for index, (title, history) in enumerate(histories.items()):
        row, column = divmod(index, ncols)
        plotting_observation_value(history, str(title), ax=axes[row, column], show=False)

    for index in range(nplots, nrows * ncols):
        row, column = divmod(index, ncols)
        axes[row, column].set_visible(False)

    fig.suptitle(suptitle)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()

    return fig, axes

def plotting_observation_subset(
    histories: dict,
    keys: list,
    title: str = "Selected observations",
    ax=None,
    show: bool = True,
    save_path: str = None,
):
    """
    Plot selected observation histories as separate lines in one figure.

    Args:
        histories: Mapping of observation names to epoch values.
        keys: Observation names to include, in legend order.
        title: Figure title.
        ax: Optional Matplotlib axis. If omitted, a new figure is created.
        show: Whether to display the figure.
        save_path: Optional path for saving the figure.

    Returns:
        The Matplotlib Axes containing the selected lines.
    """
    if not isinstance(histories, dict) or not histories:
        raise ValueError("histories must be a non-empty mapping")
    if not isinstance(keys, (list, tuple)) or not keys:
        raise ValueError("keys must be a non-empty list or tuple")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")

    missing_keys = [key for key in keys if key not in histories]
    if missing_keys:
        raise KeyError(f"Unknown observation keys: {missing_keys}")

    subset = {key: histories[key] for key in keys}
    
    plotted_ax = plotting_observation_value(subset, title, ax=ax, show=show)

    if save_path:
        plotted_ax.figure.savefig(save_path, dpi=150, bbox_inches="tight")

    return plotted_ax