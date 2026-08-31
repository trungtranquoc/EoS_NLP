from torch.utils.data import Dataset, DataLoader, TensorDataset

def iterate_dataset(dataset: Dataset, batch_size: int):
    """
        Iterate through a dataset, yielding batches of data.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for (batch_X, batch_y) in loader:
        yield batch_X.cuda(), batch_y.cuda()

def take_first(dataset: TensorDataset, num_to_keep: int):
    return TensorDataset(dataset.tensors[0][0:num_to_keep], dataset.tensors[1][0:num_to_keep])