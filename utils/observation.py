import torch
import numpy as np
from src.transformer_binary_single_layer import TokenPredictionModel

def get_condense_condition1_modified(model: TokenPredictionModel):
    '''
        Get the condense condition
        Return condense1_cond_num1
    '''
    with torch.no_grad():
        W_V_weight = model.attention_layer.W_v.weight.data.cpu().numpy()
        W_1_weight = model.feed_forward_layer.ffn_1.weight.data.cpu().numpy()
        W_2_weight = model.feed_forward_layer.ffn_2.weight.data.cpu().numpy()
        W_proj = model.projection_layer.weight.data.cpu().numpy()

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

def get_condense_condition2_modified(model: TokenPredictionModel):
    with torch.no_grad():
        W_V_weight = model.attention_layer.W_v.weight.data.cpu().numpy()
        W_1_weight = model.feed_forward_layer.ffn_1.weight.data.cpu().numpy()
        W_2_weight = model.feed_forward_layer.ffn_2.weight.data.cpu().numpy()
        W_proj = model.projection_layer.weight.data.cpu().numpy()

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

def get_smoothed_rank(tensor: torch.Tensor):
    smoothed_rank = tensor.norm('nuc').item() / tensor.norm(2).item()
    return smoothed_rank