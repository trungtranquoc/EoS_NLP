
from utils.hessian_value import get_adam_preconditioner, get_hessian_eigenvalues
from observation import get_condense_condition1_modified, get_condense_condition2_modified, compute_effective_rank
    

def wandb_observation_sharpness(
        model, criterion, optimizer, X, y, params=None, use_preconditioner=False,
        batch_sharpness=False, batch_size=None, physical_batch_size: int = 1000
    ):
    """
    Compute sharpness of the model using the Hessian eigenvalues or batch sharpness.

    Args:
    ---
        model: The neural network model.
        criterion: The loss function.
        optimizer: The optimizer used for training.
        X: Input data.
        y: Target data.
        params: Optional; parameters of the model to consider. If None, all parameters are used.
        use_preconditioner: If True, use Adam's preconditioner.
        batch_sharpness: If True, compute batch sharpness. Otherwise, compute Hessian eigenvalues.
        batch_size: The batch size for computing batch sharpness.
        physical_batch_size: The physical batch size for computing sharpness.
    
    Returns:
    ---
        The computed sharpness value.
    """
    if params is None:
        params = model.parameters()
    filtered_params = [p for p in params if p.requires_grad]

    if use_preconditioner:
        P = get_adam_preconditioner(model, filtered_params, optimizer)
    else:
        P = None

    # If computing batch EoS
    # if batch_sharpness:
    #     return compute_batch_sharpness(
    #         model, criterion, X, y, filtered_params, batch_size, physical_batch_size=physical_batch_size
    #     )

    return get_hessian_eigenvalues(model, criterion, X, y, neigs=1, physical_batch_size=batch_size, trainable_params=filtered_params,
                                            P=P)[0].item()


def wandb_observation(model, old_state, observed_modules, criterion, train_loader, batch_size):
    result_dict = {}
    result_dict["condense_condition_1"] = get_condense_condition1_modified(model)
    result_dict["condense_condition_2"] = get_condense_condition2_modified(model)

    for name, param in model.named_parameters():    
        # wandb.log({f"{name}_norm": param.data.norm(2).item()})
        if name in observed_modules:
            result_dict[f"{name}_effective_rank"] = compute_effective_rank(param.data)
            updated_param = param.data - old_state[name].to(param.data.device)
            result_dict[f"{name}_norm"] = param.data.norm(2).item()
            result_dict[f"{name}_update_norm"] = updated_param.norm(2).item() / param.data.norm(2).item()
            # result_dict[f"{name}_cosine_similarity_matrix"] = get_cosine_similarity_of_matrix(param.data).cpu().numpy()

    return result_dict