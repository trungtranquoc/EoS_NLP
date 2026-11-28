
from utils.hessian_value import get_adam_preconditioner, get_hessian_eigenvalues
from observation import get_condense_condition1_modified, get_condense_condition2_modified, compute_effective_rank
    

def wandb_observation_sharpness(model, criterion, optimizer, X, y, batch_size):
    result_dict = {}
    
    # ffn_params = [p for p in model.fc1.parameters() if p.requires_grad]
    # ffn_params += [p for p in model.fc2.parameters() if p.requires_grad]
    # attention_params = [p for p in model.attention.parameters() if p.requires_grad]
    
    result_dict["full_sharpness"] = get_hessian_eigenvalues(model, criterion, X, y, neigs=1, physical_batch_size=batch_size, P=get_adam_preconditioner(model, model.parameters(), optimizer))[0].item()
    # result_dict["ffn_sharpness"] = get_hessian_eigenvalues(model, criterion, X, y, neigs=1, physical_batch_size=batch_size, trainable_params=ffn_params, P=get_adam_preconditioner(model, ffn_params, optimizer))[0].item()
    # result_dict["attention_sharpness"] = get_hessian_eigenvalues(model, criterion, X, y, neigs=1, physical_batch_size=batch_size, trainable_params=attention_params, P=get_adam_preconditioner(model, attention_params, optimizer))[0].item()
    
    return result_dict


def wandb_observation(model, old_state, observed_modules):
    result_dict = {}
    # result_dict["condense_condition_1"] = get_condense_condition1_modified(model)
    # result_dict["condense_condition_2"] = get_condense_condition2_modified(model)

    for name, param in model.named_parameters():    
        # wandb.log({f"{name}_norm": param.data.norm(2).item()})
        if name in observed_modules:
            result_dict[f"{name}_effective_rank"] = compute_effective_rank(param.data)
            updated_param = param.data - old_state[name].to(param.data.device)
            result_dict[f"{name}_norm"] = param.data.norm(2).item()
            result_dict[f"{name}_update_norm"] = updated_param.norm(2).item() / param.data.norm(2).item()

    return result_dict