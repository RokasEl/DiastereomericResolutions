import logging

import torch

from . import ModelTask
from .ae_network import AENetwork
from .network import SeparationNetworkClassifier, SeparationNetworkRegressor


def create_compressor(
    pretrained_path: str | None, device: str | torch.device, use_best: bool = False, old_version: bool = False
) -> AENetwork:
    compressor = AENetwork(input_dim=6734, bottleneck_dim=20, hidden_dims=6000, old_version=old_version)
    if old_version and pretrained_path:
        state_dict = torch.load(pretrained_path, map_location=device)
        compressor.load_state_dict(state_dict)
    elif pretrained_path:
        weights = torch.load(pretrained_path, map_location=device)
        state_dict = weights["best_weights"] if use_best else weights["state_dict"]
        compressor.load_state_dict(state_dict)
    compressor.to(device)
    return compressor


def create_separation_model(
    model_task: ModelTask,
    model_params: dict,
    device: str | torch.device,
    finetune_path: str | None = None,
    use_best_weights: bool = False,
) -> SeparationNetworkClassifier | SeparationNetworkRegressor:
    # Create the model
    if model_task == ModelTask.CLASSIFICATION:
        model = SeparationNetworkClassifier(**model_params)
    elif model_task == ModelTask.REGRESSION:
        model = SeparationNetworkRegressor(**model_params)
    else:
        raise ValueError(f"Unknown model task {model_task}")
    # Load the model if finetuning
    if finetune_path:
        pretrained_state_dict = torch.load(finetune_path, map_location=device)
        old_weights = (
            pretrained_state_dict["best_weights"]
            if use_best_weights
            else pretrained_state_dict["state_dict"]
        )
        tunable_layers = model.transfer_from_pretrained(
            old_weights
        )
        for name, param in model.named_parameters():
            if name in tunable_layers:
                param.requires_grad = True
            else:
                param.requires_grad = False
        logging.info(
            f"Loaded weights from {finetune_path}. Only training {tunable_layers}"
        )
    model.to(device)
    return model
