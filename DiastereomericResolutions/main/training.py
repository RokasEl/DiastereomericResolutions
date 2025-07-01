import logging
from copy import deepcopy
from pathlib import Path
from typing import Literal, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from torch.utils.tensorboard.writer import SummaryWriter

from DiastereomericResolutions.Helper_funs import training_utils as tu
from DiastereomericResolutions.main.ae_network import AENetwork

from . import ModelTask
from .network import SeparationNetworkClassifier, SeparationNetworkRegressor

StrPath = Union[str, Path]

def _add_plots_to_tensorboard(
    tensor_board_logger: tu.TensorBoardLogger,
    preds: torch.Tensor,
    target: torch.Tensor,
    epoch: int,
    task: ModelTask,
    plot_name: Literal["training", "validation"],
):
    if task == ModelTask.CLASSIFICATION:
        tensor_board_logger.add_figure(target, preds, epoch, f"PR curve / {plot_name}")
    else:
        mass_frac_pred, ee_pred = preds
        mass_frac_true, ee_true = target.chunk(2, dim=1)
        tensor_board_logger.add_figure(
            mass_frac_true,
            mass_frac_pred,
            epoch,
            f"Mass frac preds / {plot_name}",
        )
        tensor_board_logger.add_figure(
            ee_true, ee_pred, epoch, f"EE preds / {plot_name}"
        )


def many_tensor_to_device(*tensors, device: str | torch.device):
    return [t.to(device) for t in tensors]


def fit_model(
    train_dataset: TensorDataset,
    validation_dataset: Union[TensorDataset, None],
    sample_weights: np.ndarray,
    model: Union[SeparationNetworkRegressor, SeparationNetworkClassifier],
    model_task: ModelTask,
    tensor_board_logger: tu.TensorBoardLogger,
    batch_size: int = 32,
    epochs: int = 100,
    trial_step: int = 5,
    patience: int = 100,
    device: str | torch.device = "cuda",
) -> tuple[torch.nn.Module, Union[torch.Tensor, None], dict | None]:
    train_sampler = WeightedRandomSampler(
        sample_weights.tolist(), num_samples=len(train_dataset), replacement=True
    )
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, sampler=train_sampler, drop_last=True
    )

    # Set up optimiser parameters
    learning_rate = 3e-4
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=1)
    warmup_steps = 60

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=epochs,
        steps_per_epoch=len(train_dataloader),
        pct_start=warmup_steps / epochs,
    )

    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    # Main training loop
    epoch_length = len(train_dataloader)
    for epoch in range(epochs):
        # Iterate over the training data
        for i, data in enumerate(train_dataloader):
            *args, target = many_tensor_to_device(*data, device=device)
            optimizer.zero_grad()
            model.train()
            loss = model.training_step(*args, y_true=target)
            loss.backward()
            optimizer.step()
            tensor_board_logger.log_loss(
                loss.item(), "training", i + epoch * epoch_length
            )
            scheduler.step()

        if validation_dataset is not None and not epoch % trial_step:
            data = validation_dataset[:]
            *args, target = many_tensor_to_device(*data, device=device)
            model.eval()
            with torch.no_grad():
                preds = model(*args)
                loss = model.training_step(*args, y_true=target)

            logging.info(f"Epoch {epoch}, validation loss: {loss.item()}, LR: {scheduler.get_last_lr()[0]:.2e}")
            if loss.item() < best_val_loss:
                best_val_loss = loss.item()
                patience_counter = 0
                best_weights = deepcopy(model.state_dict())
            else:
                patience_counter += 1
                logging.info(
                    f"Validation loss did not improve, current best: {best_val_loss}"
                )
                logging.info(f"Remaining patience: {patience - patience_counter}")

            if patience_counter >= patience:
                logging.info("Early stopping")
                break

            # write to tensorboard
            tensor_board_logger.log_loss(loss.item(), "validation", epoch)
            _add_plots_to_tensorboard(
                tensor_board_logger, preds, target, epoch, model_task, "validation"
            )
            data = train_dataset[:]
            *args, target = many_tensor_to_device(*data, device=device)
            with torch.no_grad():
                preds = model(*args)
            _add_plots_to_tensorboard(
                tensor_board_logger, preds, target, epoch, model_task, "training"
            )


    # Also calculate the final validation loss, this is mostly for convenience,
    # when optimising the hyperparameters.
    if validation_dataset is not None:
        data = validation_dataset[:]
        *args, target = many_tensor_to_device(*data, device=device)
        model.eval()
        with torch.no_grad():
            final_loss = model.training_step(*args, y_true=target)
        logging.info(f"Final validation loss: {final_loss}")
    else:
        final_loss = None
    return model, final_loss, best_weights


def _train_autoencoder(
    model: AENetwork,
    train_loader: DataLoader,
    val_loader: DataLoader,
    logger: SummaryWriter,
    device: str,
    chk_path: StrPath | None = None,
    epochs: int = 100,
    trial_step: int = 5,
    patience: int = 10,
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=2e-4, epochs=epochs, steps_per_epoch=len(train_loader)
    )
    best_val_loss = float("inf")
    patience_counter = 0
    best_weights = None

    step = 0
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            step += 1
            optimizer.zero_grad()
            batch = batch[0].to(device).to(torch.float32)
            loss = model.training_step(batch, equal_channel_weight=True)
            logger.add_scalar("training loss", loss.item(), global_step=step)
            loss.backward()
            optimizer.step()
            scheduler.step()

        if not epoch % trial_step:
            model.eval()
            with torch.no_grad():
                val_loss = torch.Tensor([0]).to(device)
                for batch in val_loader:
                    batch = batch[0].to(device).to(torch.float32)
                    val_loss += model.training_step(batch, equal_channel_weight=True)
                val_loss /= len(val_loader)
                logger.add_scalar("validation loss", val_loss.item(), global_step=epoch)
            logging.info(f"Epoch {epoch}, validation loss: {val_loss.item()}")
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                best_weights = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
                logging.info(
                    f"Validation loss did not improve, current best: {best_val_loss}"
                )
                logging.info(f"Remaining patience: {patience - patience_counter}")
            if chk_path is not None:
                save_dict = {
                    "best_weights": best_weights,
                    "state_dict": model.state_dict(),
                }
                torch.save(save_dict, chk_path)

            if patience_counter >= patience:
                logging.info("Early stopping.")
                break
        logger.flush()

    return model, best_weights
