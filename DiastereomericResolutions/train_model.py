import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils import tensorboard
from typer import Typer

from .Helper_funs import training_utils as tu
from .Helper_funs.utils import configure_logging
from .main import ModelTask, data_loading
from .main import training as trn
from .main.model_builder import create_compressor, create_separation_model
from .main.molecule_db import MoleculeDatabase

app = Typer(pretty_exceptions_show_locals=False)


@app.command()
def train_model(
    data_path: str,
    save_path: str,
    mol_db_path: str = "./molecules.db",
    pretrained_compressor_path: str = "../TrainedModels/pretrained_compressor.torch",
    model_task: ModelTask = ModelTask.CLASSIFICATION,
    finetune_path: str | None = None,
    job_name: str = "default",
    validation_frac: float = 0.1,
    num_epochs: int = 100,
    patience: int = 100,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    random_seed: int = 42,
    use_best_weights: bool = False,
):
    log_path = Path(save_path) / "logs"
    log_path.mkdir(parents=True, exist_ok=True)
    configure_logging(log_path / f"{job_name}.log")
    rng = np.random.default_rng(random_seed)
    logging.info(f"Starting training, device is {device}")
    logging.info("Job started")

    df = pd.read_csv(data_path, index_col=0)
    mol_db = MoleculeDatabase(mol_db_path)
    df, reps = data_loading.get_valid_reps(df, mol_db)
    logging.info(f"Loaded {len(df)} entries with valid reps")

    compressor = create_compressor(
        pretrained_compressor_path, device, use_best=use_best_weights
    )
    pair_rep, pair_mirr_rep, solvent_rep, masks = data_loading.reps_to_torch(reps)
    pair_rep = data_loading.compress_reps(pair_rep, compressor, device)
    pair_mirr_rep = data_loading.compress_reps(pair_mirr_rep, compressor, device)

    if model_task == ModelTask.CLASSIFICATION:
        target = df["success"].to_numpy()
        weights = data_loading.generate_weights(target, task=model_task)
    elif model_task == ModelTask.REGRESSION:
        target = df[["mass_balance_solid", "ee_in_solid"]].to_numpy()
        target = np.abs(target)  # ee_in_solid is signed, but we don't use that
        assert target.shape == (len(df), 2)
        mass_weights = data_loading.generate_weights(target[:, 0], task=model_task)
        ee_weights = data_loading.generate_weights(target[:, 1], task=model_task)
        weights = np.mean([mass_weights, ee_weights], axis=0)
    target = torch.tensor(target, dtype=torch.float32)
    train_indices, val_indices = data_loading.split_indices(
        weights, validation_frac, rng=rng
    )
    logging.info(
        f"Training on {len(train_indices)} samples, validating on {len(val_indices)}"
    )
    train_weights = np.array(weights)[train_indices]
    train_dataset, val_dataset = data_loading.create_datasets(
        pair_rep=pair_rep,
        pair_rep_mirr=pair_mirr_rep,
        solvent_rep=solvent_rep,
        masks=masks,
        target=target,
        train_indices=train_indices,
        val_indices=val_indices,
    )
    summary_loc = "./ChiralSep_runs/"
    if job_name is not None:
        summary_loc = f"{summary_loc}/{job_name}"
    writer = tensorboard.writer.SummaryWriter(summary_loc)
    tb_logger = tu.TensorBoardLogger(writer, model_task.value)

    solvent_shape = solvent_rep.shape[1]
    model_params = {
        "enantiomer_in_dims": 20,
        "transformer_heads": 4,
        "solvent_in_dims": solvent_shape,
        "use_robust_loss": False,
        "dropout_prob": 0.32,
        "context_network_hidden_dims": 24,
        "context_network_depth": 2,
        "attention_out_width": 104
        * 19,  # controls size of aggregated rep and output of context and key networks
        "attention_heads": 19,
        "regressor_network_hidden_dims": 12,
        "regressor_network_depth": 0,
        "activation": torch.nn.LeakyReLU(negative_slope=0.2),
    }
    model = create_separation_model(
        model_task,
        model_params,
        device,
        finetune_path,
        use_best_weights=use_best_weights,
    )
    model.to(torch.float32).to(device)
    logging.info(f"Will train for {num_epochs} epochs")
    model_fitted, _, best_weights = trn.fit_model(
        train_dataset,
        val_dataset,
        train_weights,
        model,
        model_task,
        tb_logger,
        epochs=num_epochs,
        batch_size=128,
        patience=patience,
        device=device,
    )
    logging.info("Job finished")
    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_dict = {
        "state_dict": model_fitted.state_dict(),
        "best_weights": best_weights,
        "run_params": model_params,
        "n_epochs": num_epochs,
    }
    torch.save(save_dict, save_dir / f"{job_name}.torch")
    logging.info(f"Model saved to {save_dir/f'{job_name}.torch'}")


if __name__ == "__main__":
    app()
