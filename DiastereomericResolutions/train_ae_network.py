import logging
from pathlib import Path

import numpy as np
import sqlmodel as sqlm
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm
from typer import Typer

from DiastereomericResolutions.main.training import _train_autoencoder
from DiastereomericResolutions.Representation.molecular_representation import (
    MolecularRepresentation,
)

from .Helper_funs.job_db import Job
from .Helper_funs.utils import configure_logging
from .main.model_builder import create_compressor
from .Representation.representation_engine import RepresentationEngine

app = Typer()


@app.command()
def train_auto_encoder(
    rep_db_path: str = "sqlite:///rep.db",
    save_path: str = "./TrainedModelsNew/",
    job_name: str = "autoencoder",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    validation_frac: float = 0.1,
    batch_size: int = 128,
    epochs: int = 100,
    patience: int = 10,
    use_cached_representations: bool = False,
):
    save_dir = Path(save_path).absolute()
    log_dir = save_dir / f"logs/{job_name}.log"
    log_dir.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(log_dir)

    engine = sqlm.create_engine(rep_db_path)
    with sqlm.Session(engine) as session:
        jobs = session.exec(sqlm.select(Job).where(Job.status == "completed")).all()
    logging.info("Loading representations...")
    reps = []
    if (save_dir / "all_atom_reps.npy").exists() and use_cached_representations:
        logging.info("Loading cached representations...")
        all_atom_reps = np.load(save_dir / "all_atom_reps.npy")
    else:
        for job in tqdm(
            jobs, desc="Loading representations", total=len(jobs), ncols=80
        ):
            try:
                eng = RepresentationEngine(name=job.name, frames=[])
                reps.append(eng.representation)
            except FileNotFoundError:
                continue
        logging.info(f"Loaded {len(reps)} representations.")
        reps: list[MolecularRepresentation]
        all_atom_reps = np.concatenate([rep.full_rep for rep in reps], axis=0)
        np.save(save_dir / "all_atom_reps.npy", all_atom_reps)
    logging.info(f"Shape of all atom reps: {all_atom_reps.shape}")
    full_dataset = TensorDataset(torch.tensor(all_atom_reps))
    train_dset, val_dset = random_split(
        full_dataset, [1 - validation_frac, validation_frac]
    )
    train_loader = DataLoader(
        train_dset, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dset, batch_size=batch_size, shuffle=False, drop_last=True
    )
    tb_logger = SummaryWriter(log_dir.parent / f"tb_logs/{job_name}")
    model = create_compressor(pretrained_path=None, device=device)
    model.to(torch.float32)
    logging.info("Starting training...")
    model, best_weights = _train_autoencoder(
        model,
        train_loader,
        val_loader,
        tb_logger,
        chk_path=save_dir / f"{job_name}_chk.torch",
        device=device,
        epochs=epochs,
        patience=patience,
    )
    logging.info("Training finished.")
    save_dict = {
        "state_dict": model.state_dict(),
        "best_weights": best_weights,
    }
    save_loc = save_dir / f"{job_name}.torch"
    torch.save(save_dict, save_loc)
    logging.info(f"Model saved to {save_loc}")


if __name__ == "__main__":
    app()
