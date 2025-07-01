import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from DiastereomericResolutions.main import ModelTask
from DiastereomericResolutions.main.molecule_db import MoleculeDatabase

from ..Helper_funs.db_utils import _get_needed_pairs
from ..Representation.molecular_representation import MolecularRepresentation
from ..Representation.representation_engine import RepresentationEngine
from .reaction_representation import ReactionRep
from .solvent_reps import calculate_solvent_system_representations

StrPath = str | Path


def _node_name(tuple_id: tuple[int, int], mirror: bool) -> str:
    return (
        f"{tuple_id[0]:04d}-{tuple_id[1]:04d}-mirrored"
        if mirror
        else f"{tuple_id[0]:04d}-{tuple_id[1]:04d}"
    )


def _rep_name(tuple_id: tuple[int, int], mirror: bool) -> str:
    return f"{_node_name(tuple_id, mirror)}-rep"


def _load_reps_from_nodes(
    pair: tuple[int, int],
) -> tuple[MolecularRepresentation, MolecularRepresentation]:
    rep = RepresentationEngine(name=_rep_name(pair, False), frames=[]).representation
    rep_mirr = RepresentationEngine(
        name=_rep_name(pair, True), frames=[]
    ).representation
    return rep, rep_mirr


def _load_reps_from_path(
    pair: tuple[int, int], rep_path: Path
) -> tuple[MolecularRepresentation, MolecularRepresentation]:
    rep = MolecularRepresentation.from_npz(
        rep_path / f"{_rep_name(pair, False)}/rep.npz"
    )
    rep_mirr = MolecularRepresentation.from_npz(
        rep_path / f"{_rep_name(pair, True)}/rep.npz"
    )
    return rep, rep_mirr


def _load_reps(
    pair_ids: set,
    rep_path: StrPath | None = None,
) -> dict[
    str, tuple[MolecularRepresentation, MolecularRepresentation] | tuple[None, None]
]:
    rep_lib = {}
    for pair in pair_ids:
        try:
            if rep_path is None:
                rep, rep_mirr = _load_reps_from_nodes(pair)
            else:
                if isinstance(rep_path, str):
                    rep_path = Path(rep_path)
                rep, rep_mirr = _load_reps_from_path(pair, rep_path)
            rep_lib[_node_name(pair, False)] = (rep, rep_mirr)
        except FileNotFoundError:
            logging.warning(f"Could not find representation for pair {pair}")
            rep_lib[_node_name(pair, False)] = (None, None)
    return rep_lib


def get_valid_reps(
    df: pd.DataFrame, mol_db: MoleculeDatabase, rep_path: StrPath | None = None
):
    pair_ids = _get_needed_pairs(df, mol_db)
    reps_lib = _load_reps(pair_ids, rep_path)
    solvent_reps = calculate_solvent_system_representations(
        df.solvent_1,
        df.solvent_2,
        df.solvent_1_frac,
        df.solvent_2_frac,
    )
    assert len(df) == len(solvent_reps)
    crystalization_reps = []
    for i, (_, row) in enumerate(df.iterrows()):
        name = _node_name(
            (
                mol_db.get_molecule_id(row["reactant"]),
                mol_db.get_molecule_id(row["separator"]),
            ),
            False,
        )
        rep, rep_mirr = reps_lib[name]
        solvent_rep: np.ndarray = solvent_reps[i]
        crystalization_reps.append(
            ReactionRep(
                name,
                rep,
                rep_mirr,
                solvent_rep,
            )
        )
    validation_results = [r.validate() for r in crystalization_reps]
    is_valid = [v[0] for v in validation_results]
    reasons = [v[1] for v in validation_results]
    logging.info(
        f"Number of valid representations: {sum(is_valid)}, invalid: {len(is_valid) - sum(is_valid)}"
    )
    failure_reasons = Counter(reasons)
    logging.info(f"Failure reasons: {failure_reasons}")

    df_valid = df.copy()[is_valid]
    valid_reps = [r for r, v in zip(crystalization_reps, is_valid, strict=True) if v]
    max_num_heavy_ats = max([r.reactant_sep_rep.N_heavy_ats for r in valid_reps])
    for r in valid_reps:
        r.pad(max_num_heavy_ats)
    return df_valid, valid_reps


def reps_to_torch(
    reps: list[ReactionRep],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
    `PairRep`, `PairRepMirrored`, `SolventRep`, `Masks`
    """
    assert all([r.validate()[0] for r in reps])
    pair_rep = torch.stack([torch.tensor(r.reactant_sep_rep.full_rep) for r in reps])  # type: ignore
    pair_rep_mirr = torch.stack(
        [torch.tensor(r.reactant_sep_mirrored_rep.full_rep) for r in reps]
    )  # type: ignore
    solvent_rep = torch.stack([torch.tensor(r.solvent_rep) for r in reps])
    masks_rep = torch.stack([torch.tensor(r.reactant_sep_rep.mask) for r in reps])  # type: ignore
    masks_rep_mirr = torch.stack(
        [torch.tensor(r.reactant_sep_mirrored_rep.mask) for r in reps]
    )  # type: ignore
    assert (masks_rep == masks_rep_mirr).all()
    return pair_rep, pair_rep_mirr, solvent_rep, masks_rep


@torch.no_grad()
def compress_reps(
    uncompressed_reps: torch.Tensor,
    compressor: torch.nn.Module,
    device: torch.device | str,
) -> torch.Tensor:
    """Use the compressor to compress data representations.

    Args:
        uncompressed_reps: Uncompressed data representations with shape (n_molecule, max_num_heavy_atoms, num_features).
        compressor: Compressor model.

    """
    n_molecules, max_num_heavy_atoms, num_features = uncompressed_reps.shape
    dataset = TensorDataset(
        uncompressed_reps.view(n_molecules * max_num_heavy_atoms, num_features)
    )
    data_loader = DataLoader(dataset, batch_size=512, shuffle=False, drop_last=False)

    atomic_list = []
    compressor.eval()
    for batch in data_loader:
        inp = batch[0].float().to(device)
        compressed = compressor(inp)
        atomic_list.append(compressed.detach().cpu())
    compressed_reps = torch.concat(atomic_list, dim=0).view(
        n_molecules, max_num_heavy_atoms, -1
    )
    assert not torch.isnan(compressed_reps).any()
    return compressed_reps


def generate_weights(experimental_values: np.ndarray, task: ModelTask) -> list[float]:
    flattented_values = experimental_values.flatten()
    if task == ModelTask.CLASSIFICATION:
        weight = calculate_classifier_weights(flattented_values)
        return weight
    elif task == ModelTask.REGRESSION:
        classification_values = transform_regression_to_classification(
            flattented_values
        )
        weight = calculate_classifier_weights(classification_values)
        return weight
    else:
        raise ValueError(
            f"Invalid mode - {task}. Choose between 'classification' and 'regression'."
        )


def calculate_classifier_weights(experimental_classes: np.ndarray) -> list[float]:
    class_counts = Counter(experimental_classes)
    inverse_class_fractions = {
        x: len(experimental_classes) / class_counts[x] for x in class_counts
    }
    inverse_probability_weights = [
        inverse_class_fractions[x] for x in experimental_classes
    ]
    return inverse_probability_weights


def transform_regression_to_classification(regression_values: np.ndarray) -> np.ndarray:
    classification_values = np.ones_like(regression_values) * 2
    classification_values[regression_values < 0.66] = 1  # medium yield
    classification_values[regression_values <= 0.33] = 0  # low yield
    return classification_values


def split_data(
    df: pd.DataFrame,
    validation_frac: float = 0.2,
    stratification_column=None,
    rng=np.random.default_rng(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if stratification_column is not None:
        validation_df = df.groupby(stratification_column, group_keys=False).apply(
            lambda x: x.sample(frac=validation_frac, random_state=rng)
        )
    else:
        validation_df = df.sample(frac=validation_frac, random_state=rng)
    train_df = df.drop(index=validation_df.index)
    return train_df, validation_df


def split_indices(
    stratification: Sequence | None,
    validation_frac: float = 0.2,
    total_samples: int | None = None,
    rng: np.random.Generator = np.random.default_rng(),
) -> tuple[np.ndarray, np.ndarray]:
    """
    Splits indices into training and validation sets.

    If a stratification array is provided, performs stratified splitting.
    If stratification is None, total_samples must be provided for a random split.

    Returns:
        A tuple (train_indices, val_indices).
    """
    if stratification is None:
        if total_samples is None:
            raise ValueError(
                "total_samples must be provided when stratification is None."
            )
        all_indices = np.arange(total_samples)
        val_size = int(len(all_indices) * validation_frac)
        val_indices = rng.choice(all_indices, size=val_size, replace=False)
    else:
        all_indices = np.arange(len(stratification))
        val_indices_list = []
        for group in np.unique(stratification):
            group_idx = all_indices[stratification == group]
            group_val_size = int(len(group_idx) * validation_frac)
            if group_val_size > 0:
                group_val_idx = rng.choice(
                    group_idx, size=group_val_size, replace=False
                )
                val_indices_list.append(group_val_idx)
        val_indices = (
            np.concatenate(val_indices_list)
            if val_indices_list
            else np.array([], dtype=int)
        )
    train_indices = np.setdiff1d(all_indices, val_indices)
    return train_indices, val_indices


def create_datasets(
    pair_rep: torch.Tensor,
    pair_rep_mirr: torch.Tensor,
    solvent_rep: torch.Tensor,
    masks: torch.Tensor,
    target: torch.Tensor,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
) -> tuple[TensorDataset, TensorDataset]:
    train_dataset = TensorDataset(
        pair_rep[train_indices].to(torch.float32),
        pair_rep_mirr[train_indices].to(torch.float32),
        solvent_rep[train_indices].to(torch.float32),
        masks[train_indices].to(torch.bool),
        target[train_indices].to(torch.float32),
    )
    val_dataset = TensorDataset(
        pair_rep[val_indices].to(torch.float32),
        pair_rep_mirr[val_indices].to(torch.float32),
        solvent_rep[val_indices].to(torch.float32),
        masks[val_indices].to(torch.bool),
        target[val_indices].to(torch.float32),
    )
    return train_dataset, val_dataset
