import logging
from collections.abc import Iterable
from importlib import resources

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from ..Helper_funs.utils import canonicalize_smiles

with (
    resources.path(
        "DiastereomericResolutions.data", "cosmo_descriptors.json"
    ) as cosmo_path,
    resources.path(
        "DiastereomericResolutions.data", "solvent_densities.csv"
    ) as density_path,
):

    COSMO_LIB = pd.read_json(cosmo_path)
    DENSITY_LIB = pd.read_csv(density_path, index_col=0)


def _get_cosmo_reps(solvent_smiles: Iterable[str]) -> dict[str, np.ndarray]:
    cosmo_lib = COSMO_LIB.copy()
    cosmo_lib["smiles"] = [canonicalize_smiles(s) for s in cosmo_lib["SMILES"]]
    empty_rep = np.zeros_like(cosmo_lib.at[0, "representation"])
    rep_dict = {}
    for s in solvent_smiles:
        if s not in cosmo_lib["smiles"].values:
            rep_dict[s] = empty_rep
            continue
        if s:
            rep = cosmo_lib[cosmo_lib.smiles == s].iloc[0].at["representation"]
            rep_dict[s] = np.asarray(rep, dtype="float")
        else:
            rep_dict[s] = empty_rep
    return rep_dict


def _get_solvent_weight(
    solv1: str,
    solv2: str,
    frac1: float,
    frac2: float | None,
    mols_dict: dict[str, Chem.Mol],
) -> tuple[float, float]:
    density_dict = {
        canonicalize_smiles(smi): dens
        for smi, dens in zip(DENSITY_LIB.smiles, DENSITY_LIB["density/gcm3"])
    }
    mol1, mol2 = mols_dict[solv1], mols_dict[solv2]

    # solv2 can be an empty string in single solvent systems
    density1 = density_dict.get(solv1, 0)
    density2 = density_dict.get(solv2, 0)
    if density1 == 0 and density2 == 0:
        logging.warning(f"No density for {solv1} or {solv2}")
        return np.nan, np.nan
    assert density1 != 0 # First solvent always has a density
    if density2 == 0:
        return 1, 0
    frac2 = frac2 if frac2 is not None else 1 - frac1
    molarity1 = frac1 * density1 / Descriptors.ExactMolWt(mol1)  # type: ignore
    molarity2 = frac2 * density2 / Descriptors.ExactMolWt(mol2)  # type: ignore
    weight1 = molarity1 / (molarity1 + molarity2)
    weight2 = molarity2 / (molarity1 + molarity2)
    return weight1, weight2


def maybe_name_to_smiles(name: str, name_to_smile_dict: dict) -> str:
    """
    Solvent names are either a SMILES string or a common name.
    If the name is a common name, return the corresponding SMILES string.
    """
    if pd.isna(name):
        return ""
    if name.lower() in name_to_smile_dict:
        return canonicalize_smiles(name_to_smile_dict[name.lower()])
    else:
        try:
            return canonicalize_smiles(name)
        except ValueError as e:
            logging.warning(f"Could not find SMILES for solvent {name}")
            raise ValueError from e


def calculate_solvent_system_representations(
    solvent1: Iterable[str],
    solvent2: Iterable[str],
    solvent1_frac: Iterable[float],
    solvent2_frac: Iterable[float],
) -> np.ndarray:
    name_to_smiles = {
        name.lower(): smiles
        for name, smiles in zip(DENSITY_LIB.name, DENSITY_LIB.smiles)
    }
    s1_smiles = [maybe_name_to_smiles(s, name_to_smiles) for s in solvent1]
    s2_smiles = [maybe_name_to_smiles(s, name_to_smiles) for s in solvent2]
    rep_dict = _get_cosmo_reps(set(s1_smiles + s2_smiles))
    mols_dict = {x: Chem.MolFromSmiles(x) for x in set(s1_smiles + s2_smiles)}
    weights = [
        _get_solvent_weight(s1, s2, f1, f2, mols_dict)
        for s1, s2, f1, f2 in zip(
            s1_smiles, s2_smiles, solvent1_frac, solvent2_frac, strict=True
        )
    ]
    rep_shapes = [v.shape for v in rep_dict.values() if v is not None]
    assert all(s == rep_shapes[0] for s in rep_shapes)
    rep_shape = rep_shapes[0]
    reps = []
    for s1, s2, both_weights in zip(s1_smiles, s2_smiles, weights, strict=True):
        w1, w2 = both_weights
        rep1 = rep_dict.get(s1, np.nan * np.ones(rep_shape))
        rep2 = rep_dict.get(s2, np.nan * np.ones(rep_shape))
        rep = w1 * rep1 + w2 * rep2
        reps.append(rep)
    return np.asarray(reps)
