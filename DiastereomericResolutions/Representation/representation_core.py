import ase
import numpy as np

from DiastereomericResolutions.Representation.molecular_representation import (
    MolecularRepresentation,
)

from ..Helper_funs.mopac_funs import (
    compute_partial_charges,
    pm7_compute_bonds,
)
from . import PERIODIC_TABLE_PROPS
from .weighted_rdf import gen_weighted_rdf

np.set_printoptions(linewidth=500)


def compute_dist_matrix(coords):
    return np.linalg.norm(coords[np.newaxis] - coords[:, np.newaxis], axis=-1)


def compute_mean_and_std(x, p):
    mean = np.sum(x * p, axis=0)
    std = np.sum(p * (x - mean) ** 2, axis=0) ** (1 / 2.0)
    return mean, std


def gen_bonds(atom_props, bond_props, dist, cutoff=1.0):
    (chg, sp, ppx, ppy, ppz, dpx2_y2, dpxz, dpz2, dpyz, dpxy) = atom_props.T

    (sp, ppx, ppy, ppz, dpx2_y2, dpxz, dpz2, dpyz, dpxy) = (
        sp / 2.0,
        ppx / 6.0,
        ppy / 6.0,
        ppz / 6.0,
        dpx2_y2 / 10.0,
        dpxz / 10.0,
        dpz2 / 10.0,
        dpyz / 10.0,
        dpxy / 10.0,
    )
    coulomb = chg[:, np.newaxis] * chg[np.newaxis]

    pp = ppx + ppy + ppz
    dp = dpx2_y2 + dpxz + dpz2 + dpyz + dpxy

    ats = np.append(chg[:, np.newaxis], sp[:, np.newaxis], axis=-1)
    ats = np.append(ats, pp[:, np.newaxis], axis=-1)
    ats = np.append(ats, dp[:, np.newaxis], axis=-1)

    s_ovl = sp[:, np.newaxis] * sp[np.newaxis]
    p_ovl = pp[:, np.newaxis] * pp[np.newaxis]
    d_ovl = dp[:, np.newaxis] * dp[np.newaxis]

    coulomb = coulomb[:, :, np.newaxis]
    s_ovl = s_ovl[:, :, np.newaxis]
    p_ovl = p_ovl[:, :, np.newaxis]
    d_ovl = d_ovl[:, :, np.newaxis]
    bond_long = np.append(coulomb, s_ovl, axis=-1)
    bond_long = np.append(bond_long, p_ovl, axis=-1)
    bond_long = np.append(bond_long, d_ovl, axis=-1)

    mask = np.where(dist <= np.zeros(dist.shape))[0]

    cut_fun = np.zeros(dist.shape)

    cut_fun[mask] = (
        1.0 / (1.0 + dist[mask]) * (1.0 + np.cos(np.pi * dist[mask] / cutoff)) / 2.0
    )
    bond_long = bond_long * cut_fun[:, :, np.newaxis]

    sigma_short = np.sum(bond_props[:, :, :9], axis=-1)[:, :, np.newaxis]
    pi_short = np.sum(bond_props[:, :, 9:13], axis=-1)[:, :, np.newaxis]
    delta_short = np.sum(bond_props[:, :, 13:], axis=-1)[:, :, np.newaxis]

    bond_short = np.append(sigma_short, pi_short, axis=-1)
    bond_short = np.append(bond_short, delta_short, axis=-1)
    bonds = np.append(bond_short, bond_long, axis=-1)
    return bonds, ats


def compute_molecular_representation(
    snapshots: list[ase.Atoms],
    scratch: str = "./",
    debug: bool = False,
    energy_weighting: bool = False,
    nbins: int = 160,
    min_d: float = 0.7,
    max_d: float = 8.0,
    four_body_term: bool = False,
) -> MolecularRepresentation:
    Bc = 0.008314463
    temprature = 500
    N_dims = 21
    if four_body_term:
        N_dims += 7
    N_dims2 = 7

    n_snapshots = len(list(snapshots))

    heavy_ats = np.where(1 != snapshots[0].get_atomic_numbers())[0]
    rep = np.zeros((int(n_snapshots), len(heavy_ats), N_dims, nbins))
    at_rep = np.zeros((int(n_snapshots), len(heavy_ats), N_dims2))

    energies = []

    for i, atoms in enumerate(snapshots):
        atoms: ase.Atoms
        pos = atoms.get_positions()
        Z = atoms.get_atomic_numbers()
        periodic_table_props = np.asarray([PERIODIC_TABLE_PROPS[a] for a in Z])
        atom_props = np.asarray(
            [Z, periodic_table_props[:, 0], periodic_table_props[:, 1]]
        ).T

        *onebody_atom_props, e_qm = compute_partial_charges(
            Z, pos, scratch=scratch, debug=debug
        )
        energies.append(e_qm)
        bond_props = pm7_compute_bonds(Z, pos, scratch=scratch, debug=debug)

        elc_props = np.asarray(onebody_atom_props).T

        dists = compute_dist_matrix(pos)
        bond_props, elc_props = gen_bonds(elc_props, bond_props, dists, cutoff=max_d)
        atom_props = np.append(atom_props, elc_props, axis=-1)
        many_body_rep = gen_weighted_rdf(
            dists,
            bond_props,
            nbins=nbins,
            min_d=min_d,
            max_d=max_d,
            four_body_term=four_body_term,
        )

        at_rep[i] = atom_props[heavy_ats]
        rep[i] = many_body_rep[heavy_ats]

    if energy_weighting:
        energies = np.asarray(energies)
        p = energies - energies.min()
        const = Bc * temprature
        p = np.exp(-p / const)
        p = p / p.sum()
    else:
        p = np.ones(len(rep)) / len(rep)

    rep_mean, rep_std = compute_mean_and_std(
        np.asarray(rep), p[:, np.newaxis, np.newaxis, np.newaxis]
    )
    at_rep_mean, at_rep_std = compute_mean_and_std(
        np.asarray(at_rep), p[:, np.newaxis, np.newaxis]
    )
    rep_out = np.append(rep_mean, rep_std, axis=1)
    at_rep_out = np.append(at_rep_mean, at_rep_std, axis=1)

    mol_rep = MolecularRepresentation(
        manybody_rep=rep_out,
        onebody_rep=at_rep_out,
        N_channels=N_dims,
        N_onebody_channels=N_dims2,
        N_heavy_ats=len(heavy_ats),
        heavy_atom_indices=heavy_ats,
    )
    return mol_rep
