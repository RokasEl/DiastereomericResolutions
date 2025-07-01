"""
This module contains the legacy implementation for calculating the atomic representations.
Here for testing purposes, to ensure correctness of the new implementation.
"""

import numpy as np


def gen_weighted_rdf(
    distance_matrix: np.ndarray,
    at_props: np.ndarray,
    bond_properties: np.ndarray,
    all_atoms_distances: np.ndarray,
    specific_idx: int | None = None,
    nbins: int = 30,
    min_d: float = 1,
    max_d: float = 8,
    four_body_term: bool = False,
):
    eta = 1e-6

    def rbf(d, min_d, max_d, nbins):
        x = np.linspace(min_d, max_d, nbins)
        w = 2 * (x[1] - x[0])
        # s = 1/(2.*w[:,np.newaxis]**2 + w[np.newaxis]**2)
        # prefac =  (2 / (w[:,np.newaxis] * w[np.newaxis]*(1./w[:,np.newaxis]**2 + 1./w[np.newaxis]**2 )))**(1/2)
        s = 1.0 / (2 * (w**2))
        prefac = 1.0 / (np.pi ** (1 / 2.0) * w)

        f = lambda y: prefac * np.exp(-(s * (x - y) ** 2))
        return f(d)

    diag = 1 - np.eye(len(distance_matrix))

    cutoff = np.where(distance_matrix < max_d, 1.0, 0.0)

    radial_distr = rbf(np.expand_dims(distance_matrix, axis=-1), min_d, max_d, nbins)

    out_rad = (
        np.expand_dims(np.expand_dims(diag, axis=-1), axis=-1)
        * np.expand_dims(bond_properties, axis=-1)
        * np.expand_dims(np.expand_dims(cutoff, axis=-1), axis=-1)
        * np.expand_dims(radial_distr, axis=-2)
    )
    out_rad = out_rad.sum(1)

    diag = diag[np.newaxis] * diag[:, np.newaxis] * diag[:, :, np.newaxis]
    x = distance_matrix[:, np.newaxis] * distance_matrix[:, :, np.newaxis]
    x[np.where(x == 0)] = 1e-6

    y = (
        distance_matrix[:, np.newaxis] ** 2
        + distance_matrix[:, :, np.newaxis] ** 2
        - distance_matrix[np.newaxis] ** 2
    )

    cos_ang = y / (2 * x)
    sin_ang = np.sqrt(eta + 1 - cos_ang**2)

    cut_ang = np.sqrt(
        cutoff[np.newaxis] * cutoff[:, np.newaxis] * cutoff[:, :, np.newaxis]
    )

    cos_ang = cos_ang * cut_ang * diag
    sin_ang = sin_ang * cut_ang * diag

    at_overlap = (
        bond_properties[np.newaxis]
        * bond_properties[:, np.newaxis]
        * bond_properties[:, :, np.newaxis]
    )  # * np.expand_dims( cut_ang, axis=-1)

    out_sin_ang = radial_distr[:, :, np.newaxis] * np.expand_dims(sin_ang, axis=-1)
    out_sin_ang = np.expand_dims(out_sin_ang, axis=-2) * np.expand_dims(
        at_overlap, axis=-1
    )
    out_sin_ang = out_sin_ang.sum(1).sum(1)
    out_cos_ang = radial_distr[:, :, np.newaxis] * np.expand_dims(cos_ang, axis=-1)
    out_cos_ang = np.expand_dims(out_cos_ang, axis=-2) * np.expand_dims(
        at_overlap, axis=-1
    )
    out_cos_ang = out_cos_ang.sum(1).sum(1)
    print(out_rad.shape, out_cos_ang.shape, out_sin_ang.shape)
    out = np.append(out_rad, out_cos_ang, axis=1)
    out = np.append(out, out_sin_ang, axis=1)

    # Four body term for chirality.
    if four_body_term:
        four_atoms_props = []
        for i in range(all_atoms_distances.shape[0]):
            vectors_from_atom_i = all_atoms_distances[i]
            # only consider atoms within cutoff distance
            idcs = np.where(
                (0 < distance_matrix[i, :]) & (distance_matrix[i, :] < max_d)
            )[0]
            cross_products = np.cross(
                vectors_from_atom_i[:, np.newaxis], vectors_from_atom_i[np.newaxis]
            )

            # sum over overlaps, dot with fourth atom
            four_term = 0
            for j in idcs:
                for k in idcs:
                    if k == j:
                        continue
                    for idx in idcs:
                        if idx == k or idx == j:
                            continue
                        tmp = (
                            bond_properties[i, j]
                            * bond_properties[i, k]
                            * bond_properties[i, idx]
                            * bond_properties[j, k]
                            * bond_properties[j, idx]
                            * bond_properties[k, idx]
                        )
                        tmp = radial_distr[i, j] * np.expand_dims(tmp, -1)
                        cross_dot = np.dot(
                            cross_products[j, k], vectors_from_atom_i[idx]
                        )
                        cross_norm = (
                            cross_dot
                            / distance_matrix[i, j]
                            / distance_matrix[i, k]
                            / distance_matrix[i, idx]
                        )
                        four_term += tmp * cross_norm
            four_atoms_props.append(four_term)

        four_atoms_props = np.asarray(four_atoms_props)
        out = np.append(out, four_atoms_props, axis=1)

    out = out[specific_idx]
    at_props = at_props[specific_idx]

    return out, at_props
