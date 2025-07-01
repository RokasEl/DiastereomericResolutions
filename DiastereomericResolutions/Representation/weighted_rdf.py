import numpy as np


def gen_weighted_rdf(
    distance_matrix: np.ndarray,
    bond_properties: np.ndarray,
    nbins: int = 30,
    min_d: float = 1.0,
    max_d: float = 8.0,
    four_body_term: bool = False,
) -> np.ndarray:
    if four_body_term:
        raise NotImplementedError(
            "Four body term was not used in the paper. Only ever used for testing."
        )

    eta = 1e-6

    def rbf(d: np.ndarray, min_d: float, max_d: float, nbins: int) -> np.ndarray:
        x = np.linspace(min_d, max_d, nbins)
        w = 2 * (x[1] - x[0])
        s = 1.0 / (2 * w**2)
        prefac = 1.0 / (np.sqrt(np.pi) * w)
        return prefac * np.exp(-s * (x - d) ** 2)

    diag = 1 - np.eye(distance_matrix.shape[0], dtype=distance_matrix.dtype)
    cutoff = np.where(distance_matrix < max_d, 1.0, 0.0)
    radial_distr = rbf(distance_matrix[..., None], min_d, max_d, nbins)

    # Radial term
    out_rad = (
        diag[..., None, None]
        * bond_properties[..., None]
        * cutoff[..., None, None]
        * radial_distr[:, :, None, :]
    ).sum(axis=1)

    # Angular terms
    diag3 = diag[None, :, :] * diag[:, None, :] * diag[:, :, None]
    x = distance_matrix[:, None] * distance_matrix[:, :, None]
    x[x == 0] = eta
    distance_matrix_squared = distance_matrix**2
    y = (
        distance_matrix_squared[:, None]
        + distance_matrix_squared[..., None]
        - distance_matrix_squared[None]
    )
    cos_ang = y / (2 * x)
    sin_ang = np.sqrt(1 + eta - cos_ang**2)
    cut_ang = np.sqrt(cutoff[None, :, :] * cutoff[:, None, :] * cutoff[:, :, None])
    cos_ang *= cut_ang * diag3
    sin_ang *= cut_ang * diag3

    at_overlap = (
        bond_properties[None, :, :]
        * bond_properties[:, None, :]
        * bond_properties[:, :, None]
    )

    out_cos_ang = (
        (radial_distr[:, :, None] * cos_ang[..., None])[..., None, :]
        * at_overlap[..., None]
    ).sum(axis=(1, 2))
    out_sin_ang = (
        (radial_distr[:, :, None] * sin_ang[..., None])[..., None, :]
        * at_overlap[..., None]
    ).sum(axis=(1, 2))

    out = np.concatenate((out_rad, out_cos_ang, out_sin_ang), axis=1)

    return out
