from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class MolecularRepresentation:
    manybody_rep: np.ndarray # num_atoms, num_channels, num_bins
    onebody_rep: np.ndarray # num_atoms, num_channels
    N_channels: int
    N_onebody_channels: int
    N_heavy_ats: int
    heavy_atom_indices: np.ndarray
    mask:np.ndarray|None = None

    @property
    def full_rep(self):
        manybody_flat_bins = self.manybody_rep.reshape(self.N_heavy_ats, -1)
        return np.concatenate([self.onebody_rep, manybody_flat_bins], axis=-1)

    def to_npz(self, path: str | Path) -> None:
        np.savez(path, **self.__dict__)

    @classmethod
    def from_npz(cls, path: str | Path) -> "MolecularRepresentation":
        data = np.load(path, allow_pickle=True)
        return cls(**data)

    def pad(self, max_num_heavy_atoms:int):
        to_pad = max_num_heavy_atoms - self.N_heavy_ats
        self.N_heavy_ats = max_num_heavy_atoms
        if to_pad < 0:
            raise ValueError("Cannot pad to a smaller size")
        else:
            self.manybody_rep = np.pad(self.manybody_rep, ((0, to_pad), (0, 0), (0, 0)))
            self.onebody_rep = np.pad(self.onebody_rep, ((0, to_pad), (0, 0)))
            self.mask = np.ones(max_num_heavy_atoms)
            self.mask[:self.N_heavy_ats] = 0
