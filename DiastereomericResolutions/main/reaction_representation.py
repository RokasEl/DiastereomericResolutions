from dataclasses import dataclass

import numpy as np

from DiastereomericResolutions.Representation.molecular_representation import (
    MolecularRepresentation,
)


@dataclass
class ReactionRep:
    name: str
    reactant_sep_rep: MolecularRepresentation | None
    reactant_sep_mirrored_rep: MolecularRepresentation | None
    solvent_rep: np.ndarray | None

    def validate(self) -> tuple[bool, str]:
        """
        Check if the reaction representation is valid.
        Return reason of failure if not valid.
        """
        if self.reactant_sep_rep is None:
            return False, "Reactant-separator representation is None"
        if self.reactant_sep_mirrored_rep is None:
            return False, "Reactant-separator mirrored representation is None"
        if self.solvent_rep is None:
            return False, "Solvent representation is None"
        return True, "Valid"

    def pad(self, max_atoms: int) -> None:
        """
        Pad the representations to the same length
        """
        assert (
            self.reactant_sep_rep is not None
            and self.reactant_sep_mirrored_rep is not None
        )
        self.reactant_sep_rep.pad(max_atoms)
        self.reactant_sep_mirrored_rep.pad(max_atoms)
