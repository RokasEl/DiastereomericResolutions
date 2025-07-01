from pathlib import Path

import ase
import zntrack

from ..Helper_funs.utils import configure_logging
from .molecular_representation import MolecularRepresentation


class RepresentationEngine(zntrack.Node):
    frames: list[ase.Atoms] = zntrack.deps()  # type: ignore
    rep_path: Path = zntrack.outs_path(zntrack.nwd / "rep.npz")  # type: ignore
    log_path: Path = zntrack.outs_path(zntrack.nwd / "run.log")  # type: ignore

    @property
    def is_completed(self) -> bool:
        try:
            _ = self.representation
            return True
        except FileNotFoundError:
            return False

    @property
    def representation(self) -> MolecularRepresentation:
        return MolecularRepresentation.from_npz(self.rep_path)

    def run(self) -> None:
        from .representation_core import compute_molecular_representation

        self.rep_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        configure_logging(self.log_path)
        compute_molecular_representation(
            self.frames, scratch=self.rep_path.parent.expanduser().as_posix()
        ).to_npz(self.rep_path)
