from pathlib import Path

import ase
import h5py
import znh5md
import zntrack

from ..Helper_funs.utils import configure_logging
from .md_config import MDConfig


class MDEngine(zntrack.Node):
    smi1: str = zntrack.params()  # type: ignore
    smi2: str = zntrack.params()  # type: ignore

    frames_path: Path = zntrack.outs_path(zntrack.nwd / "frames.h5")  # type: ignore
    log_path: Path = zntrack.outs_path(zntrack.nwd / "run.log")  # type: ignore
    mdconfig: MDConfig = zntrack.deps()  # type: ignore

    @property
    def is_completed(self) -> bool:
        try:
            num_frames = len(self.frames)
            expected_num_frames = (
                self.mdconfig.production_steps * self.mdconfig.production_dt
            ) // self.mdconfig.save_interval_fs
            return num_frames == expected_num_frames
        except FileNotFoundError:
            return False

    @property
    def frames(self) -> list[ase.Atoms]:
        # see https://zincware.github.io/ZnTrack/node_details.html#node-state
        with self.state.fs.open(self.frames_path, "rb") as f:
            with h5py.File(f) as h5f:
                return znh5md.IO(file_handle=h5f)[:]  # type: ignore

    def run(self) -> None:
        from .md_core import run_pair_conformer_generation

        self.frames_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        configure_logging(self.log_path)
        if self.name is None:
            name = f"{self.smi1}_{self.smi2}"
        else:
            name = self.name
        run_pair_conformer_generation(
            self.smi1, self.smi2, self.frames_path, simulation_name=name
        )
