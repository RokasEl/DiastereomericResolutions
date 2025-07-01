from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class MDConfig:
    target_temp: float = 500
    forcefield_name: str = "openff-2.0.0.offxml"
    equilibration_dt: float = 0.25
    equilibration_steps: int = 10_000
    production_dt: float = 0.5
    production_steps: int = 2_000_000
    save_interval_fs: int = 5000

    def as_dict(self):
        return self.__dict__


@dataclass
class SingleMDRun:
    name: str
    smi1: str
    smi2: str

    def as_dict(self):
        return self.__dict__


@dataclass
class MDRuns:
    md_config: MDConfig
    jobs: list[SingleMDRun]

    def as_dict(self):
        return {
            "md_config": self.md_config.as_dict(),
            "jobs": [job.as_dict() for job in self.jobs],
        }

    def to_yaml(self, path: str | Path):
        with open(path, "w") as f:
            yaml.dump(self.as_dict(), f, default_flow_style=False, indent=4)

    @classmethod
    def from_yaml(cls, path: str | Path):
        with open(path) as f:
            data = yaml.safe_load(f)
        md_config = MDConfig(**data["md_config"])
        jobs = [SingleMDRun(**job) for job in data["jobs"]]
        return cls(md_config, jobs)
