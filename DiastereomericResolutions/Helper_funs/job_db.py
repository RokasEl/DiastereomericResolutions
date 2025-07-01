import datetime
import logging
from sqlite3 import OperationalError
from typing import Literal, Optional

from sqlmodel import (
    Field,
    Relationship,
    Session,
    SQLModel,
    String,
    create_engine,
    select,
    text,
)
from tqdm import tqdm

from ..Molecular_dynamics.md_config import MDConfig, MDRuns, SingleMDRun
from ..Molecular_dynamics.md_engine import MDEngine
from ..Representation.representation_engine import RepresentationEngine
from .db_utils import RetryConfig, retry

default_retry_config = RetryConfig(
    times=10, delay=0.5, max_delay=60.0, exponential=True
)


class Worker(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    machine: str
    status: Literal[
        "running",
        "idle",
        "offline",
    ] = Field(sa_type=String, default="idle")
    last_seen: datetime.datetime = Field(default_factory=datetime.datetime.now)

    # Relationships
    jobs: list["Job"] = Relationship(back_populates="worker")


class Job(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    name: str
    status: str = "pending"  # pending, running, completed, failed, dependent
    started_at: Optional[datetime.datetime] = None
    finished_at: Optional[datetime.datetime] = None
    worker_id: Optional[int] = Field(foreign_key="worker.id", default=None)
    stderr: Optional[str] = Field(default="")  # Added field
    stdout: Optional[str] = Field(default="")  # Added field

    worker: Optional[Worker] = Relationship(back_populates="jobs")


def create_md_db(db_url: str, md_runs: MDRuns, force: bool = False) -> None:
    engine = create_engine(db_url)
    SQLModel.metadata.create_all(engine)
    if force:
        logging.warning("All existing jobs will be overwritten.")
    with Session(engine) as session:
        for job in md_runs.jobs:
            if not force:
                status = _check_md_job_status(job, md_runs.md_config)
            else:
                status = "pending"
            session.add(
                Job(
                    name=job.name,
                    status=status,
                )
            )
        session.commit()


def create_rep_db(db_url: str, job_names: list[str], force: bool = False) -> None:
    engine = create_engine(db_url)
    SQLModel.metadata.create_all(engine)
    if force:
        logging.warning("All existing jobs will be overwritten.")
    with Session(engine) as session:
        for name in tqdm(job_names, desc="Checking job status...", total=len(job_names), ncols=80):
            if not force:
                status = _check_rep_job_status(name)
            else:
                status = "pending"
            session.add(
                Job(
                    name=name,
                    status=status,
                )
            )
        session.commit()


def _check_md_job_status(md_run: SingleMDRun, mdconfig: MDConfig) -> str:
    node = MDEngine(
        smi1=md_run.smi1,
        smi2=md_run.smi2,
        mdconfig=mdconfig,
        name=md_run.name,
    )
    if node.is_completed:
        return "completed"
    else:
        return "pending"


def _check_rep_job_status(name: str) -> str:
    config = MDConfig()
    try:
        frames = MDEngine(smi1="", smi2="", name=name.replace("-rep", ""), mdconfig=config).frames
    except FileNotFoundError:
        return "dependent"
    if len(frames) < 200:
        return "dependent"
    rep_node = RepresentationEngine(name=name, frames=frames)
    if rep_node.is_completed:
        return "completed"
    else:
        return "pending"


@retry(OperationalError, default_retry_config)
def get_job(db_url: str, worker_id: int) -> dict | None:
    engine = create_engine(db_url)
    with Session(engine) as session:
        # Atomically select a pending job
        session.exec(text("BEGIN IMMEDIATE"))  # type: ignore
        job = session.exec(select(Job).where(Job.status == "pending").limit(1)).first()
        if job is None:
            return None

        # Update the job to running within the same transaction
        job.status = "running"
        job.started_at = datetime.datetime.now()
        job.worker_id = worker_id
        session.add(job)
        session.commit()
        return _job_to_dict(job)


def _job_to_dict(job) -> dict:
    """
    Convert a Job object to a dictionary.
    """
    return {
        "id": job.id,
        "name": job.name,
        "status": job.status,
    }


@retry(OperationalError, default_retry_config)
def complete_job(
    job_id: int,
    db_url: str,
    status: str = "completed",
    stderr: str = "",
    stdout: str = "",
):
    engine = create_engine(db_url)
    with Session(engine) as session:
        statement = select(Job).where(Job.id == job_id)
        results = session.exec(statement)
        job = results.one()
        job.status = status
        job.stderr = stderr
        job.stdout = stdout
        job.finished_at = datetime.datetime.now()
        session.add(job)
        session.commit()


@retry(OperationalError, default_retry_config)
def register_worker(name: str, machine: str, db_url: str) -> int:
    engine = create_engine(db_url)
    with Session(engine) as session:
        worker = Worker(name=name, machine=machine)
        session.add(worker)
        session.commit()
        assert worker.id is not None
        return worker.id


@retry(OperationalError, default_retry_config)
def update_worker(
    worker_id: int, status: Literal["running", "idle", "offline"], db_url: str
) -> None:
    engine = create_engine(db_url)
    with Session(engine) as session:
        worker = session.exec(select(Worker).where(Worker.id == worker_id)).one()
        worker.status = status
        worker.last_seen = datetime.datetime.now()
        session.add(worker)
        session.commit()
