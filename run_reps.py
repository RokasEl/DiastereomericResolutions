import concurrent.futures as cf
import datetime
import logging
import socket
import subprocess
import sys
import time

from typer import Argument, Typer

from DiastereomericResolutions.Helper_funs.db_utils import _get_needed_pairs_from_file
from DiastereomericResolutions.Helper_funs.job_db import (
    complete_job,
    create_rep_db,
    get_job,
    register_worker,
    update_worker,
)
from DiastereomericResolutions.Helper_funs.utils import configure_logging
from DiastereomericResolutions.main.molecule_db import MoleculeDatabase
from DiastereomericResolutions.Molecular_dynamics.md_config import (
    MDConfig,
)
from DiastereomericResolutions.Molecular_dynamics.md_engine import MDEngine
from DiastereomericResolutions.Representation.representation_engine import (
    RepresentationEngine,
)

app = Typer()


@app.command()
def create_rep_jobs(
    data_paths: list[str] = Argument(..., help="Paths to the input CSV data files."),
    mol_db_path: str = "./molecules.db",
    rep_db_path: str = "sqlite:///rep.db",
    force: bool = False,
):
    """
    Create parameters and database for the rep jobs from the input CSV data files.
    """
    configure_logging()
    db = MoleculeDatabase(mol_db_path)

    needed_pairs = set()
    for data_path in data_paths:
        pairs_from_file = _get_needed_pairs_from_file(data_path, db)
        needed_pairs.update(pairs_from_file)
    logging.info(f"Found {len(needed_pairs)} pairs to run.")

    job_names = [
        f"{reactant_id:04d}-{sep_id:04d}-rep" for reactant_id, sep_id in needed_pairs
    ]
    job_names_mirrored = [
        f"{reactant_id:04d}-{sep_id:04d}-mirrored-rep"
        for reactant_id, sep_id in needed_pairs
    ]
    job_names.extend(job_names_mirrored)
    create_rep_db(rep_db_path, job_names, force)
    subprocess.check_call(["dvc", "add", mol_db_path])
    rep_db_posix = rep_db_path.replace("sqlite:///", "")
    subprocess.check_call(["dvc", "add", rep_db_posix])


@app.command()
def run_single_rep_job(
    job_name: str,
):
    """
    Run a single rep generation job in a separate process.
    """
    assert job_name.endswith("-rep")
    md_job_name = job_name.replace("-rep", "")
    config = MDConfig()
    eng = MDEngine(
        smi1="",
        smi2="",
        mdconfig=config,
        name=md_job_name,
    )
    rep = RepresentationEngine(name=job_name, frames=eng.frames)
    rep.run()


@app.command()
def run_needed_rep(
    jobs: int = 1,
    timeout: int = 60,  # 1 minute wait time for new jobs
    db_path: str = "sqlite:///rep.db",
):
    """
    Spawn worker threads that launch rep generation jobs as separate processes.
    """
    configure_logging()
    logging.info(f"Starting {jobs} workers.")
    workers = {}

    def worker_func(timeout=timeout):
        machine = socket.gethostname()
        logging.info(f"Trying to register worker on {machine}")
        worker_id = register_worker("job_runner", machine, db_url=db_path)
        workers[worker_id] = None
        logging.info(f"Worker {worker_id} registered on {machine}")
        last_seen = datetime.datetime.now()
        while True:
            job_dict = get_job(db_path, worker_id)
            if job_dict is None:
                remaining_seconds = (
                    timeout - (datetime.datetime.now() - last_seen).seconds
                )
                if remaining_seconds <= 0:
                    logging.info("Timeout reached - exiting.")
                    break
                time.sleep(5)
                logging.info(
                    "No more job found"
                    f" - sleeping until closing in {remaining_seconds} seconds"
                )
                continue
            last_seen = datetime.datetime.now()

            job_name = job_dict["name"]
            update_worker(worker_id, "running", db_path)
            logging.info(f"Starting job: {job_name}")
            try:
                print([sys.executable, __file__, "run-single-rep-job", job_name])
                result = subprocess.run(
                    [sys.executable, __file__, "run-single-rep-job", job_name],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                status = "completed" if result.returncode == 0 else "failed"
                stdout = result.stdout
                stderr = result.stderr
                logging.info(f"Job {job_name} completed successfully.")
            except subprocess.CalledProcessError as e:
                logging.error(f"Job {job_name} failed: {e}")
                status = "failed"
                stdout = e.stdout
                stderr = e.stderr
                logging.error(f"Traceback:\n{e.stderr}")
            complete_job(job_dict["id"], db_path, status, stderr, stdout)
            update_worker(worker_id, "idle", db_path)

    with cf.ThreadPoolExecutor(max_workers=jobs) as executor:
        futures = [executor.submit(worker_func) for _ in range(jobs)]
        for future in cf.as_completed(futures):
            future.result()


if __name__ == "__main__":
    app()
