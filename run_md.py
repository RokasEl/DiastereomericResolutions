import concurrent.futures as cf
import datetime
import logging
import os
import socket
import subprocess
import sys
import time

from typer import Argument, Typer

from DiastereomericResolutions.Helper_funs.db_utils import _get_needed_pairs_from_file
from DiastereomericResolutions.Helper_funs.job_db import (
    complete_job,
    create_md_db,
    get_job,
    register_worker,
    update_worker,
)
from DiastereomericResolutions.Helper_funs.utils import configure_logging, get_alias
from DiastereomericResolutions.main.molecule_db import MoleculeDatabase
from DiastereomericResolutions.Molecular_dynamics.md_config import (
    MDConfig,
    MDRuns,
    SingleMDRun,
)
from DiastereomericResolutions.Molecular_dynamics.md_engine import MDEngine

app = Typer()


def _get_md_runs(
    md_config: MDConfig,
    needed_pairs: set,
    molecule_db: MoleculeDatabase,
) -> MDRuns:
    jobs = []
    name_format = "{:04d}-{:04d}"
    name_mirror_format = "{:04d}-{:04d}-mirrored"
    for reactant_id, sep_id in needed_pairs:
        reactant = molecule_db[reactant_id]
        reactant_mirrored = get_alias(reactant)
        separator = molecule_db[sep_id]
        jobs.append(
            SingleMDRun(name_format.format(reactant_id, sep_id), reactant, separator)
        )
        jobs.append(
            SingleMDRun(
                name_mirror_format.format(reactant_id, sep_id),
                reactant_mirrored,
                separator,
            )
        )
    return MDRuns(md_config, jobs)


@app.command()
def create_md_jobs(
    data_paths: list[str] = Argument(..., help="Paths to the input CSV data files."),
    mol_db_path: str = "./molecules.db",
    md_db_path: str = "sqlite:///md.db",
    force: bool = False,
):
    """
    Create parameters and database for the MD jobs from the input CSV data files.
    """
    configure_logging()
    db = MoleculeDatabase(mol_db_path)

    needed_pairs = set()
    for data_path in data_paths:
        pairs_from_file = _get_needed_pairs_from_file(data_path, db)
        needed_pairs.update(pairs_from_file)
    logging.info(f"Found {len(needed_pairs)} pairs to run.")

    md_config = MDConfig()
    params = _get_md_runs(md_config, needed_pairs, db)
    params.to_yaml("md_runs.yaml")

    create_md_db(md_db_path, params, force)
    subprocess.check_call(["dvc", "add", mol_db_path])
    subprocess.check_call(["dvc", "add", "md_runs.yaml"])
    md_db_posix = md_db_path.replace("sqlite:///", "")
    subprocess.check_call(["dvc", "add", md_db_posix])


@app.command()
def run_single_md_job(
    job_name: str,
):
    """
    Run a single MD job in a separate process.
    """
    configure_logging()
    md_runs = MDRuns.from_yaml("md_runs.yaml")
    job_map = {job.name: job for job in md_runs.jobs}
    md_run = job_map.get(job_name)
    if md_run is None:
        logging.error(f"Job {job_name} not found in md_runs.yaml")
        raise SystemExit(1)
    eng = MDEngine(
        smi1=md_run.smi1,
        smi2=md_run.smi2,
        mdconfig=md_runs.md_config,
        name=md_run.name,
    )
    eng.run()


@app.command()
def run_needed_md(
    jobs: int = 1,
    omm_num_threads: int = 1,
    timeout: int = 60,  # 1 minute wait time for new jobs
    db_path: str = "sqlite:///md.db",
):
    """
    Spawn worker threads that launch MD jobs as separate processes.
    """
    configure_logging()
    os.environ["OPENMM_CPU_THREADS"] = str(omm_num_threads)
    workers = {}

    def worker_func(timeout=timeout):
        machine = socket.gethostname()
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
                print([sys.executable, __file__, "run-single-md-job", job_name])
                result = subprocess.run(
                    [sys.executable, __file__, "run-single-md-job", job_name],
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
