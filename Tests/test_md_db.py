import os
import tempfile
import threading
import unittest

from sqlmodel import Session, create_engine, select

from DiastereomericResolutions.Helper_funs.job_db import (
    Job,
    complete_job,
    create_md_db,
    get_job,
    register_worker,
)
from DiastereomericResolutions.Molecular_dynamics.md_config import (
    MDConfig,
    MDRuns,
    SingleMDRun,
)


class TestDatabaseConcurrency(unittest.TestCase):
    def setUp(self):
        # Create a temporary file-based SQLite database.
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test.db")
        self.db_url = f"sqlite:///{self.db_path}"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_register_worker_and_get_job(self):
        # Setup a single job.
        jobs = [SingleMDRun(name="test_job", smi1="C", smi2="O")]
        md_config = MDConfig()
        md_runs = MDRuns(md_config, jobs)
        create_md_db(self.db_url, md_runs, force=True)

        # Register a worker and fetch a job.
        worker_id = register_worker("test_worker", "test_machine", self.db_url)
        job = get_job(self.db_url, worker_id)
        self.assertIsNotNone(job, "Expected a job to be fetched.")
        assert job is not None
        self.assertIn("id", job, "Job dictionary should contain an 'id' key.")

        # Complete the job.
        complete_job(
            job["id"], self.db_url, status="completed", stdout="result", stderr=""
        )

        # Verify that the job status is updated in the database.
        engine = create_engine(self.db_url)
        with Session(engine) as session:
            job_db = session.exec(select(Job).where(Job.id == job["id"])).one()
            self.assertEqual(
                job_db.status, "completed", "Job should be marked as completed."
            )

    def test_concurrent_get_job(self):
        """
        Test that concurrent threads each get a unique job.
        """
        num_jobs = 20
        num_threads = 20

        # Create multiple jobs.
        jobs = [
            SingleMDRun(name=f"job_{i}", smi1="C", smi2="O") for i in range(num_jobs)
        ]
        md_config = MDConfig()
        md_runs = MDRuns(md_config, jobs)
        create_md_db(self.db_url, md_runs, force=True)

        job_assignments = {}
        lock = threading.Lock()
        start_barrier = threading.Barrier(num_threads)

        def worker_thread(thread_id):
            worker_id = register_worker(
                f"worker_{thread_id}", f"machine_{thread_id}", self.db_url
            )
            start_barrier.wait()  # Synchronize thread start.
            job = get_job(self.db_url, worker_id)
            if job:
                with lock:
                    job_assignments[thread_id] = (job["id"], worker_id)

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=worker_thread, args=(i,))
            threads.append(t)
            t.start()
        for t in threads:
            t.join()

        # Verify that each thread that got a job received a unique assignment.
        self.assertEqual(
            len(job_assignments), num_threads, "All workers should get a job."
        )
        job_ids = [assignment[0] for assignment in job_assignments.values()]
        self.assertEqual(
            len(set(job_ids)),
            num_threads,
            "Each job must be uniquely assigned.",
        )

    def test_concurrent_get_job_more_threads_than_jobs(self):
        """
        Test concurrent job retrieval when there are more workers than available jobs.
        Only as many workers as available jobs should get an assignment.
        """
        num_jobs = 5
        num_threads = 10

        jobs = [
            SingleMDRun(name=f"job_{i}", smi1="C", smi2="O") for i in range(num_jobs)
        ]
        md_config = MDConfig()
        md_runs = MDRuns(md_config, jobs)
        create_md_db(self.db_url, md_runs, force=True)

        results = {}
        lock = threading.Lock()
        start_barrier = threading.Barrier(num_threads)

        def worker_thread(thread_id):
            worker_id = register_worker(
                f"worker_{thread_id}", f"machine_{thread_id}", self.db_url
            )
            start_barrier.wait()
            job = get_job(self.db_url, worker_id)
            with lock:
                results[thread_id] = job

        threads = []
        for i in range(num_threads):
            t = threading.Thread(target=worker_thread, args=(i,))
            threads.append(t)
            t.start()
        for t in threads:
            t.join()

        # Only 'num_jobs' workers should have received a job.
        assigned = {tid: res for tid, res in results.items() if res is not None}
        self.assertEqual(
            len(assigned),
            num_jobs,
            "Only available jobs should be assigned to workers.",
        )
        job_ids = [res["id"] for res in assigned.values()]
        self.assertEqual(
            len(set(job_ids)),
            num_jobs,
            "Assigned job IDs must be unique.",
        )
