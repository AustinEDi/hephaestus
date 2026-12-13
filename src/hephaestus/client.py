"""The small library other programs use to talk to Hephaestus.

    from hephaestus import Client

    with Client("sernet") as hep:
        job_id = hep.submit("echo", "some text")
        job = hep.wait(job_id, timeout=300)
        print(job.status, job.result)

A program only ever submits text and reads results. It never touches the
database or the model directly.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from hephaestus import jobs
from hephaestus.jobs import Job


class Client:
    def __init__(self, program: str, db_path: Optional[os.PathLike] = None):
        if not isinstance(program, str) or not program.strip():
            raise ValueError("program must be a non-empty string")
        self.program = program.strip()
        self._conn = jobs.connect(db_path)

    def submit(
        self,
        task: str,
        text: str,
        params: Optional[Dict[str, Any]] = None,
        priority: int = 0,
        no_cache: bool = False,
    ) -> int:
        """Queue a job and return its id straight away.

        no_cache=True keeps this job's result out of the cache, and never
        serves it from the cache. Use it for sensitive content.
        """
        return jobs.submit(
            self._conn, self.program, task, text, params, priority, no_cache
        )

    def submit_compare(
        self,
        text_a: str,
        text_b: str,
        params: Optional[Dict[str, Any]] = None,
        priority: int = 0,
        no_cache: bool = False,
    ) -> int:
        """Queue a `compare` job for two documents and return its id."""
        from hephaestus import reader

        return self.submit(
            "compare", reader.join_for_compare(text_a, text_b), params,
            priority, no_cache,
        )

    def get(self, job_id: int) -> Optional[Job]:
        """The job as it is right now, or None if there is no such job."""
        return jobs.get(self._conn, job_id)

    def wait(
        self,
        job_id: int,
        timeout: Optional[float] = None,
        poll: float = 0.5,
    ) -> Job:
        """Block until the job is done or failed, then return it.

        Raises KeyError for an unknown job and TimeoutError if the job is
        still unfinished after `timeout` seconds (None waits forever).
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            job = self.get(job_id)
            if job is None:
                raise KeyError(f"no job {job_id}")
            if job.status in (jobs.DONE, jobs.FAILED):
                return job
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"job {job_id} not finished after {timeout}s")
            time.sleep(poll)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
