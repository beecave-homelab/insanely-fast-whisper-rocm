"""In-process WebUI job execution independent of Gradio client connections."""

from __future__ import annotations

import logging
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from queue import Empty, Queue
from typing import Literal

from insanely_fast_whisper_rocm.core.errors import TranscriptionCancelledError
from insanely_fast_whisper_rocm.utils import constants

logger = logging.getLogger(__name__)
# Both the existing Gradio API and the browser worker use the same GPU slot.
TRANSCRIPTION_SLOT = threading.Lock()
_ACTIVE = ("queued", "running")
# Grace for Gradio post-processing an already-returned terminal snapshot.
_CLEANUP_GRACE_SECONDS = 60
_OWNER = re.compile(r"[0-9a-f]{64}")
JobState = Literal["queued", "running", "completed", "failed", "cancelled"]
JobOutputs = tuple[object, ...]


def valid_owner(owner: object) -> bool:
    """Validate the syntax of an opaque browser capability.

    Args:
        owner: Candidate capability received from the browser.

    Returns:
        Whether the value is a 256-bit hexadecimal string.
    """
    return isinstance(owner, str) and _OWNER.fullmatch(owner) is not None


@dataclass(frozen=True)
class JobSnapshot:
    """Immutable view of the latest job owned by a browser."""

    job_id: str
    revision: int
    state: JobState
    status: str
    progress: float | None
    outputs: JobOutputs | None
    cancellation_requested: bool

    @property
    def version(self) -> str:
        """Unique revision identifier, including the job identity."""
        return f"{self.job_id}:{self.revision}"


@dataclass
class _Job:
    job_id: str
    output_dir: Path
    preserve_outputs: bool
    state: JobState = "queued"
    status: str = "Preparing uploaded files..."
    progress: float | None = None
    revision: int = 0
    outputs: JobOutputs | None = None
    terminal_at: float | None = None
    cancellation: threading.Event = field(default_factory=threading.Event)

    def snapshot(self) -> JobSnapshot:
        """Copy the current record while the registry lock is held.

        Returns:
            A snapshot of the job record.
        """
        return JobSnapshot(
            self.job_id,
            self.revision,
            self.state,
            self.status,
            self.progress,
            self.outputs,
            self.cancellation.is_set(),
        )


class JobProgress:
    """Progress tracker implementing the WebUI handler's cancellation protocol."""

    def __init__(
        self,
        cancellation: threading.Event,
        report: Callable[[float | None, str | None], None],
    ) -> None:
        """Bind a cancellation event and progress reporter.

        Args:
            cancellation: Cooperative cancellation event for this job only.
            report: Callback storing status and progress in the registry.
        """
        self._cancellation = cancellation
        self._report = report
        self._failed = False

    @property
    def cancelled(self) -> bool:
        """Whether the browser explicitly requested cancellation."""
        return self._cancellation.is_set()

    @property
    def failed(self) -> bool:
        """Whether the request completed without any successful file."""
        return self._failed

    def mark_failed(self) -> None:
        """Record a failure independently of user-facing status wording."""
        self._failed = True

    def __call__(
        self, progress_value: float | None = None, *, desc: str | None = None
    ) -> None:
        """Report progress even if no browser is listening."""
        self._report(progress_value, desc)


Work = Callable[[list[str], Path, JobProgress], JobOutputs]


class JobRegistry:
    """One bounded, serial browser job queue for a running WebUI instance.

    Ownership is a high-entropy capability, not a Gradio session hash.
    Only the most recent job for each browser is retained. The registry is
    intentionally process-local, so browser reconnects survive but server
    restarts do not.
    """

    def __init__(
        self,
        output_root: Path,
        *,
        retention_seconds: float = 3600,
        max_active: int = 8,
        max_retained: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize a bounded registry and its lazy worker queue.

        Args:
            output_root: Server-controlled directory for isolated job outputs.
            retention_seconds: Maximum age of a terminal record.
            max_active: Maximum queued and running jobs.
            max_retained: Maximum number of terminal records.
            clock: Monotonic time source (injectable for tests).
        """
        self.output_root = output_root
        self.retention_seconds = retention_seconds
        self.max_active = max_active
        self.max_retained = max_retained
        self._clock = clock
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._pending_cleanup: list[tuple[float, Path]] = []
        self._queue: Queue[Callable[[], None]] = Queue()
        self._worker: threading.Thread | None = None

    def _discard(self, owner: str) -> None:
        job = self._jobs.pop(owner)
        if not job.preserve_outputs:
            # The last poll can already be copying files into Gradio's cache.
            # Remove UI ownership immediately, but allow that copy to finish.
            self._pending_cleanup.append((
                self._clock() + _CLEANUP_GRACE_SECONDS,
                job.output_dir,
            ))

    def _prune(self) -> None:
        now = self._clock()
        pending = []
        for due_at, directory in self._pending_cleanup:
            if due_at > now:
                pending.append((due_at, directory))
                continue
            try:
                shutil.rmtree(directory)
            except FileNotFoundError:
                pass
            except OSError:
                # Keep failed cleanup in the capacity budget and retry.
                logger.warning(
                    "Failed to remove a temporary job directory", exc_info=True
                )
                pending.append((now + _CLEANUP_GRACE_SECONDS, directory))
        self._pending_cleanup = pending
        terminal = sorted(
            (
                (job.terminal_at, owner)
                for owner, job in self._jobs.items()
                if job.terminal_at is not None
            )
        )
        for finished_at, owner in terminal:
            if now - finished_at >= self.retention_seconds:
                self._discard(owner)
        remaining = [owner for _, owner in terminal if owner in self._jobs]
        for owner in remaining[: max(0, len(remaining) - self.max_retained)]:
            self._discard(owner)

    def get(self, owner: object) -> JobSnapshot | None:
        """Get only the capability holder's record.

        Args:
            owner: Browser capability.

        Returns:
            The latest snapshot or None if no owned job is retained.
        """
        if not valid_owner(owner):
            return None
        assert isinstance(owner, str)
        with self._lock:
            self._prune()
            job = self._jobs.get(owner)
            return job.snapshot() if job else None

    def cancel(self, owner: object) -> bool:
        """Request cooperative cancellation without involving Gradio.

        Args:
            owner: Browser capability for the job to cancel.

        Returns:
            Whether a queued or running job received the request.
        """
        if not valid_owner(owner):
            return False
        assert isinstance(owner, str)
        with self._lock:
            job = self._jobs.get(owner)
            if job is None or job.state not in _ACTIVE:
                return False
            job.cancellation.set()
            job.revision += 1
            job.status = "Cancellation requested; waiting for a safe checkpoint."
            return True

    def _finish(
        self,
        job: _Job,
        state: JobState,
        status: str,
        outputs: JobOutputs | None = None,
    ) -> None:
        with self._lock:
            job.state = state
            job.status = status
            job.outputs = outputs
            job.terminal_at = self._clock()
            job.revision += 1
            self._prune()

    def _report(self, job: _Job, progress: float | None, status: str | None) -> None:
        with self._lock:
            if job.state != "running" or job.cancellation.is_set():
                return
            if progress is not None:
                job.progress = min(max(progress, 0), 1)
            if status:
                job.status = status
            job.revision += 1

    def _run(self, job: _Job, work: Work, staged_paths: list[str], stage: Path) -> None:
        try:
            with TRANSCRIPTION_SLOT:
                if job.cancellation.is_set():
                    self._finish(job, "cancelled", "Transcription cancelled.")
                    return
                with self._lock:
                    job.state = "running"
                    job.status = "Starting transcription..."
                    job.revision += 1
                tracker = JobProgress(job.cancellation, partial(self._report, job))
                outputs = work(staged_paths, job.output_dir, tracker)
                # The handler marks terminal failures through the progress
                # tracker; status messages remain presentation-only.
                status = str(outputs[0])
                self._finish(
                    job, "failed" if tracker.failed else "completed", status, outputs
                )
        except TranscriptionCancelledError:
            self._finish(job, "cancelled", "Transcription cancelled.")
        except Exception:
            logger.exception("Browser transcription job failed")
            self._finish(job, "failed", "Transcription failed. Check server logs.")
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def _work_loop(self) -> None:
        while True:
            try:
                work = self._queue.get(timeout=60)
            except Empty:
                with self._lock:
                    self._prune()
                continue
            try:
                work()
            finally:
                self._queue.task_done()

    def start(
        self,
        owner: object,
        audio_paths: list[str] | None,
        *,
        preserve_outputs: bool,
        work: Work,
    ) -> str:
        """Accept one job per browser, staging inputs before acknowledging it.

        Args:
            owner: Browser capability for the new job.
            audio_paths: Uploaded media paths supplied by the UI.
            preserve_outputs: Keep saved exports after result state expiry.
            work: Transcription function executed by the serial worker.

        Returns:
            A submission confirmation or a reason it was not accepted.
        """
        if not valid_owner(owner):
            return "Browser storage is unavailable. Enable local storage to submit."
        assert isinstance(owner, str)
        if not audio_paths:
            return "No files selected. Upload at least one file."
        with self._lock:
            self._prune()
            previous = self._jobs.get(owner)
            if previous and previous.state in _ACTIVE:
                return "A transcription is already active. Reattached to that job."
            if sum(j.state in _ACTIVE for j in self._jobs.values()) >= self.max_active:
                return "The transcription queue is full. Try again later."
            # Retired unsaved exports count toward the same bounded capacity
            # while the post-processing grace or cleanup retry is pending.
            if len(self._jobs) + len(self._pending_cleanup) >= (
                self.max_active + self.max_retained
            ):
                return "Result storage is awaiting cleanup. Try again shortly."
            if previous:
                self._discard(owner)
            job_id = secrets.token_hex(24)
            job = _Job(
                job_id,
                self.output_root / job_id,
                preserve_outputs,
            )
            self._jobs[owner] = job

        stage: Path | None = None
        try:
            stage = Path(tempfile.mkdtemp(prefix="ifw-job-"))
            staged_paths: list[str] = []
            for index, path in enumerate(audio_paths):
                if job.cancellation.is_set():
                    self._finish(job, "cancelled", "Transcription cancelled.")
                    shutil.rmtree(stage, ignore_errors=True)
                    return "Transcription cancelled."
                source = Path(path)
                target = stage / str(index) / source.name
                target.parent.mkdir()
                shutil.copy2(source, target)
                staged_paths.append(str(target))
            job.output_dir.mkdir(mode=0o700, parents=True, exist_ok=False)
        except (OSError, ValueError, TypeError):
            logger.exception("Could not stage browser transcription inputs")
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)
            self._finish(job, "failed", "Could not stage uploaded files.")
            return "Could not stage uploaded files."

        with self._lock:
            if not job.cancellation.is_set():
                job.status = "Queued for transcription."
                job.revision += 1
            self._queue.put(partial(self._run, job, work, staged_paths, stage))
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work_loop, daemon=True)
                self._worker.start()
        return "Transcription accepted. This browser can reconnect to it."


def create_job_registry(output_root: Path) -> JobRegistry:
    """Construct a registry with a configurable completed-job retention.

    Args:
        output_root: Server-controlled root for isolated job directories.

    Returns:
        A new registry for the WebUI instance.
    """
    return JobRegistry(
        output_root, retention_seconds=constants.WEBUI_JOB_RETENTION_SECONDS
    )
