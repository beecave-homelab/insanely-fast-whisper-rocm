"""Regression tests for the browser-owned transcription job lifecycle."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import gradio as gr

from insanely_fast_whisper_rocm.core.errors import TranscriptionCancelledError
from insanely_fast_whisper_rocm.webui.jobs import JobProgress, JobRegistry, JobSnapshot
from insanely_fast_whisper_rocm.webui.ui import _poll_browser_job

OWNER_A = "a" * 64
OWNER_B = "b" * 64


def _wait_for(registry: JobRegistry, owner: str, state: str) -> JobSnapshot:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        snapshot = registry.get(owner)
        if snapshot and snapshot.state == state:
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"Expected {state}, got {registry.get(owner)}")


def _make_result(output_dir: Path) -> tuple[object, ...]:
    result = output_dir / "transcript.txt"
    result.write_text("Synthetic transcript", encoding="utf-8")
    return (
        "Completed file 1/1",
        "Synthetic transcript",
        "{}",
        None,
        gr.update(visible=False),
        gr.update(value=str(result), visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
    )


def test_job_survives_disconnect_and_recovers_outputs(tmp_path: Path) -> None:
    """Refresh polls do not restart work or reveal jobs to other browsers."""
    registry = JobRegistry(tmp_path / "exports")
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic upload")
    started = threading.Event()
    release = threading.Event()
    observed: list[Path] = []

    def work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        observed.append(Path(staged[0]))
        tracker(0.4, desc="Synthetic inference")
        started.set()
        assert release.wait(5)
        assert not tracker.cancelled
        assert Path(staged[0]).read_bytes() == b"synthetic upload"
        return _make_result(output_dir)

    try:
        assert "accepted" in registry.start(
            OWNER_A, [str(source)], preserve_outputs=False, work=work
        )
        assert started.wait(5)
        source.unlink()  # Gradio may drop its original upload after disconnect.
        running = _poll_browser_job(registry, OWNER_A, None)
        assert "Synthetic inference" in running[0]
        assert "40%" in running[0]
        assert running[8]["interactive"] is False
        assert registry.get(OWNER_B) is None
        assert not registry.cancel(OWNER_B)
        assert _poll_browser_job(registry, OWNER_B, None) == tuple(
            gr.skip() for _ in range(11)
        )
        duplicate = registry.start(
            OWNER_A, [str(source)], preserve_outputs=False, work=work
        )
        assert "already active" in duplicate
        assert len(observed) == 1
        assert _poll_browser_job(registry, OWNER_A, running[-1]) == tuple(
            gr.skip() for _ in range(11)
        )

        release.set()  # No browser polls while the job finishes.
        completed = _wait_for(registry, OWNER_A, "completed")
        reloaded = _poll_browser_job(registry, OWNER_A, None)
        assert reloaded[1] == "Synthetic transcript"
        assert reloaded[5]["visible"] is True
        assert Path(reloaded[5]["value"]).read_text() == "Synthetic transcript"
        assert completed.job_id not in OWNER_A
        assert reloaded[8]["interactive"] is True
        assert reloaded[9]["interactive"] is False
        assert len(observed) == 1
        assert str(observed[0]) != str(source)
        assert observed[0].name == source.name
    finally:
        release.set()


def test_expiry_only_removes_unsaved_exports(tmp_path: Path) -> None:
    """Expired results lose their UI record, but saved files remain."""
    now = [0.0]
    registry = JobRegistry(
        tmp_path / "exports", retention_seconds=10, clock=lambda: now[0]
    )
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic")

    def work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        return _make_result(output_dir)

    registry.start(OWNER_A, [str(source)], preserve_outputs=False, work=work)
    registry.start(OWNER_B, [str(source)], preserve_outputs=True, work=work)
    unsaved = _wait_for(registry, OWNER_A, "completed")
    saved = _wait_for(registry, OWNER_B, "completed")
    assert unsaved.outputs and saved.outputs
    unsaved_path = Path(unsaved.outputs[5]["value"])
    saved_path = Path(saved.outputs[5]["value"])
    now[0] = 11
    assert registry.get(OWNER_A) is None
    assert registry.get(OWNER_B) is None
    # The state is gone, but a prior poll can still finish copying its file.
    assert unsaved_path.exists()
    assert saved_path.exists()
    now[0] = 72
    registry.get(OWNER_A)
    assert not unsaved_path.exists()
    assert saved_path.exists()
    assert (
        "no longer available"
        in _poll_browser_job(registry, OWNER_A, unsaved.version)[0]
    )


def test_bounded_queue_and_cancelled_job(tmp_path: Path) -> None:
    """A second browser cannot cancel the active owner's work or overfill queue."""
    registry = JobRegistry(tmp_path / "exports", max_active=1)
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic")
    started = threading.Event()
    release = threading.Event()

    def work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        started.set()
        assert release.wait(5)
        if tracker.cancelled:
            raise TranscriptionCancelledError("Cancelled")
        return _make_result(output_dir)

    try:
        registry.start(OWNER_A, [str(source)], preserve_outputs=False, work=work)
        assert started.wait(5)
        assert "queue is full" in registry.start(
            OWNER_B, [str(source)], preserve_outputs=False, work=work
        )
        assert not registry.cancel(OWNER_B)
        assert registry.cancel(OWNER_A)
        assert registry.get(OWNER_A).cancellation_requested
        release.set()
        result = _wait_for(registry, OWNER_A, "cancelled")
        assert "cancelled" in result.status.lower()
        assert _poll_browser_job(registry, OWNER_A, None)[8]["interactive"] is True
    finally:
        release.set()


def test_handler_returned_failure_remains_distinct(tmp_path: Path) -> None:
    """The existing handler's failure tuple is not mislabeled as success."""
    registry = JobRegistry(tmp_path / "exports")
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic")
    failed_outputs = (
        "Error processing audio.wav.",
        "Synthetic error.",
        "{}",
        None,
        gr.skip(),
        gr.skip(),
        gr.skip(),
        gr.skip(),
    )

    def work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        return failed_outputs

    registry.start(OWNER_A, [str(source)], preserve_outputs=False, work=work)
    failure = _wait_for(registry, OWNER_A, "failed")
    assert failure.outputs == failed_outputs
    assert _poll_browser_job(registry, OWNER_A, None)[0].startswith("Failed:")


def test_missing_storage_refuses_job(tmp_path: Path) -> None:
    """No job starts without a recoverable, unguessable owner capability."""
    registry = JobRegistry(tmp_path / "exports")

    def unexpected_work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        raise AssertionError("Invalid owner must not start work")

    for owner in (None, "", "short"):
        assert "storage is unavailable" in registry.start(
            owner, ["audio.wav"], preserve_outputs=False, work=unexpected_work
        )
        assert registry.get(owner) is None
        assert not registry.cancel(owner)
    assert _poll_browser_job(registry, None, None)[8]["interactive"] is False


def test_replacement__keeps_files_during_bounded_cleanup_grace(tmp_path: Path) -> None:
    """An old poll can finish, but rapid replacements cannot grow cleanup without bound."""
    now = [0.0]
    registry = JobRegistry(
        tmp_path / "exports",
        max_active=1,
        max_retained=1,
        retention_seconds=120,
        clock=lambda: now[0],
    )
    source = tmp_path / "audio.wav"
    source.write_bytes(b"synthetic")

    def work(
        staged: list[str], output_dir: Path, tracker: JobProgress
    ) -> tuple[object, ...]:
        return _make_result(output_dir)

    registry.start(OWNER_A, [str(source)], preserve_outputs=False, work=work)
    old = _wait_for(registry, OWNER_A, "completed")
    assert old.outputs is not None
    old_file = Path(old.outputs[5]["value"])
    registry.start(OWNER_A, [str(source)], preserve_outputs=False, work=work)
    current = _wait_for(registry, OWNER_A, "completed")
    assert current.job_id != old.job_id
    assert old_file.exists()  # A poll that held old can finish copying it.
    assert "awaiting cleanup" in registry.start(
        OWNER_A, [str(source)], preserve_outputs=False, work=work
    )
    now[0] = 61
    assert registry.get(OWNER_A).job_id == current.job_id
    assert not old_file.exists()
    assert "accepted" in registry.start(
        OWNER_A, [str(source)], preserve_outputs=False, work=work
    )
    _wait_for(registry, OWNER_A, "completed")
