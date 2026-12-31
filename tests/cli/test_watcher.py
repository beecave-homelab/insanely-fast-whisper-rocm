"""Exercise deterministic watch state transitions and real CLI wiring."""

from __future__ import annotations

import os
import shutil
import signal
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from insanely_fast_whisper_rocm.cli.cli import cli
from insanely_fast_whisper_rocm.cli.watcher import DirectoryWatcher


class Clock:
    """Mutable monotonic clock for tests without wall-clock sleeps."""

    now = 0.0

    def __call__(self) -> float:
        """Return the controlled time."""
        return self.now


def _write_outputs(_path: Path, outputs: dict[str, Path]) -> None:
    for fmt, destination in outputs.items():
        destination.write_text(f"transcription:{fmt}", encoding="utf-8")


def _make_watcher(
    source: Path,
    dest: Path,
    process: Callable[[Path, dict[str, Path]], None],
    clock: Clock,
    formats: tuple[str, ...] = ("srt",),
) -> DirectoryWatcher:
    return DirectoryWatcher(
        (str(source),), dest, formats, process, stable_for=10, clock=clock
    )


def test_watcher_stability__checks_size_mtime_and_restarts(tmp_path: Path) -> None:
    """Wait for size and mtime to remain fixed and skip output after restart."""
    source = tmp_path / "incoming"
    nested = source / "meetings"
    nested.mkdir(parents=True)
    audio = nested / "recording.WAV"
    audio.write_bytes(b"first bytes")
    dest = tmp_path / "output"
    clock = Clock()
    process = Mock(side_effect=_write_outputs)
    watcher = _make_watcher(source, dest, process, clock)
    stop = Event()

    watcher.scan_once(stop)
    clock.now = 9
    watcher.scan_once(stop)
    process.assert_not_called()
    audio.write_bytes(b"first bytes plus second chunk")
    clock.now = 10
    watcher.scan_once(stop)
    process.assert_not_called()
    os.utime(audio, ns=(audio.stat().st_atime_ns, audio.stat().st_mtime_ns + 1000))
    clock.now = 19
    watcher.scan_once(stop)
    clock.now = 28
    watcher.scan_once(stop)
    process.assert_not_called()
    clock.now = 29
    watcher.scan_once(stop)
    process.assert_called_once()
    assert (dest / "meetings/recording.WAV.srt").read_text() == "transcription:srt"

    # No extra ASR on subsequent scans or on a fresh process.
    clock.now = 50
    watcher.scan_once(stop)
    restarted = _make_watcher(source, dest, process, clock)
    restarted.scan_once(stop)
    clock.now = 100
    restarted.scan_once(stop)
    process.assert_called_once()


def test_watcher_retry__backoff_and_partial_export_not_published(
    tmp_path: Path,
) -> None:
    """A failed or incomplete export remains retryable without final output."""
    source = tmp_path / "recording.wav"
    source.write_bytes(b"media")
    dest = tmp_path / "output"
    clock = Clock()
    attempts: list[int] = []

    def process(path: Path, outputs: dict[str, Path]) -> None:
        attempts.append(len(attempts) + 1)
        outputs["srt"].write_text("partial", encoding="utf-8")
        if len(attempts) == 1:
            raise RuntimeError("decoder failed")
        if len(attempts) == 2:
            return  # Missing json; incomplete task is retried.
        _write_outputs(path, outputs)

    watcher = _make_watcher(source, dest, process, clock, ("srt", "json"))
    stop = Event()
    for now in (0, 10, 14):
        clock.now = now
        watcher.scan_once(stop)
    assert attempts == [1]
    assert not list(dest.iterdir())
    clock.now = 15
    watcher.scan_once(stop)
    assert attempts == [1, 2]
    assert not list(dest.iterdir())
    clock.now = 24
    watcher.scan_once(stop)
    assert attempts == [1, 2]
    clock.now = 25
    watcher.scan_once(stop)
    assert attempts == [1, 2, 3]
    assert sorted(p.name for p in dest.iterdir()) == [
        "recording.wav.json",
        "recording.wav.srt",
    ]


def test_watcher_outputs__preserves_existing_and_distinguishes_sources(
    tmp_path: Path,
) -> None:
    """Independent roots and media extensions never overwrite each other."""
    left = tmp_path / "left/incoming"
    right = tmp_path / "right/incoming"
    for folder in (left, right):
        folder.mkdir(parents=True)
        (folder / "same.wav").write_bytes(b"media")
    (left / "same.mp3").write_bytes(b"different media")
    (left / "ignore.txt").write_text("not media", encoding="utf-8")
    clock = Clock()
    process = Mock(side_effect=_write_outputs)
    dest = tmp_path / "output"
    watcher = DirectoryWatcher(
        (str(left), str(left / "**/*.wav"), str(right)),
        dest,
        ("srt", "json"),
        process,
        stable_for=10,
        clock=clock,
    )
    stop = Event()
    watcher.scan_once(stop)
    clock.now = 10
    watcher.scan_once(stop)
    assert process.call_count == 3
    assert len(list(dest.rglob("same.wav.srt"))) == 2
    assert len(list(dest.rglob("same.mp3.srt"))) == 1
    assert not list(dest.rglob("ignore*"))
    saved = next(dest.rglob("same.mp3.srt"))
    saved.write_text("user-edited output", encoding="utf-8")
    saved.with_suffix(".json").unlink()
    clock.now = 20
    watcher.scan_once(stop)
    clock.now = 30
    watcher.scan_once(stop)
    assert process.call_count == 4
    assert saved.read_text() == "user-edited output"
    assert saved.with_suffix(".json").is_file()


def test_watcher_changed_during_processing__discards_unstable_result(
    tmp_path: Path,
) -> None:
    """Do not publish if the source changed while it was being transcribed."""
    source = tmp_path / "input.wav"
    source.write_bytes(b"first")
    clock = Clock()
    dest = tmp_path / "output"

    def process(path: Path, outputs: dict[str, Path]) -> None:
        if path.read_bytes() == b"first":
            path.write_bytes(b"first and second")
        _write_outputs(path, outputs)

    watcher = _make_watcher(source, dest, process, clock)
    stop = Event()
    for now in (0, 10, 11):
        clock.now = now
        watcher.scan_once(stop)
    assert not (dest / "input.wav.srt").exists()
    clock.now = 21
    watcher.scan_once(stop)
    assert (dest / "input.wav.srt").is_file()


def test_watcher_run__processes_startup_created_and_copied_media(
    tmp_path: Path,
) -> None:
    """Run actual polling and detect files added while the watcher is active."""
    source = tmp_path / "incoming"
    source.mkdir()
    initial = source / "startup.wav"
    initial.write_bytes(b"synthetic initial recording")
    copied = source / "nested" / "copy.wav"
    created = source / "created.m4a"
    dest = tmp_path / "output"
    stop = Event()
    watcher = DirectoryWatcher(
        (str(source),),
        dest,
        ("srt",),
        _write_outputs,
        stable_for=0.1,
        poll_interval=0.02,
    )

    def wait_for(path: Path) -> None:
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not path.exists():
            time.sleep(0.01)
        assert path.exists()

    worker = Thread(target=watcher.run, args=(stop,))
    worker.start()
    try:
        wait_for(dest / "startup.wav.srt")
        created.write_bytes(b"new recording")
        copied.parent.mkdir()
        shutil.copyfile(initial, copied)
        wait_for(dest / "created.m4a.srt")
        wait_for(dest / "nested/copy.wav.srt")
    finally:
        stop.set()
        worker.join(timeout=3)
    assert not worker.is_alive()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_watch_cli__restores_handlers_and_cancels_active_task(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sig: int,
) -> None:
    """Use a real signal to stop CLI polling and discard the active export."""
    source = tmp_path / "recording.wav"
    source.write_bytes(b"sample")
    dest = tmp_path / "output"
    prior = signal.getsignal(sig)

    def process(path: Path, outputs: dict[str, Path]) -> None:
        _write_outputs(path, outputs)
        assert signal.getsignal(sig) != prior
        signal.raise_signal(sig)

    def run(watcher: DirectoryWatcher, stop: Event) -> None:
        watcher.scan_once(stop)
        time.sleep(0.11)
        watcher.scan_once(stop)
        assert stop.is_set()

    def fake_run_task(
        *, audio_file: Path, output_paths: dict[str, Path], **kwargs: object
    ) -> None:
        process(audio_file, output_paths)
        assert kwargs["cancellation_token"].cancelled

    monkeypatch.setattr(DirectoryWatcher, "run", run)
    monkeypatch.setattr(
        "insanely_fast_whisper_rocm.cli.commands._run_task", fake_run_task
    )
    result = CliRunner().invoke(
        cli,
        [
            "transcribe",
            "--watch",
            str(source),
            "--output-dir",
            str(dest),
            "--stable-for",
            "0.1",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert signal.getsignal(sig) == prior
    assert not list(dest.iterdir())


def test_watch_cli__exports_all_formats_using_existing_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Drive the real CLI and formatter path with a mocked ASR backend."""
    source = tmp_path / "incoming"
    source.mkdir()
    audio = source / "recording.wav"
    audio.write_bytes(b"synthetic fixture")
    dest = tmp_path / "output"
    facade = Mock(
        return_value={
            "text": "Hello world.",
            "chunks": [{"text": "Hello world.", "timestamp": [0, 2]}],
            "runtime_seconds": 0.2,
            "config_used": {},
        }
    )
    monkeypatch.setattr(
        "insanely_fast_whisper_rocm.cli.commands.cli_facade.process_audio", facade
    )

    def run(watcher: DirectoryWatcher, stop: Event) -> None:
        watcher.scan_once(stop)
        time.sleep(0.11)
        watcher.scan_once(stop)
        stop.set()

    monkeypatch.setattr(DirectoryWatcher, "run", run)
    result = CliRunner().invoke(
        cli,
        [
            "transcribe",
            "--watch",
            str(source / "**/*.wav"),
            "--output-dir",
            str(dest),
            "--output-format",
            "all",
            "--stable-for",
            "0.1",
            "--no-stabilize",
            "--no-diarize",
            "--model",
            "test-model",
            "--language",
            "nl",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    facade.assert_called_once()
    assert facade.call_args.kwargs["model"] == "test-model"
    assert facade.call_args.kwargs["language"] == "nl"
    assert "Hello world." in (dest / "recording.wav.txt").read_text()
    assert "Hello world." in (dest / "recording.wav.srt").read_text()
    assert "Hello world." in (dest / "recording.wav.json").read_text()
    assert not list(dest.glob(".ifw-watch-*"))


@pytest.mark.parametrize(
    "args,message",
    [
        ([], "Missing argument"),
        (["--watch", "incoming"], "--output-dir is required"),
        (
            ["--watch", "incoming", "--output-dir", "out", "--output", "x.json"],
            "Use --output-dir instead",
        ),
        (["--poll-interval", "-1"], "Invalid value"),
        (
            ["--watch", "incoming", "--output-dir", "out", "--poll-interval", "NaN"],
            "must be finite",
        ),
        (["--output-dir", "out"], "require --watch"),
    ],
)
def test_watch_cli__rejects_conflicting_options(args: list[str], message: str) -> None:
    """Keep the normal single-file input and watch mode unambiguous."""
    result = CliRunner().invoke(cli, ["transcribe", *args])
    assert result.exit_code == 2
    assert message in result.output


def test_watch_cli__rejects_direct_input_and_watch(tmp_path: Path) -> None:
    """Reject simultaneous direct input and watch source."""
    direct = tmp_path / "direct.wav"
    direct.touch()
    result = CliRunner().invoke(
        cli,
        [
            "transcribe",
            str(direct),
            "--watch",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_watch_cli__retries_actual_export_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Treat a failed write inside the existing CLI exporter as retryable."""
    audio = tmp_path / "recording.wav"
    audio.write_bytes(b"synthetic fixture")
    dest = tmp_path / "output"
    facade = Mock(
        return_value={
            "text": "Hello world.",
            "chunks": [{"text": "Hello world.", "timestamp": [0, 2]}],
            "runtime_seconds": 0.2,
            "config_used": {},
        }
    )
    monkeypatch.setattr(
        "insanely_fast_whisper_rocm.cli.commands.cli_facade.process_audio", facade
    )
    write_text = Path.write_text
    failed = False

    def fail_first_write(
        path: Path, content: str, *args: object, **kwargs: object
    ) -> int:
        nonlocal failed
        if path.parent.name.startswith(".ifw-watch-") and not failed:
            failed = True
            write_text(path, "partial", encoding="utf-8")
            raise OSError("temporary write failure")
        return write_text(path, content, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_first_write)

    def run(watcher: DirectoryWatcher, stop: Event) -> None:
        clock = Clock()
        monkeypatch.setattr(watcher, "_clock", clock)
        watcher.scan_once(stop)
        clock.now = 10
        watcher.scan_once(stop)
        assert not list(dest.iterdir())
        clock.now = 14
        watcher.scan_once(stop)
        assert facade.call_count == 1
        clock.now = 15
        watcher.scan_once(stop)
        stop.set()

    monkeypatch.setattr(DirectoryWatcher, "run", run)
    result = CliRunner().invoke(
        cli,
        [
            "transcribe",
            "--watch",
            str(audio),
            "--output-dir",
            str(dest),
            "--no-stabilize",
            "--no-diarize",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert failed and facade.call_count == 2
    assert "Hello world." in (dest / "recording.wav.json").read_text()


def test_watcher_dangling_symlink__preserved_without_reprocessing(
    tmp_path: Path,
) -> None:
    """Leave a non-regular output alone until its occupant is removed."""
    source = tmp_path / "recording.wav"
    source.write_bytes(b"media")
    dest = tmp_path / "output"
    dest.mkdir()
    target = dest / "recording.wav.srt"
    missing = dest / "missing.srt"
    target.symlink_to(missing)
    process = Mock(side_effect=_write_outputs)
    clock = Clock()
    watcher = _make_watcher(source, dest, process, clock)
    stop = Event()

    for now in (0, 10, 20, 100):
        clock.now = now
        watcher.scan_once(stop)
    process.assert_not_called()
    assert target.is_symlink() and target.readlink() == missing
    assert not missing.exists()

    target.unlink()
    clock.now = 110
    watcher.scan_once(stop)
    clock.now = 120
    watcher.scan_once(stop)
    process.assert_called_once()
    assert target.read_text() == "transcription:srt"
    assert not target.is_symlink()


def test_watcher_publication_race__preserves_concurrent_regular_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A file created right before publication wins without being overwritten."""
    source = tmp_path / "recording.wav"
    source.write_bytes(b"media")
    dest = tmp_path / "output"
    output = dest / "recording.wav.srt"
    clock = Clock()
    process = Mock(side_effect=_write_outputs)
    watcher = _make_watcher(source, dest, process, clock)
    original_link = Path.hardlink_to

    def racing_link(target: Path, staged: Path) -> None:
        if target == output:
            target.write_text("concurrent result", encoding="utf-8")
        original_link(target, staged)

    monkeypatch.setattr(Path, "hardlink_to", racing_link)
    stop = Event()
    for now in (0, 10, 20):
        clock.now = now
        watcher.scan_once(stop)
    assert output.read_text() == "concurrent result"
    process.assert_called_once()
    assert not list(dest.glob(".ifw-watch-*"))


def test_watcher_publication_race__blocks_concurrent_symlink(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A newly occupied non-regular output does not cause repeated ASR retries."""
    source = tmp_path / "recording.wav"
    source.write_bytes(b"media")
    dest = tmp_path / "output"
    output = dest / "recording.wav.srt"
    missing = dest / "missing.srt"
    clock = Clock()
    process = Mock(side_effect=_write_outputs)
    watcher = _make_watcher(source, dest, process, clock)
    original_link = Path.hardlink_to

    def racing_link(target: Path, staged: Path) -> None:
        if target == output:
            target.symlink_to(missing)
        original_link(target, staged)

    monkeypatch.setattr(Path, "hardlink_to", racing_link)
    stop = Event()
    for now in (0, 10, 20, 100):
        clock.now = now
        watcher.scan_once(stop)
    assert output.is_symlink() and output.readlink() == missing
    assert not missing.exists()
    process.assert_called_once()
    assert not list(dest.glob(".ifw-watch-*"))
