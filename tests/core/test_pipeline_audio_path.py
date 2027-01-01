"""Tests for audio path handling in the pipeline.

This test suite verifies that the pipeline correctly stores:
- original_file: user-facing display name
- audio_file_path: absolute filesystem path for post-processing (e.g., stabilization)
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from insanely_fast_whisper_rocm.core.asr_backend import ASRBackend
from insanely_fast_whisper_rocm.core.integrations import stable_ts
from insanely_fast_whisper_rocm.core.pipeline import WhisperPipeline


@pytest.fixture
def audio_fixture_path() -> pathlib.Path:
    """Return path to the test audio fixture.

    Returns:
        Path to ``tests/audio/fixtures/test_clip.mp3``.
    """
    return pathlib.Path(__file__).parents[1] / "audio" / "fixtures" / "test_clip.mp3"


def test_postprocess_stores_absolute_audio_path(
    tmp_path: pathlib.Path,
    audio_fixture_path: pathlib.Path,
) -> None:
    """Ensure _postprocess_output stores absolute path in audio_file_path.

    This test verifies that audio_file_path contains the absolute filesystem
    path needed for post-processing (e.g., stabilization), while original_file
    contains the user-facing display name.

    Args:
        tmp_path: Pytest fixture for temporary directory.
        audio_fixture_path: Path to the test audio fixture.
    """
    # Create a test audio file in a subdirectory
    audio_dir = tmp_path / "uploads"
    audio_dir.mkdir()
    audio_file = audio_dir / "test_audio.wav"
    audio_file.write_bytes(audio_fixture_path.read_bytes())

    # Create a mock ASR backend
    mock_backend = MagicMock(spec=ASRBackend)

    # Create the pipeline
    pipeline = WhisperPipeline(
        asr_backend=mock_backend,
        storage_backend=None,
        save_transcriptions=False,
    )

    # Mock ASR output
    asr_output: dict[str, Any] = {
        "text": "Test transcription",
        "chunks": [{"text": "Test", "timestamp": [0.0, 1.0]}],
        "runtime_seconds": 1.5,
    }

    # Call _postprocess_output with a relative path
    # (simulating what happens when user provides relative path)
    relative_path = pathlib.Path("uploads/test_audio.wav")

    result = pipeline._postprocess_output(
        asr_output=asr_output,
        audio_file_path=relative_path,
        task="transcribe",
        original_filename=None,
    )

    # CRITICAL ASSERTION: audio_file_path should be an absolute path
    audio_path = result.get("audio_file_path")
    assert audio_path is not None, "audio_file_path must be set"

    # Convert to Path to check if it's absolute
    audio_path_obj = pathlib.Path(audio_path)
    assert audio_path_obj.is_absolute(), (
        f"audio_file_path must be absolute path, got: {audio_path}"
    )

    # Verify it points to the correct file
    assert audio_path_obj.name == "test_audio.wav"
    assert "uploads" in str(audio_path_obj)


def test_postprocess_preserves_absolute_audio_path(
    tmp_path: pathlib.Path,
    audio_fixture_path: pathlib.Path,
) -> None:
    """Ensure _postprocess_output preserves already-absolute paths.

    Args:
        tmp_path: Pytest fixture for temporary directory.
        audio_fixture_path: Path to the test audio fixture.
    """
    # Create a test audio file
    audio_file = tmp_path / "test_audio.wav"
    audio_file.write_bytes(audio_fixture_path.read_bytes())

    mock_backend = MagicMock(spec=ASRBackend)
    pipeline = WhisperPipeline(
        asr_backend=mock_backend,
        storage_backend=None,
        save_transcriptions=False,
    )

    asr_output: dict[str, Any] = {
        "text": "Test transcription",
        "chunks": [],
        "runtime_seconds": 1.0,
    }

    # Call with absolute path
    result = pipeline._postprocess_output(
        asr_output=asr_output,
        audio_file_path=audio_file.absolute(),
        task="transcribe",
        original_filename=None,
    )

    original_file = result.get("original_file")
    assert original_file is not None
    original_file_path = pathlib.Path(original_file)
    assert original_file_path.is_absolute()
    assert original_file_path == audio_file.absolute()


def test_postprocess_uses_original_filename_when_provided(
    tmp_path: pathlib.Path,
    audio_fixture_path: pathlib.Path,
) -> None:
    """Ensure original_filename takes precedence for the display name only.

    When original_filename is provided (e.g., for uploaded files),
    the actual audio_file_path remains the post-processing source.

    IMPORTANT: original_filename should only be used for uploaded files
    where we want to preserve the original upload name. For CLI usage
    with local files, original_filename should NOT be passed.

    Args:
        tmp_path: Pytest fixture for temporary directory.
        audio_fixture_path: Path to the test audio fixture.
    """
    audio_file = tmp_path / "temp_chunk.wav"
    audio_file.write_bytes(audio_fixture_path.read_bytes())

    mock_backend = MagicMock(spec=ASRBackend)
    pipeline = WhisperPipeline(
        asr_backend=mock_backend,
        storage_backend=None,
        save_transcriptions=False,
    )

    asr_output: dict[str, Any] = {
        "text": "Test transcription",
        "chunks": [],
        "runtime_seconds": 1.0,
    }

    original_filename = "user_uploaded_file.mp3"

    result = pipeline._postprocess_output(
        asr_output=asr_output,
        audio_file_path=audio_file,
        task="transcribe",
        original_filename=original_filename,
    )

    # When original_filename is provided, it should be used as-is
    assert result.get("original_file") == original_filename


@pytest.mark.parametrize(
    "scenario", ["missing_display", "existing_display", "missing_actual", "legacy"]
)
def test_stabilization_uses_actual_audio_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: str,
) -> None:
    """Refine the audio passed to the public pipeline, never a display-name match."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stable_ts.constants, "SKIP_FS_CHECKS", False)
    audio_dir = tmp_path / "uploads"
    audio_dir.mkdir()
    audio_file = audio_dir / "test_audio.wav"
    audio_file.write_bytes(b"actual audio")
    display_file = tmp_path / audio_file.name
    if scenario in ("existing_display", "missing_actual"):
        display_file.write_bytes(b"different audio with same name")

    pipeline = WhisperPipeline(
        asr_backend=MagicMock(spec=ASRBackend),
        storage_backend=None,
        save_transcriptions=False,
    )
    raw = {"text": "Test", "chunks": [{"text": "Test", "timestamp": [0.0, 1.0]}]}
    monkeypatch.setattr(pipeline, "_execute_asr", MagicMock(return_value=raw))
    result = pipeline.process(
        audio_file_path=str(audio_file),
        language="en",
        task="transcribe",
        timestamp_type="word",
        original_filename=audio_file.name,
    )
    assert result["original_file"] == audio_file.name
    assert result["audio_file_path"] == str(audio_file.resolve())
    if scenario == "missing_actual":
        audio_file.unlink()
    elif scenario == "legacy":
        result.pop("audio_file_path")
        result["original_file"] = str(audio_file)

    refined = {"text": "Test", "segments": [{"text": "Test", "start": 0.1, "end": 1.0}]}
    refine = MagicMock(return_value=refined)
    monkeypatch.setattr(
        stable_ts, "stable_whisper", SimpleNamespace(transcribe_any=refine)
    )
    monkeypatch.setattr(stable_ts, "_postprocess", None)
    monkeypatch.setattr(stable_ts, "_postprocess_alt", None)

    stabilized = stable_ts.stabilize_timestamps(result, demucs=True, vad=True)
    if scenario == "missing_actual":
        refine.assert_not_called()
        assert stabilized == result
        assert not stabilized.get("stabilized")
    else:
        refine.assert_called_once()
        assert refine.call_args.kwargs["audio"] == str(audio_file.resolve())
        assert refine.call_args.kwargs["denoiser"] == "demucs"
        assert refine.call_args.kwargs["vad"] is True
        assert stabilized["stabilized"] is True
        assert stabilized["text"] == result["text"]
