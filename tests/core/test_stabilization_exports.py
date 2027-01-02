"""Regression coverage for single-chunk stabilization through real export handlers."""

from __future__ import annotations

import json
import wave
import zipfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from insanely_fast_whisper_rocm.cli import commands
from insanely_fast_whisper_rocm.cli.cli import cli
from insanely_fast_whisper_rocm.core.integrations import stable_ts
from insanely_fast_whisper_rocm.webui import handlers


@pytest.fixture
def single_chunk_result(tmp_path: Path) -> dict[str, Any]:
    """Build the single-chunk backend shape with a real synthetic WAV file.

    Returns:
        Synthetic transcription data; no model or speech service is required.
    """
    audio_path = tmp_path / "synthetic.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 32000)

    chunks = [
        {"text": "Hello", "timestamp": [0.0, 1.0]},
        {"text": " world!", "timestamp": [1.0, 2.0]},
    ]
    return {
        "text": "Hello world!",
        "chunks": chunks,
        "segments": chunks,
        "original_file": str(audio_path),
        "runtime_seconds": 0.1,
        "config_used": {},
    }


def _simulate_stable_whisper(
    monkeypatch: pytest.MonkeyPatch, *, success: bool
) -> MagicMock:
    """Replace only the dependency boundary; run the production conversion and merge.

    Returns:
        The mock dependency, for asserting that stabilization actually ran.
    """

    def refine(
        inference: Callable[[], dict[str, Any]], **kwargs: object
    ) -> dict[str, Any]:
        converted = inference()
        if not success or not converted["segments"]:
            return {"text": "", "segments": []}
        converted["segments"][1]["start"] = 1.1
        return converted

    mocked = MagicMock(side_effect=refine)
    monkeypatch.setattr(
        stable_ts, "stable_whisper", SimpleNamespace(transcribe_any=mocked)
    )
    monkeypatch.setattr(stable_ts, "_postprocess", None)
    monkeypatch.setattr(stable_ts, "_postprocess_alt", None)
    return mocked


@pytest.mark.parametrize("success", [True, False])
def test_webui__single_chunk_preserves_txt_and_reports_stabilization(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    single_chunk_result: dict[str, Any],
    success: bool,
) -> None:
    """Run the WebUI request handler through its TXT, JSON and ZIP outputs."""
    refine = _simulate_stable_whisper(monkeypatch, success=success)
    orchestrator = MagicMock()
    orchestrator.run_transcription.return_value = single_chunk_result
    monkeypatch.setattr(handlers, "create_orchestrator", lambda: orchestrator)

    output = handlers.process_transcription_request(
        [single_chunk_result["original_file"]],
        handlers.TranscriptionConfig(
            stabilize=True, demucs=False, vad=False, diarize=False
        ),
        handlers.FileHandlingConfig(
            save_transcriptions=False, temp_uploads_dir=str(tmp_path / "exports")
        ),
    )
    _, display_text, display_json, _, zip_update, txt_update, _, _ = output

    refine.assert_called_once()
    assert display_text == "Hello world!"
    result = json.loads(display_json)
    assert bool(result.get("stabilized")) is success
    if success:
        assert result["segments_count"] == 2
        assert result["segments"][1]["start"] == 1.1
    assert Path(txt_update["value"]).read_text(encoding="utf-8") == "Hello world!"
    with zipfile.ZipFile(zip_update["value"]) as archive:
        assert archive.read("synthetic.txt").decode("utf-8") == "Hello world!"


@pytest.mark.parametrize("success", [True, False])
def test_cli__single_chunk_has_nonempty_txt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    single_chunk_result: dict[str, Any],
    success: bool,
) -> None:
    """Run the CLI export handler with successful and failed stabilization."""
    refine = _simulate_stable_whisper(monkeypatch, success=success)
    monkeypatch.setattr(
        commands.cli_facade, "process_audio", lambda **kwargs: single_chunk_result
    )
    output = tmp_path / "transcription.txt"
    result = CliRunner().invoke(
        cli,
        [
            "transcribe",
            single_chunk_result["original_file"],
            "--stabilize",
            "--no-demucs",
            "--no-vad",
            "--no-diarize",
            "--no-progress",
            "--export-format",
            "txt",
            "--output",
            str(output),
        ],
    )

    refine.assert_called_once()
    assert result.exit_code == 0, result.output
    assert output.read_text(encoding="utf-8") == "Hello world!"
