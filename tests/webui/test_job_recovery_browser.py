"""Opt-in real browser regression for refresh/reconnect with synthetic results."""

from __future__ import annotations

import io
import json
import os
import re
import socket
import threading
import time
import wave
import zipfile
from pathlib import Path

import pytest

from insanely_fast_whisper_rocm.webui import handlers, ui
from insanely_fast_whisper_rocm.webui.handlers import (
    FileHandlingConfig,
    TranscriptionConfig,
)
from insanely_fast_whisper_rocm.webui.jobs import JobProgress, JobRegistry


@pytest.mark.skipif(
    os.environ.get("RUN_WEBUI_BROWSER_TESTS") != "1",
    reason="Opt-in browser test requires Playwright with Chromium installed",
)
def test_browser_refresh_and_offline_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload, refresh during inference, disconnect, then restore downloads."""
    playwright = pytest.importorskip("playwright.sync_api")
    exports = tmp_path / "exports"
    monkeypatch.setattr(ui, "DEFAULT_TRANSCRIPTS_DIR", str(exports))
    registry = JobRegistry(exports / "webui-jobs")
    monkeypatch.setattr(ui, "create_job_registry", lambda _path: registry)
    started = threading.Event()
    release = threading.Event()
    invocation_count: list[int] = []

    def synthetic_transcription(
        audio_file_path: str,
        config: TranscriptionConfig,
        file_config: FileHandlingConfig,
        progress_tracker_instance: JobProgress,
        current_file_idx: int,
        total_files_for_session: int,
    ) -> dict[str, object]:
        invocation_count.append(1)
        assert Path(audio_file_path).exists()
        progress_tracker_instance(0.45, desc="Synthetic transcription running")
        started.set()
        assert release.wait(120)
        assert not progress_tracker_instance.cancelled
        result = {
            "text": "Synthetic transcript restored.",
            "chunks": [
                {
                    "text": "Synthetic transcript restored.",
                    "timestamp": [0.0, 1.0],
                }
            ],
        }
        saved = Path(file_config.temp_uploads_dir) / "synthetic-source.json"
        saved.write_text(json.dumps(result), encoding="utf-8")
        return {**result, "output_file_path": str(saved)}

    monkeypatch.setattr(handlers, "transcribe", synthetic_transcription)
    sample = tmp_path / "synthetic.wav"
    with wave.open(str(sample), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(b"\x00\x00" * 16000)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    demo = ui.create_ui_components(default_model="synthetic-test")
    public = [fn for fn in demo.fns.values() if fn.api_visibility == "public"]
    assert {fn.api_name for fn in public} == {
        "_build_transcription_start_status",
        "transcribe_audio_v2",
    }
    legacy = next(fn for fn in public if fn.api_name == "transcribe_audio_v2")
    assert len(legacy.inputs) == 20
    screenshot_dir = Path(
        os.environ.get("WHISPER_WEBUI_TEST_SCREENSHOTS", str(tmp_path))
    )
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    browser_kwargs = {"headless": True, "timeout": 20000, "args": ["--disable-gpu"]}
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if executable:
        browser_kwargs["executable_path"] = executable
    try:
        _, url, _ = demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            prevent_thread_lock=True,
            quiet=True,
            allowed_paths=[str(exports)],
        )
        with playwright.sync_playwright() as pw:
            browser = pw.chromium.launch(**browser_kwargs)
            context = browser.new_context(viewport={"width": 1440, "height": 1000})
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            page.get_by_role("button", name="Transcribe", exact=True).wait_for()
            page.locator("input[type=file]").first.set_input_files(str(sample))
            page.get_by_text("synthetic.wav", exact=False).first.wait_for()
            page.get_by_role("button", name="Transcribe", exact=True).click()
            assert started.wait(30)
            status = page.locator(".ifw-status textarea")
            playwright.expect(status).to_have_value(
                "Running: Synthetic transcription running (45%)", timeout=15000
            )
            page.reload(wait_until="domcontentloaded", timeout=20000)
            playwright.expect(status).to_have_value(
                "Running: Synthetic transcription running (45%)", timeout=15000
            )
            playwright.expect(
                page.get_by_role("button", name="Transcribe", exact=True)
            ).to_be_disabled(timeout=15000)
            page.locator(".ifw-monitor").screenshot(
                path=str(screenshot_dir / "desktop-reconnected-running.png")
            )

            # Another browser profile must not see the first profile's job.
            stranger = browser.new_page()
            stranger.goto(url, wait_until="domcontentloaded", timeout=20000)
            owner_lookup = (
                "() => window.localStorage.getItem('ifw-browser-job-v1:' + "
                "window.location.pathname)"
            )
            owner = page.evaluate(owner_lookup)
            assert owner
            stranger.wait_for_function(owner_lookup, timeout=20000)
            stranger_owner = stranger.evaluate(owner_lookup)
            assert stranger_owner != owner
            assert registry.get(stranger_owner) is None
            playwright.expect(stranger.locator(".ifw-status textarea")).to_have_value(
                "Ready for transcription.", timeout=15000
            )
            stranger.close()

            # Simulate both a temporary network outage and closing the active tab.
            context.set_offline(True)
            page.close()
            release.set()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                snapshot = registry.get(owner)
                if snapshot and snapshot.state == "completed":
                    break
                time.sleep(0.01)
            else:
                pytest.fail("Job did not complete while offline")
            context.set_offline(False)
            page = context.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            playwright.expect(page.locator(".ifw-transcript textarea")).to_have_value(
                "Synthetic transcript restored.", timeout=15000
            )
            playwright.expect(page.locator(".ifw-status textarea")).to_have_value(
                "Completed file 1/1: synthetic.wav"
            )
            recovered_files: dict[str, bytes] = {}
            for extension in ("txt", "srt", "json", "zip"):
                row = page.get_by_role(
                    "row", name=re.compile(rf"synthetic.*\.{extension}")
                )
                download = row.get_by_role("link")
                playwright.expect(download).to_be_visible(timeout=10000)
                href = download.get_attribute("href")
                assert href
                response = context.request.get(href)
                assert response.ok
                recovered_files[extension] = response.body()
            assert recovered_files["txt"] == b"Synthetic transcript restored."
            assert b"Synthetic transcript restored." in recovered_files["srt"]
            assert (
                json.loads(recovered_files["json"])["text"]
                == "Synthetic transcript restored."
            )
            with zipfile.ZipFile(io.BytesIO(recovered_files["zip"])) as archive:
                assert any(name.endswith(".txt") for name in archive.namelist())
                assert any(name.endswith(".srt") for name in archive.namelist())
                assert any(name.endswith(".json") for name in archive.namelist())
            assert invocation_count == [1]

            page.screenshot(
                path=str(screenshot_dir / "desktop-reconnected-completed.png"),
                full_page=True,
            )
            mobile_context = browser.new_context(
                viewport={"width": 390, "height": 844},
                is_mobile=True,
                has_touch=True,
                storage_state=context.storage_state(),
            )
            mobile = mobile_context.new_page()
            mobile.goto(url, wait_until="domcontentloaded", timeout=20000)
            playwright.expect(mobile.locator(".ifw-transcript textarea")).to_have_value(
                "Synthetic transcript restored.", timeout=15000
            )
            mobile.locator(".ifw-monitor").scroll_into_view_if_needed()
            mobile.screenshot(
                path=str(screenshot_dir / "mobile-reconnected-completed.png"),
                full_page=True,
            )
            assert invocation_count == [1]
            browser.close()
    finally:
        release.set()
        demo.close()
