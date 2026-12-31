"""Opt-in real-browser speaker review regression using synthetic JSON."""

from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path
from urllib.parse import urljoin

import pytest

from insanely_fast_whisper_rocm.webui.ui import create_ui_components


@pytest.mark.skipif(
    os.environ.get("RUN_WEBUI_BROWSER_TESTS") != "1",
    reason="Opt-in browser test requires Playwright with Chromium installed",
)
def test_speaker_review_in_browser(tmp_path: Path) -> None:
    """Import, rename, correct, export, resume and check another session."""
    playwright = pytest.importorskip("playwright.sync_api")
    sample = tmp_path / "synthetic-diarized.json"
    sample.write_text(
        json.dumps({
            "diarized": True,
            "chunks": [
                {
                    "start": 0,
                    "end": 1.4,
                    "text": "Hello and welcome.",
                    "speaker": "SPEAKER_00",
                },
                {
                    "start": 1.4,
                    "end": 2.8,
                    "text": "Thanks for having me.",
                    "speaker": "SPEAKER_01",
                },
                {
                    "start": 2.8,
                    "end": 4.1,
                    "text": "Let's get started.",
                    "speaker": "SPEAKER_00",
                },
            ],
        }),
        encoding="utf-8",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    demo = create_ui_components(default_model="synthetic-test")
    screenshot_dir = Path(
        os.environ.get("WHISPER_WEBUI_TEST_SCREENSHOTS", str(tmp_path))
    )
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    browser_kwargs = {"headless": True}
    executable = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE")
    if executable:
        browser_kwargs["executable_path"] = executable
    try:
        _, url, _ = demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            prevent_thread_lock=True,
            quiet=True,
        )
        with playwright.sync_playwright() as pw:
            browser = pw.chromium.launch(**browser_kwargs)
            context = browser.new_context(viewport={"width": 1440, "height": 1100})
            page = context.new_page()
            page.set_default_timeout(8000)
            page.goto(url)
            tab = page.get_by_role("tab", name="Speakers")
            tab.click()
            page.locator("#speaker-review-import input[type=file]").set_input_files(
                str(sample)
            )
            status = page.locator("#speaker-review-status textarea")
            playwright.expect(status).to_have_value(
                re.compile("Loaded 3 turns."), timeout=20000
            )
            preview = page.locator("#speaker-review-preview textarea")
            playwright.expect(preview).to_have_value(
                re.compile(r"\[SPEAKER_00\] Hello")
            )

            page.locator("#speaker-review-editor").screenshot(
                path=str(screenshot_dir / "desktop-unreviewed.png")
            )

            def choose(component: str, choice: str) -> None:
                page.locator(f"#{component} input").click()
                page.locator(f"#{component}").get_by_role(
                    "option", name=choice, exact=True
                ).click()

            choose("speaker-review-source", "SPEAKER_00 (SPEAKER_00)")
            page.locator("#speaker-review-name input").fill("Host")
            page.get_by_role("button", name="Rename speaker", exact=True).click()
            playwright.expect(preview).to_have_value(re.compile(r"\[Host\] Hello"))
            page.locator("#speaker-review-name input").fill("Guest")
            page.get_by_role("button", name="Add new speaker", exact=True).click()
            playwright.expect(
                page.locator("#speaker-review-map textarea")
            ).to_have_value(re.compile("REVIEW_SPEAKER_00 → Guest"))
            choose("speaker-review-target", "Guest (REVIEW_SPEAKER_00)")
            page.locator("#speaker-review-turn input").fill("2")
            page.get_by_role("button", name="Retag turn", exact=True).click()
            playwright.expect(preview).to_have_value(re.compile(r"\[Guest\] Thanks"))
            page.get_by_role(
                "button", name="Prepare reviewed downloads", exact=True
            ).click()
            playwright.expect(status).to_have_value(
                re.compile("Reviewed downloads ready")
            )
            links = {}
            for ext in ("txt", "json"):
                link = page.locator(f"#speaker-review-{ext}").get_by_role("link").first
                playwright.expect(link).to_be_visible(timeout=10000)
                href = link.get_attribute("href")
                assert href is not None
                response = context.request.get(urljoin(url, href))
                assert response.ok
                links[ext] = response.body()
            assert b"[Guest] Thanks" in links["txt"]
            reviewed = json.loads(links["json"])
            assert reviewed["turns"][1]["original_speaker"] == "SPEAKER_01"
            assert reviewed["turns"][1]["speaker_id"] == "REVIEW_SPEAKER_00"
            page.locator(".ifw-monitor").screenshot(
                path=str(screenshot_dir / "desktop-speaker-review.png")
            )
            # Renaming to a duplicate label is not a merge; IDs remain visible
            # in the TXT preview and a prior download is no longer current.
            choose("speaker-review-source", "Guest (REVIEW_SPEAKER_00)")
            page.locator("#speaker-review-name input").fill("Host")
            page.get_by_role("button", name="Rename speaker", exact=True).click()
            playwright.expect(preview).to_have_value(
                re.compile(
                    r'Host \(ID: "SPEAKER_00"\).*\n\n\[Host \(ID: "REVIEW_SPEAKER_00"\)\]',
                    re.S,
                )
            )
            playwright.expect(
                page.locator("#speaker-review-json").get_by_role("link")
            ).to_have_count(0)
            page.locator("#speaker-review-preview").screenshot(
                path=str(screenshot_dir / "desktop-duplicate-labels.png")
            )
            choose("speaker-review-source", "Host (REVIEW_SPEAKER_00)")
            page.locator("#speaker-review-name input").fill("Guest")
            page.get_by_role("button", name="Rename speaker", exact=True).click()
            playwright.expect(preview).to_have_value(re.compile(r"\[Guest\] Thanks"))
            # Merge all turns assigned to Guest into Host and invalidate stale downloads.
            choose("speaker-review-source", "Guest (REVIEW_SPEAKER_00)")
            choose("speaker-review-target", "Host (SPEAKER_00)")
            page.get_by_role("button", name="Merge speakers", exact=True).click()
            playwright.expect(preview).not_to_have_value(re.compile(r"\[Guest\]"))
            playwright.expect(
                page.locator("#speaker-review-json").get_by_role("link")
            ).to_have_count(0)

            # A downloaded review can continue without another transcription.
            review_file = tmp_path / "saved-review.json"
            review_file.write_bytes(links["json"])
            mobile_context = browser.new_context(
                viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True
            )
            mobile = mobile_context.new_page()
            mobile.set_default_timeout(8000)
            mobile.goto(url)
            mobile.locator(".ifw-monitor").scroll_into_view_if_needed()
            mobile.get_by_role("tab", name="Speakers").click()
            playwright.expect(mobile.locator("#speaker-review-editor")).to_be_hidden()
            mobile.locator("#speaker-review-import input[type=file]").set_input_files(
                str(review_file)
            )
            playwright.expect(
                mobile.locator("#speaker-review-preview textarea")
            ).to_have_value(re.compile(r"\[Guest\] Thanks"), timeout=20000)
            mobile.get_by_role(
                "button", name="Prepare reviewed downloads", exact=True
            ).click()
            playwright.expect(
                mobile.locator("#speaker-review-json").get_by_role("link")
            ).to_be_visible(timeout=10000)
            mobile.locator(".ifw-monitor").screenshot(
                path=str(screenshot_dir / "mobile-speaker-review.png")
            )
            browser.close()
    finally:
        demo.close()
