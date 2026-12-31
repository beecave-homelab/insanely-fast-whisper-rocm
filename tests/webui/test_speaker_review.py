"""Verify post-transcription speaker review without invoking a model."""

import json
from typing import Any

import gradio as gr
import pytest

from insanely_fast_whisper_rocm.webui.speaker_review import (
    add_speaker,
    create_speaker_review_ui,
    load_review,
    merge_speakers,
    rename_speaker,
    retag_turn,
    review_json,
    review_text,
)


@pytest.fixture
def raw() -> dict[str, Any]:
    """Return a synthetic diarized export with chunks and a stale segment."""
    return {
        "diarized": True,
        "text": "Hello there. Thanks!",
        "chunks": [
            {"timestamp": [0, 1], "text": "Hello", "speaker": "SPEAKER_00"},
            {"start": 1, "end": 2, "text": " there.", "speaker": "SPEAKER_01"},
            {"timestamp": [2, None], "text": "Thanks!", "speaker": None},
        ],
        "segments": [{"start": 0, "end": 2, "text": "stale", "speaker": "OLD"}],
    }


def test_load_prefers_chunks_and_preserves_missing_times(raw: dict[str, Any]) -> None:
    """The review uses the same primary source as the existing TXT formatter."""
    review = load_review(json.dumps(raw).encode())
    assert review.source == "chunks"
    assert len(review.turns) == 3
    assert review.turns[2].end is None
    assert review.turns[2].original_speaker is None
    assert review.names == {"SPEAKER_00": "SPEAKER_00", "SPEAKER_01": "SPEAKER_01"}
    raw["chunks"] = []
    assert load_review(json.dumps(raw).encode()).source == "segments"


def test_rename_retag_merge_new_speaker_preserve_originals(raw: dict[str, Any]) -> None:
    """Review changes retain IDs, text, timestamps and an unmodified starting state."""
    original = load_review(json.dumps(raw).encode())
    renamed = rename_speaker(original, "SPEAKER_00", "Host")
    added = add_speaker(renamed, "Guest")
    retagged = retag_turn(added, 2, "REVIEW_SPEAKER_00")
    merged = merge_speakers(retagged, "REVIEW_SPEAKER_00", "SPEAKER_00")
    reviewed = retag_turn(merged, 3, "SPEAKER_01")
    assert "[Host] Hello there." in review_text(reviewed)
    assert "[SPEAKER_01] Thanks!" in review_text(reviewed)
    document = json.loads(review_json(reviewed))
    assert document["turns"][1]["original_speaker"] == "SPEAKER_01"
    assert document["turns"][1]["speaker_id"] == "SPEAKER_00"
    assert document["turns"][1]["speaker_name"] == "Host"
    assert document["turns"][2]["original_speaker"] is None
    for old, new in zip(original.turns, reviewed.turns, strict=True):
        assert (old.start, old.end, old.text, old.original_speaker) == (
            new.start,
            new.end,
            new.text,
            new.original_speaker,
        )
    assert original.names["SPEAKER_00"] == "SPEAKER_00"
    assert original.turns[1].speaker_id == "SPEAKER_01"
    assert load_review(review_json(reviewed).encode()) == reviewed


@pytest.mark.parametrize(
    "data",
    [
        None,
        b"",
        b"not json",
        b"[]",
        b'{"diarized":false}',
        b'{"diarized":true,"chunks":[{"text":"x","speaker":"A","start":NaN}]}',
        b'{"format":"ifw-speaker-review-v1","source":[],"speaker_names":{}}',
        b'{"format":"ifw-speaker-review-v1","source":"chunks","speaker_names":{},"turns":[{"text":"x","speaker_id":"unknown"}]}',
    ],
)
def test_invalid_upload_rejected(data: bytes | None) -> None:
    """Malformed and non-diarized JSON never yields review state."""
    with pytest.raises(ValueError):
        load_review(data)


def test_invalid_edits_rejected(raw: dict[str, Any]) -> None:
    """Invalid edits do not mutate a valid review."""
    review = load_review(json.dumps(raw).encode())
    with pytest.raises(ValueError):
        rename_speaker(review, "SPEAKER_00", "\n")
    with pytest.raises(ValueError):
        retag_turn(review, 99, "SPEAKER_00")
    with pytest.raises(ValueError):
        retag_turn(review, 1, "unknown")
    with pytest.raises(ValueError):
        merge_speakers(review, "SPEAKER_00", "SPEAKER_00")
    assert review.turns[0].speaker_id == "SPEAKER_00"


def test_create_review_components() -> None:
    """The tab can be constructed with no model or hardware dependency."""
    with gr.Blocks() as demo:
        create_speaker_review_ui()
    labels = [
        component.get("props", {}).get("label")
        for component in demo.config["components"]
    ]
    assert "Diarized or reviewed JSON" in labels
    assert "Reviewed transcript" in labels
    assert "Reviewed TXT" in labels
    assert "Reviewed JSON" in labels
