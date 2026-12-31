"""Review labels in a diarized JSON export without running inference again."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any

import gradio as gr

from insanely_fast_whisper_rocm.core.formatters import TxtFormatter
from insanely_fast_whisper_rocm.webui.utils import save_temp_file

_MAX_RAW_JSON_BYTES = 16 * 1024 * 1024
_MAX_REVIEW_JSON_BYTES = 32 * 1024 * 1024
_MAX_NAME_LENGTH = 100
_UNASSIGNED = ""
_REVIEW_FORMAT = "ifw-speaker-review-v1"


@dataclass(frozen=True)
class ReviewTurn:
    """Keep the transcript and original assignment separate from review edits."""

    start: float | None
    end: float | None
    text: str
    original_speaker: str | None
    speaker_id: str | None


@dataclass(frozen=True)
class SpeakerReview:
    """Session-local speaker review state; actions return a new instance."""

    source: str
    turns: tuple[ReviewTurn, ...]
    names: dict[str, str]


def _timestamp(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError("A timestamp is not a number or null.")
    try:
        seconds = float(value)
    except OverflowError as exc:
        raise ValueError("Timestamps must be finite and nonnegative.") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Timestamps must be finite and nonnegative.")
    return seconds


def _valid_unicode(value: str) -> str:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "Invalid Unicode: use valid characters in the transcript or speaker labels."
        ) from exc
    return value


def _speaker(value: object) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > _MAX_NAME_LENGTH
        or any(char in value for char in "\r\n\t")
    ):
        raise ValueError("A speaker ID is invalid.")
    return _valid_unicode(value)


def _name(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Enter a speaker name.")
    name = value.strip()
    if (
        not name
        or len(name) > _MAX_NAME_LENGTH
        or any(char in name for char in "\r\n\t")
    ):
        raise ValueError("Enter a single-line name of 1–100 characters.")
    return _valid_unicode(name)


def _read_turn(item: object, *, reviewed: bool) -> ReviewTurn:
    if not isinstance(item, dict) or not isinstance(item.get("text"), str):
        raise ValueError("Each turn must be an object with transcript text.")
    start, end = item.get("start"), item.get("end")
    if not reviewed and (start is None or end is None):
        timestamp = item.get("timestamp")
        if timestamp is not None:
            if not isinstance(timestamp, (tuple, list)) or len(timestamp) != 2:
                raise ValueError("Timestamp must contain start and end values.")
            if start is None:
                start = timestamp[0]
            if end is None:
                end = timestamp[1]
    start, end = _timestamp(start), _timestamp(end)
    if start is not None and end is not None and end < start:
        raise ValueError("A turn ends before it starts.")
    if reviewed:
        original = _speaker(item.get("original_speaker"))
        assigned = _speaker(item.get("speaker_id"))
    else:
        original = assigned = _speaker(item.get("speaker"))
    return ReviewTurn(start, end, _valid_unicode(item["text"]), original, assigned)


def load_review(data: bytes | None) -> SpeakerReview:
    """Read an exported diarized transcript or previously saved review.

    Args:
        data: JSON file bytes from the upload component.

    Returns:
        Validated review state containing immutable turn records.

    Raises:
        ValueError: If the input is missing, malformed, or unsupported.
    """
    if not data or len(data) > _MAX_REVIEW_JSON_BYTES:
        raise ValueError("Choose a nonempty JSON file no larger than 32 MiB.")
    try:
        payload = json.loads(data)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError("The uploaded file is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Expected a single-file diarized transcription JSON object.")

    reviewed = payload.get("format") == _REVIEW_FORMAT
    if not reviewed and len(data) > _MAX_RAW_JSON_BYTES:
        raise ValueError("Choose a diarized source JSON no larger than 16 MiB.")
    if reviewed:
        source = payload.get("source")
        rows = payload.get("turns")
        raw_names = payload.get("speaker_names")
        if source not in ("chunks", "segments") or not isinstance(raw_names, dict):
            raise ValueError("The saved speaker review is invalid.")
        names = {}
        for speaker_id, name in raw_names.items():
            checked = _speaker(speaker_id)
            if checked is None:
                raise ValueError("Speaker IDs may not be null.")
            names[checked] = _name(name)
    else:
        if payload.get("diarized") is not True:
            raise ValueError("This JSON has no successful diarization result.")
        # Match the existing text export: chunks are primary when present.
        source = "chunks" if payload.get("chunks") else "segments"
        rows = payload.get(source)
        names = {}
    if not isinstance(rows, list) or not rows:
        raise ValueError("No transcript turns were found in this JSON.")
    turns = tuple(_read_turn(item, reviewed=reviewed) for item in rows)
    if reviewed:
        if any(
            speaker is not None and speaker not in names
            for turn in turns
            for speaker in (turn.original_speaker, turn.speaker_id)
        ):
            raise ValueError("The review refers to an unknown speaker ID.")
    else:
        names = {
            turn.original_speaker: turn.original_speaker
            for turn in turns
            if turn.original_speaker is not None
        }
    return SpeakerReview(source, turns, names)


def rename_speaker(review: SpeakerReview, speaker_id: str, name: str) -> SpeakerReview:
    """Rename all appearances of a speaker without changing its ID.

    Returns:
        Updated review state.

    Raises:
        ValueError: If the speaker or new name is invalid.
    """
    if speaker_id not in review.names:
        raise ValueError("Select an existing speaker.")
    return replace(review, names={**review.names, speaker_id: _name(name)})


def add_speaker(review: SpeakerReview, name: str) -> SpeakerReview:
    """Add a review-created speaker ID for correcting merged labels.

    Returns:
        Updated review state.
    """
    index = 0
    while f"REVIEW_SPEAKER_{index:02d}" in review.names:
        index += 1
    speaker_id = f"REVIEW_SPEAKER_{index:02d}"
    return replace(review, names={**review.names, speaker_id: _name(name)})


def retag_turn(
    review: SpeakerReview, turn_number: int, speaker_id: str | None
) -> SpeakerReview:
    """Correct one turn while retaining the model's original assignment.

    Returns:
        Updated review state.

    Raises:
        ValueError: If the turn number or speaker ID is invalid.
    """
    if type(turn_number) is not int or not 1 <= turn_number <= len(review.turns):
        raise ValueError("Select a turn number from the transcript list.")
    if speaker_id is not None and speaker_id not in review.names:
        raise ValueError("Select an existing speaker or unassigned.")
    turns = list(review.turns)
    turns[turn_number - 1] = replace(turns[turn_number - 1], speaker_id=speaker_id)
    return replace(review, turns=tuple(turns))


def merge_speakers(review: SpeakerReview, source: str, target: str) -> SpeakerReview:
    """Reassign all turns currently tagged with source to another speaker.

    Returns:
        Updated review state, retaining both original IDs.

    Raises:
        ValueError: If the source and target are not distinct known IDs.
    """
    if source not in review.names or target not in review.names or source == target:
        raise ValueError("Select two different existing speakers.")
    return replace(
        review,
        turns=tuple(
            replace(turn, speaker_id=target) if turn.speaker_id == source else turn
            for turn in review.turns
        ),
    )


def review_text(review: SpeakerReview) -> str:
    """Format the transcript using the reviewed display names.

    Returns:
        Readable transcript with named speaker turns.
    """
    # Group by actual speaker identity; a display-name change is not a merge.
    # When any name would be ambiguous, include IDs in all assigned labels so
    # even a literal name matching a generated label remains distinguishable.
    counts = Counter(review.names.values())
    ambiguous = "Unassigned" in counts or any(count > 1 for count in counts.values())

    def label(speaker_id: str | None) -> str:
        if speaker_id is None:
            return "Unassigned"
        name = review.names[speaker_id]
        if ambiguous:
            return f"{name} (ID: {json.dumps(speaker_id, ensure_ascii=False)})"
        return name

    turns = (turn for turn in review.turns if turn.text.strip())
    return "\n\n".join(
        TxtFormatter.format({
            "diarized": True,
            "chunks": [
                {"text": turn.text, "speaker": label(speaker_id)} for turn in group
            ],
        })
        for speaker_id, group in groupby(turns, key=lambda turn: turn.speaker_id)
    )


def review_json(review: SpeakerReview) -> str:
    """Serialize review state as a resumable document, not a raw ASR result.

    Returns:
        JSON with original IDs, reviewed IDs and display names.

    Raises:
        ValueError: If the serialized review exceeds the supported reopen limit.
    """
    result = json.dumps(
        {
            "format": _REVIEW_FORMAT,
            "source": review.source,
            "speaker_names": review.names,
            "turns": [
                {
                    "start": turn.start,
                    "end": turn.end,
                    "text": turn.text,
                    "original_speaker": turn.original_speaker,
                    "speaker_id": turn.speaker_id,
                    "speaker_name": review.names.get(turn.speaker_id, "Unassigned"),
                }
                for turn in review.turns
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if len(result.encode("utf-8")) > _MAX_REVIEW_JSON_BYTES:
        raise ValueError(
            "This reviewed JSON exceeds 32 MiB and cannot be reopened. "
            "Review smaller source exports separately. No downloads were prepared."
        )
    return result


def _turn_list(review: SpeakerReview) -> str:
    rows = []
    for index, turn in enumerate(review.turns, start=1):
        start = "?" if turn.start is None else f"{turn.start:.2f}"
        end = "?" if turn.end is None else f"{turn.end:.2f}"
        original = turn.original_speaker or "Unassigned"
        name = review.names.get(turn.speaker_id, "Unassigned")
        current = turn.speaker_id or "Unassigned"
        display = f"{name} ({current})" if name != current else name
        rows.append(f"#{index} · {start}–{end}s · {original} → {display}\n{turn.text}")
    return "\n\n".join(rows)


def create_speaker_review_ui() -> None:
    """Create the isolated speaker review tab and its session-scoped events."""
    gr.Markdown(
        "### Review speaker labels\n"
        "After diarization, use **Download JSON** (for a batch, extract one JSON "
        "file from the ZIP). Load it here or reopen a saved review. Edits never "
        "modify the original "
        "transcription or run inference again. Save the reviewed JSON to resume "
        "after a page refresh. Confidence and overlap are not "
        "available in current exports."
    )
    source_file = gr.File(
        label="Diarized or reviewed JSON",
        file_types=[".json"],
        type="binary",
        elem_id="speaker-review-import",
    )
    state = gr.State(None)
    status = gr.Textbox(
        label="Review status", interactive=False, elem_id="speaker-review-status"
    )
    with gr.Column(visible=False, elem_id="speaker-review-editor") as editor:
        mapping = gr.Textbox(
            label="Speaker map (ID → display name)",
            lines=4,
            max_lines=8,
            interactive=False,
            elem_id="speaker-review-map",
        )
        with gr.Row():
            speaker = gr.Dropdown(
                label="Speaker to rename or merge",
                choices=[],
                elem_id="speaker-review-source",
            )
            name = gr.Textbox(
                label="Display name", max_lines=1, elem_id="speaker-review-name"
            )
        with gr.Row():
            rename = gr.Button("Rename speaker")
            add = gr.Button("Add new speaker")
        turns = gr.Textbox(
            label="Transcript turns (original ID → reviewed speaker)",
            lines=10,
            max_lines=16,
            interactive=False,
            elem_id="speaker-review-turns",
        )
        with gr.Row():
            turn_number = gr.Number(
                label="Turn number",
                value=1,
                precision=0,
                minimum=1,
                elem_id="speaker-review-turn",
            )
            target = gr.Dropdown(
                label="Assign to speaker", choices=[], elem_id="speaker-review-target"
            )
        with gr.Row():
            retag = gr.Button("Retag turn")
            merge = gr.Button("Merge speakers")
        gr.Markdown(
            "Merge moves all turns of the selected source speaker to the target. "
            "To split a label, add a speaker and retag the affected turns."
        )
        preview = gr.Textbox(
            label="Reviewed transcript",
            lines=7,
            interactive=False,
            elem_id="speaker-review-preview",
        )
        export = gr.Button("Prepare reviewed downloads", variant="primary")
        with gr.Row():
            txt_download = gr.File(
                label="Reviewed TXT",
                height=80,
                interactive=False,
                elem_id="speaker-review-txt",
            )
            json_download = gr.File(
                label="Reviewed JSON",
                height=80,
                interactive=False,
                elem_id="speaker-review-json",
            )

    outputs = [
        state,
        status,
        editor,
        mapping,
        speaker,
        turns,
        target,
        preview,
        txt_download,
        json_download,
    ]

    def render(review: SpeakerReview | None, message: str) -> tuple[Any, ...]:
        clear = None
        if review is None:
            return (
                None,
                message,
                gr.update(visible=False),
                "",
                gr.update(choices=[], value=None),
                "",
                gr.update(choices=[], value=None),
                "",
                clear,
                clear,
            )
        choices = [(f"{name} ({key})", key) for key, name in review.names.items()]
        return (
            review,
            message,
            gr.update(visible=True),
            "\n".join(f"{key} → {name}" for key, name in review.names.items()),
            gr.update(choices=choices, value=None),
            _turn_list(review),
            gr.update(choices=[("Unassigned", _UNASSIGNED), *choices], value=None),
            review_text(review),
            clear,
            clear,
        )

    def load(data: bytes | None) -> tuple[Any, ...]:
        if not data:
            return render(None, "Choose a diarized JSON file.")
        try:
            review = load_review(data)
        except ValueError as exc:
            return render(None, str(exc))
        return render(
            review, f"Loaded {len(review.turns)} turns. Original IDs preserved."
        )

    def apply(
        review: SpeakerReview | None, action: str, *args: str | int | None
    ) -> tuple[Any, ...]:
        if review is None:
            return render(None, "Load a diarized JSON first.")
        try:
            if action == "rename":
                review = rename_speaker(review, *args)
            elif action == "add":
                review = add_speaker(review, *args)
            elif action == "retag":
                number, target_id = args
                if target_id is None:
                    raise ValueError("Select a target speaker or unassigned.")
                review = retag_turn(review, number, target_id or None)
            elif action == "merge":
                review = merge_speakers(review, *args)
        except ValueError as exc:
            return render(review, str(exc))
        return render(review, "Review updated. Prepare fresh downloads when finished.")

    def downloads(review: SpeakerReview | None) -> tuple[Any, ...]:
        hidden = None
        if review is None:
            return "Load a diarized JSON first.", hidden, hidden
        try:
            serialized_review = review_json(review)
            txt_path = save_temp_file(review_text(review), "txt")
            json_path = save_temp_file(serialized_review, "json")
        except ValueError as exc:
            return str(exc), hidden, hidden
        except OSError:
            return "Could not save reviewed downloads. Try again.", hidden, hidden
        return (
            "Reviewed downloads ready. The original transcript was not changed.",
            txt_path,
            json_path,
        )

    event = {
        "api_name": False,
        "concurrency_id": "speaker-review",
        "show_progress": "hidden",
    }
    source_file.change(load, source_file, outputs, **event)
    rename.click(
        lambda r, s, n: apply(r, "rename", s, n),
        [state, speaker, name],
        outputs,
        **event,
    )
    add.click(lambda r, n: apply(r, "add", n), [state, name], outputs, **event)
    retag.click(
        lambda r, n, s: apply(r, "retag", n, s),
        [state, turn_number, target],
        outputs,
        **event,
    )
    merge.click(
        lambda r, s, t: apply(r, "merge", s, t),
        [state, speaker, target],
        outputs,
        **event,
    )
    export.click(downloads, state, [status, txt_download, json_download], **event)
