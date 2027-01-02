"""Stable-ts integration wrapper.

Provides `stabilize_timestamps` to refine Whisper transcription results using
`stable-whisper`'s `transcribe_any` convenience function.
"""

from __future__ import annotations

import logging
import math
import unicodedata
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from insanely_fast_whisper_rocm.utils import constants
from insanely_fast_whisper_rocm.utils.timestamp_utils import (
    TimestampError,
    extract_timestamps,
    normalize_timestamp_format,
    validate_timestamps,
)

logger = logging.getLogger(__name__)

try:
    import stable_whisper  # type: ignore

    # Prefer explicit function if available; also support common alias 'postprocess'.
    _postprocess = getattr(stable_whisper, "postprocess_word_timestamps", None)
    _postprocess_alt = getattr(stable_whisper, "postprocess", None)
except ImportError as err:  # pragma: no cover
    logger.error(
        "stable-whisper is not installed – stabilize_timestamps will be a no-op: %s",
        err,
    )
    stable_whisper = None  # type: ignore
    _postprocess = None
    _postprocess_alt = None


def _to_dict(obj: object) -> dict[str, Any]:
    """Convert the result object returned by *stable-whisper* to a dictionary.

    Args:
        obj: The object returned by stable-whisper; can be a dict or a model-like
            object exposing ``to_dict``/``model_dump``/``_asdict``.

    Returns:
        dict[str, Any]: A dictionary representation of the input object.
    """
    logger.info("_to_dict called with type=%s", type(obj))
    if isinstance(obj, dict):
        return obj
    for attr in ("to_dict", "model_dump", "_asdict"):
        if hasattr(obj, attr):
            return getattr(obj, attr)()  # type: ignore[arg-type]
    return {"text": str(obj)}


def _convert_to_stable(result: dict[str, Any]) -> dict[str, Any]:
    """Return *result* reshaped to match Whisper JSON expected by stable-ts."""
    logger.info("_convert_to_stable input keys=%s", list(result.keys()))

    # Use centralized normalization function
    converted = normalize_timestamp_format(result)
    logger.info("_convert_to_stable: normalized timestamp format")

    # Fix individual segment fields and validate timestamps
    segments = converted.get("segments", [])
    validated_segments = validate_timestamps(segments)
    converted["segments"] = validated_segments

    # Debug: check if segments are word-level or sentence-level
    if validated_segments:
        sample_seg = validated_segments[0]
        max_segments = min(10, len(validated_segments))
        avg_seg_dur = (
            sum(s["end"] - s["start"] for s in validated_segments[:10]) / max_segments
        )
        logger.info(
            "_convert_to_stable: %d segments, avg_dur=%.3fs, sample_text=%r",
            len(validated_segments),
            avg_seg_dur,
            sample_seg.get("text", "")[:30],
        )
    return converted


def _segment_text(segments: list[dict[str, Any]]) -> str:
    """Collect segment text without inventing word boundaries.

    Returns:
        Concatenated segment text.
    """
    return "".join(
        segment["text"]
        for segment in segments
        if isinstance(segment, dict) and isinstance(segment.get("text"), str)
    )


def _source_text(result: dict[str, Any]) -> str:
    """Find the original transcription text even if aggregate text is absent.

    Returns:
        The available source transcription text.
    """
    text = result.get("text")
    if isinstance(text, str) and text.strip():
        return text
    for key in ("segments", "chunks"):
        text = _segment_text(result.get(key) or [])
        if text.strip():
            return text
    return ""


def _speech_key(text: str) -> str:
    """Compare spoken content independently of case, punctuation, and spacing.

    Returns:
        A comparison key ignoring formatting differences.
    """
    return "".join(
        char
        for char in unicodedata.normalize("NFC", text).casefold()
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def _has_unusable_spoken_timestamp(result: dict[str, Any]) -> bool:
    """Detect speech that would be discarded during timestamp normalization.

    Returns:
        True if a spoken segment has unusable timestamps.
    """
    for segment in result.get("segments") or result.get("chunks") or []:
        if (
            not isinstance(segment, dict)
            or not isinstance(segment.get("text"), str)
            or not segment["text"].strip()
        ):
            continue
        try:
            extract_timestamps(segment)
        except TimestampError:
            return True
    return False


def _has_positive_duration(interval: object) -> bool:
    """Check that a refined timestamp interval is finite and non-collapsed.

    Returns:
        True only for a valid interval of strictly positive duration.
    """
    return (
        isinstance(interval, dict)
        and isinstance(interval.get("start"), (int, float))
        and isinstance(interval.get("end"), (int, float))
        and math.isfinite(interval["start"])
        and math.isfinite(interval["end"])
        and 0 <= interval["start"] < interval["end"]
    )


def _has_valid_word_intervals(words: object) -> bool:
    """Validate optional word-level intervals without requiring word timestamps.

    Returns:
        True if words are absent or all their intervals are valid.
    """
    if words is None:
        return True
    return isinstance(words, list) and all(
        _has_positive_duration(word) for word in words
    )


def _merge_refined_result(
    result: dict[str, Any], refined: dict[str, Any], path: str
) -> dict[str, Any] | None:
    """Merge a refinement only when stable-whisper returns usable output.

    Returns:
        The merged transcription, or None when refinement failed.
    """
    segments = refined.get("segments")
    if (
        not isinstance(segments, list)
        or not segments
        or not all(_has_positive_duration(segment) for segment in segments)
    ):
        logger.warning(
            "stable-ts (%s) returned missing, invalid or collapsed segments", path
        )
        return None
    if not _has_valid_word_intervals(refined.get("words")) or not all(
        _has_valid_word_intervals(segment.get("words")) for segment in segments
    ):
        logger.warning(
            "stable-ts (%s) returned invalid or collapsed word timestamps", path
        )
        return None

    timestamps = [(segment["start"], segment["end"]) for segment in segments]
    if timestamps != sorted(timestamps, key=lambda stamp: stamp[0]):
        logger.warning("stable-ts (%s) returned unordered timestamps", path)
        return None
    if len(segments) > 1 and max(Counter(timestamps).values()) * 2 > len(segments):
        logger.warning("stable-ts (%s) returned collapsed timestamps", path)
        return None

    original_text = _source_text(result)
    text = refined.get("text", result.get("text"))
    segment_text = _segment_text(segments)
    if original_text.strip() and (
        not isinstance(text, str)
        or not text.strip()
        or not segment_text.strip()
        or _speech_key(text) != _speech_key(original_text)
        or _speech_key(segment_text) != _speech_key(original_text)
    ):
        logger.warning("stable-ts (%s) lost or altered spoken text", path)
        return None

    sample_count = min(10, len(segments))
    avg_duration = (
        sum(segment["end"] - segment["start"] for segment in segments[:sample_count])
        / sample_count
    )
    logger.info(
        "stable-ts (%s) output: %d segments, avg_dur=%.3fs",
        path,
        len(segments),
        avg_duration,
    )

    merged = {
        **result,
        **refined,
        "stabilized": True,
        "segments_count": len(segments),
        "stabilization_path": path,
    }
    # Stable segments are authoritative only after successful validation.
    merged.pop("chunks", None)
    return merged


def stabilize_timestamps(
    result: dict[str, Any],
    *,
    demucs: bool = False,
    vad: bool = False,
    vad_threshold: float = 0.35,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Return a copy of *result* with word-level timestamps via stable-ts.

    Args:
        result: Base transcription result to refine.
        demucs: Whether to run Demucs denoising.
        vad: Whether to run Voice Activity Detection.
        vad_threshold: VAD threshold when ``vad`` is True.
        progress_cb: Optional callback receiving human-readable status updates.

    Returns:
        A refined result dictionary. If stabilization fails, the original
        ``result`` is returned.
    """
    logger.info(
        "stabilize_timestamps called demucs=%s vad=%s vad_threshold=%s",
        demucs,
        vad,
        vad_threshold,
    )
    if stable_whisper is None:
        logger.warning(
            "stable-whisper not available – returning original result unchanged"
        )
        if progress_cb:
            progress_cb("stable-ts unavailable; skipping stabilization")
        return result

    # The pipeline stores the actual source separately from the display filename.
    # Only use the legacy original_file field when there is no canonical path.
    audio_path_str = result.get("audio_file_path") or result.get("original_file")
    if not audio_path_str:
        logger.error(
            "Audio path missing from transcription result; cannot stabilize timestamps"
        )
        if progress_cb:
            progress_cb("stable-ts: audio path missing; skipping")
        return result

    # Respect filesystem in production; allow skipping in tests.
    audio_path = Path(audio_path_str).expanduser().resolve()
    if not audio_path.exists() and not constants.SKIP_FS_CHECKS:
        logger.error("Audio file not found for stabilization: %s", audio_path)
        if progress_cb:
            progress_cb("stable-ts: audio file not found; skipping")
        return result

    # Do not silently drop spoken chunks whose timestamps cannot be converted.
    if _has_unusable_spoken_timestamp(result):
        logger.warning("Spoken text has incomplete timestamps; skipping stabilization")
        if progress_cb:
            progress_cb("stable-ts: incomplete speech timestamps; skipping")
        return result

    # Prepare a stable-whisper–compatible dict
    converted = _convert_to_stable(result)
    if not converted["segments"]:
        logger.warning("No timestamp segments available; skipping stabilization")
        if progress_cb:
            progress_cb("stable-ts: no timestamp segments; skipping")
        return result

    def inference_func(*_a: object, **_k: object) -> dict[str, Any]:
        """Return the precomputed converted dict regardless of inputs.

        This mirrors the previous lambda behavior used for transcribe_any.
        """
        # stable-whisper can mutate its input, so each attempt gets its own copy.
        return deepcopy(converted)

    # 1. Preferred paths: postprocess_* style APIs (avoid torchaudio.save)
    for func_name, func in (
        ("postprocess_word_timestamps", _postprocess),
        ("postprocess", _postprocess_alt),
    ):
        if func is None:
            continue
        try:
            if progress_cb:
                progress_cb(f"stable-ts: {func_name} running")
            try:
                refined = func(  # type: ignore[misc]
                    deepcopy(converted),
                    audio=str(audio_path),
                    demucs=demucs,
                    vad=vad,
                    vad_threshold=vad_threshold,
                )
            except TypeError:
                # Some versions may not accept the same kwargs; retry with minimal args.
                refined = func(deepcopy(converted), audio=str(audio_path))  # type: ignore[misc]
            merged = _merge_refined_result(result, _to_dict(refined), func_name)
            if merged is None:
                if progress_cb:
                    progress_cb(f"stable-ts: {func_name} returned unusable output")
                continue
            if progress_cb:
                progress_cb(f"stable-ts: refinement successful ({func_name})")
            return merged
        except Exception as exc:  # pragma: no cover
            logger.warning("%s failed: %s", func_name, exc)
            if progress_cb:
                progress_cb(f"stable-ts: {func_name} failed; trying alt path")

    # 2. Alternative path: lambda-inference via transcribe_any
    # (may require torchaudio.save)
    try:
        if progress_cb:
            progress_cb(
                f"stable-ts: running (demucs={demucs}, vad={vad}, thr={vad_threshold})"
            )
        refined = stable_whisper.transcribe_any(
            inference_func,
            audio=str(audio_path),
            denoiser="demucs" if demucs else None,
            vad=vad,
            vad_threshold=vad_threshold,
            check_sorted=False,
        )
        merged = _merge_refined_result(result, _to_dict(refined), "lambda")
        if merged is not None:
            if progress_cb:
                progress_cb("stable-ts: refinement successful")
            return merged
    except Exception as exc:  # pragma: no cover
        logger.error("stable-ts lambda inference path failed: %s", exc, exc_info=True)
        if progress_cb:
            progress_cb("stable-ts: alternative path failed")

    # 3. Give up
    logger.error("stable-ts processing failed; returning original result")
    if progress_cb:
        progress_cb("stable-ts: failed; returning original result")
    return result
