"""Stable-ts integration wrapper.

Provides `stabilize_timestamps` to refine Whisper transcription results using
`stable-whisper`'s `transcribe_any` convenience function.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from insanely_fast_whisper_rocm.utils import constants
from insanely_fast_whisper_rocm.utils.timestamp_utils import (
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


def _has_text(result: dict[str, Any]) -> bool:
    """Return whether the original transcription contains any spoken text."""
    text = result.get("text")
    if isinstance(text, str) and text.strip():
        return True
    return any(
        isinstance(segment, dict)
        and isinstance(segment.get("text"), str)
        and segment["text"].strip()
        for key in ("segments", "chunks")
        for segment in result.get(key) or []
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
        or not all(
            isinstance(segment, dict)
            and isinstance(segment.get("start"), (int, float))
            and isinstance(segment.get("end"), (int, float))
            and segment["end"] >= segment["start"]
            for segment in segments
        )
    ):
        logger.warning("stable-ts (%s) returned no usable timestamp segments", path)
        return None

    text = refined.get("text", result.get("text"))
    if _has_text(result) and (not isinstance(text, str) or not text.strip()):
        logger.warning("stable-ts (%s) returned empty transcription text", path)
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

    audio_path_str = result.get("original_file") or result.get("audio_file_path")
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
