"""Unit tests for SRT quality scoring.

These tests define the expected public contract for a future utility
`compute_srt_quality(segments, srt_text)` that returns a dictionary with a
numeric `score` in [0, 1] and a `details` mapping containing sub-metrics.
"""

from __future__ import annotations

from typing import Any

import pytest

from insanely_fast_whisper_rocm.core.formatters import (
    SrtFormatter,
    build_quality_segments,
)
from insanely_fast_whisper_rocm.utils import constants
from insanely_fast_whisper_rocm.utils.srt_quality import compute_srt_quality


@pytest.fixture(autouse=True)
def _subtitle_quality_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the current subtitle policy independently of the caller's environment."""
    monkeypatch.setattr(constants, "MIN_CPS", 8.0)
    monkeypatch.setattr(constants, "MAX_CPS", 22.0)
    monkeypatch.setattr(constants, "MIN_SEGMENT_DURATION_SEC", 0.9)
    monkeypatch.setattr(constants, "MAX_SEGMENT_DURATION_SEC", 4.0)
    monkeypatch.setattr(constants, "MAX_LINE_CHARS", 42)


def _fake_segments_ok() -> list[dict[str, Any]]:
    # Two non-overlapping segments with reasonable durations and text lengths
    return [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "Thoughtful metrics drive better clarity.",
        },
        {
            "start": 2.1,
            "end": 4.5,
            "text": "Insightful metrics keep decisions steady.",
        },
    ]


def _fake_segments_with_overlap() -> list[dict[str, Any]]:
    # Overlap between first and second
    return [
        {"start": 0.0, "end": 2.5, "text": "Hello world."},
        {"start": 2.4, "end": 3.5, "text": "Overlap here."},
    ]


class TestSrtQuality:
    """Contract tests for the SRT quality scoring helper.

    Notes:
        The concrete scoring implementation can evolve; these tests assert the
        presence of a `score` key and some intuitive sub-metric behaviors.
    """

    def test_quality_ok_segments_high_score(self) -> None:
        """Well-formed segments and tidy SRT lines should yield high score."""
        segments = _fake_segments_ok()
        srt_text = (
            "1\n00:00:00,000 --> 00:00:02,000\n"
            f"{segments[0]['text']}\n\n"
            "2\n00:00:02,100 --> 00:00:04,500\n"
            f"{segments[1]['text']}\n"
        )

        # Intentionally import lazily to define the contract first
        quality = compute_srt_quality(segments=segments, srt_text=srt_text)
        assert isinstance(quality, dict)
        assert "score" in quality and isinstance(quality["score"], float)
        assert 0.0 <= quality["score"] <= 1.0
        assert quality["score"] >= 0.8  # Good output should be high
        assert isinstance(quality.get("details", {}), dict)

    def test_quality_penalizes_overlap_and_hyphen_spacing(self) -> None:
        """Overlaps and bad hyphen spacing should reduce the score."""
        segments = _fake_segments_with_overlap()
        # Include an intentional "co -pilot" spacing issue
        srt_text = (
            "1\n00:00:00,000 --> 00:00:02,500\nHello world.\n\n"
            "2\n00:00:02,400 --> 00:00:03,500\nWe look at co -pilot.\n"
        )

        quality = compute_srt_quality(segments=segments, srt_text=srt_text)
        assert 0.0 <= quality["score"] <= 1.0
        # Expect a noticeable penalty vs. the OK case
        assert quality["score"] <= 0.7
        details = quality.get("details", {})
        # Overlap should be detected (>0)
        assert details.get("overlap_violations", 0) >= 1
        # Hyphen normalization should fail
        assert details.get("hyphen_normalization_ok") is False

    def test_quality_word_level_chunks_improves_cps_ratio(self) -> None:
        """Ensure readable segments yield CPS ratio above zero."""
        chunks = [
            {"text": "Robust", "timestamp": [0.0, 0.15]},
            {"text": "weighted", "timestamp": [0.15, 0.35]},
            {"text": "scorecards", "timestamp": [0.35, 0.55]},
            {"text": "drive", "timestamp": [0.55, 0.75]},
            {"text": "clarity.", "timestamp": [0.75, 2.75]},
            {"text": "They", "timestamp": [3.0, 3.15]},
            {"text": "balance", "timestamp": [3.15, 3.35]},
            {"text": "risk", "timestamp": [3.35, 3.5]},
            {"text": "and", "timestamp": [3.5, 3.65]},
            {"text": "value.", "timestamp": [3.65, 4.8]},
        ]
        text = " ".join(chunk["text"] for chunk in chunks)
        result = {"text": text, "chunks": chunks}

        srt_text = SrtFormatter.format(result)

        raw_quality = compute_srt_quality(segments=chunks, srt_text=srt_text)
        assert raw_quality["details"]["cps_within_range_ratio"] == 0.0

        readable_segments = build_quality_segments(result)
        improved_quality = compute_srt_quality(
            segments=readable_segments,
            srt_text=srt_text,
        )
        assert improved_quality["details"]["cps_within_range_ratio"] > 0.0

    def test_quality_details_include_duration_stats_and_histogram(self) -> None:
        """Details should expose duration stats, CPS histogram, and boundary counts."""
        segments = _fake_segments_ok()
        srt_text = (
            "1\n00:00:00,000 --> 00:00:02,000\n"
            f"{segments[0]['text']}\n\n"
            "2\n00:00:02,100 --> 00:00:04,500\n"
            f"{segments[1]['text']}\n"
        )

        quality = compute_srt_quality(segments=segments, srt_text=srt_text)
        details = quality["details"]

        duration_stats = details["duration_stats"]
        assert duration_stats["min_seconds"] == pytest.approx(2.0)
        assert duration_stats["max_seconds"] == pytest.approx(2.4)
        assert duration_stats["average_seconds"] == pytest.approx(2.2, rel=0.05)
        assert duration_stats["median_seconds"] == pytest.approx(2.2, rel=0.05)

        cps_histogram = details["cps_histogram"]
        assert set(cps_histogram) == {
            "below_min",
            "within_range",
            "above_max",
            "total",
        }
        assert cps_histogram["total"] == len(segments)

        boundary_counts = details["boundary_counts"]
        assert boundary_counts["within_range"] == len(segments)
        assert boundary_counts["too_short"] == 0
        assert boundary_counts["too_long"] == 0

        sample_offenders = details["sample_offenders"]
        assert sample_offenders["line_length"] == []
        # Both segments fit the current 8–22 CPS policy.
        assert cps_histogram["within_range"] == len(segments)
        assert cps_histogram["below_min"] == cps_histogram["above_max"] == 0
        assert sample_offenders["cps"] == []

    def test_quality_sample_offenders_capture_long_lines_and_cps(self) -> None:
        """Sample offenders list lines exceeding limits and CPS outliers."""
        long_line = "A" * 60
        segments = [
            {"start": 0.0, "end": 0.5, "text": "Hi."},
            {"start": 0.5, "end": 2.5, "text": long_line},
        ]
        srt_text = (
            "1\n00:00:00,000 --> 00:00:00,500\nHi.\n\n"
            f"2\n00:00:00,500 --> 00:00:02,500\n{long_line}\n"
        )

        quality = compute_srt_quality(segments=segments, srt_text=srt_text)
        details = quality["details"]

        boundary_counts = details["boundary_counts"]
        assert boundary_counts["too_short"] == 1
        # The second segment lasts 2s (inside the 0.9–4s duration range).
        assert boundary_counts["too_long"] == 0

        sample_offenders = details["sample_offenders"]
        assert any(
            long_line in offender["line"]
            for offender in sample_offenders["line_length"]
        )
        assert [offender["category"] for offender in sample_offenders["cps"]] == [
            "below_min",
            "above_max",
        ]
        assert [offender["cps"] for offender in sample_offenders["cps"]] == [6.0, 30.0]

    @pytest.mark.parametrize(
        ("duration", "expected"),
        [
            (0.8, "too_short"),
            (0.9, "within_range"),
            (4.0, "within_range"),
            (4.1, "too_long"),
        ],
    )
    def test_quality_duration_boundaries(self, duration: float, expected: str) -> None:
        """Duration boundaries are inclusive; outliers remain penalized."""
        details = compute_srt_quality(
            segments=[{"start": 0.0, "end": duration, "text": "A" * 15}],
            srt_text="A" * 15,
        )["details"]
        assert details["boundary_counts"][expected] == 1

    @pytest.mark.parametrize(
        ("length", "expected"),
        [
            (7, "below_min"),
            (8, "within_range"),
            (22, "within_range"),
            (23, "above_max"),
        ],
    )
    def test_quality_cps_boundaries(self, length: int, expected: str) -> None:
        """CPS boundaries are inclusive; outliers remain diagnostic."""
        text = "A" * length
        details = compute_srt_quality(
            segments=[{"start": 0.0, "end": 1.0, "text": text}],
            srt_text=text,
        )["details"]
        assert details["cps_histogram"][expected] == 1


class TestSrtQualityDurations:
    """Duration-focused regression tests for `compute_srt_quality()`."""

    def test_quality_penalizes_duration_outliers(self) -> None:
        """Segments outside duration bounds should lower the quality score."""
        long_text_line_1 = "A" * 40
        long_text_line_2 = "B" * 40
        readable_text = "Readable captions stay on pace."
        short_text = "OK"
        long_segment_text = f"{long_text_line_1}{long_text_line_2}"

        segments = [
            {"start": 0.0, "end": 3.0, "text": readable_text},
            {"start": 3.0, "end": 3.2, "text": short_text},
            {"start": 3.2, "end": 13.2, "text": long_segment_text},
        ]

        srt_text = (
            "1\n00:00:00,000 --> 00:00:03,000\n"
            f"{readable_text}\n\n"
            "2\n00:00:03,000 --> 00:00:03,200\n"
            f"{short_text}\n\n"
            "3\n00:00:03,200 --> 00:00:13,200\n"
            f"{long_text_line_1}\n"
            f"{long_text_line_2}\n"
        )

        quality = compute_srt_quality(segments=segments, srt_text=srt_text)
        details = quality["details"]

        assert details["boundary_counts"]["too_short"] == 1
        assert details["boundary_counts"]["too_long"] == 1
        assert quality["score"] <= 0.7
