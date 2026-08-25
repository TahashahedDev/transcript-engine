"""
Unit tests for the processing report's speed metrics
(api/pipeline_runner._write_processing_report).

Pure serialisation logic — no pipeline, no models, no GPU. The real-time factor
is the number GPU benchmarking will be judged on, so a wrong or missing value
would quietly invalidate every performance comparison. These tests pin the
arithmetic and the division-by-zero edges.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from api.pipeline_runner import _write_processing_report


def _report(tmp_path: Path, *, audio_s: float, total_s: float) -> dict[str, Any]:
    _write_processing_report(
        output_dir=tmp_path,
        job_id="job-1",
        audio_filename="meeting.wav",
        audio_duration_s=audio_s,
        started_at="2026-01-01 00:00 UTC",
        completed_at="2026-01-01 00:10 UTC",
        total_s=total_s,
        status="completed",
        upload_s=1.5,
        stage_report={},
        model_info={},
        output_validation={},
        temp_validation={},
        error=None,
    )
    data = json.loads((tmp_path / "processing_report.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_rtf_is_processing_time_over_audio_duration(tmp_path: Path) -> None:
    # A one-hour recording processed in ten minutes.
    data = _report(tmp_path, audio_s=3600.0, total_s=600.0)
    assert data["rtf"] == 0.1667
    assert data["x_realtime"] == 6.0


def test_rtf_above_one_means_slower_than_realtime(tmp_path: Path) -> None:
    data = _report(tmp_path, audio_s=20.0, total_s=40.0)
    assert data["rtf"] == 2.0
    assert data["x_realtime"] == 0.5


def test_rtf_is_null_when_audio_duration_unknown(tmp_path: Path) -> None:
    # Duration stays 0.0 when a job fails before the audio is probed. Reporting
    # a fabricated ratio there would be worse than reporting nothing.
    data = _report(tmp_path, audio_s=0.0, total_s=12.0)
    assert data["rtf"] is None
    assert data["x_realtime"] is None


def test_upload_is_reported_separately_from_processing(tmp_path: Path) -> None:
    # Upload depends on the user's network, not on this machine, so it must not
    # leak into the RTF that benchmarks quote.
    data = _report(tmp_path, audio_s=100.0, total_s=50.0)
    assert data["upload_s"] == 1.5
    assert data["rtf"] == 0.5
