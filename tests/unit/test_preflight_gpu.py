"""Check which preflight requirements apply to each startup configuration."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from scripts import preflight_check


@pytest.mark.parametrize(
    ("backend", "device", "args", "expected_cuda", "needs_nemo"),
    [
        ("whisper", "cpu", [], None, False),
        ("whisper", "auto", [], False, False),
        ("whisper", "cuda", [], True, False),
        ("parakeet", "auto", [], True, True),
        ("whisper", "cpu", ["--require-cuda"], True, False),
    ],
)
def test_preflight_honors_backend_and_device(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    device: str,
    args: list[str],
    expected_cuda: bool | None,
    needs_nemo: bool,
) -> None:
    monkeypatch.setenv("TE_ASR_BACKEND", backend)
    for check in (
        "_load_env", "check_python", "check_nvidia", "check_pyannote",
        "check_hf_token", "check_ffmpeg", "check_dirs", "check_api_deps",
        "check_internet",
    ):
        monkeypatch.setattr(preflight_check, check, Mock())
    monkeypatch.setattr(preflight_check, "check_transcript_engine", Mock(return_value=(device, False)))
    cuda = Mock()
    nemo = Mock()
    monkeypatch.setattr(preflight_check, "check_cuda", cuda)
    monkeypatch.setattr(preflight_check, "check_nemo", nemo)

    assert preflight_check.main(args) == 0

    if expected_cuda is None:
        cuda.assert_not_called()
    else:
        cuda.assert_called_once_with(required=expected_cuda)
    assert nemo.called == needs_nemo
