"""Regression tests for the global telemetry-off fixture."""

from __future__ import annotations

import os

import pytest


def test_usage_telemetry_is_disabled_for_every_test() -> None:
    assert os.environ["STRANDS_EVALS_TELEMETRY"] == "0"


def test_usage_telemetry_can_be_enabled_for_a_specific_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that exercise reporting can opt back in, as the fixture docstring describes."""
    monkeypatch.setenv("STRANDS_EVALS_TELEMETRY", "1")
    assert os.environ["STRANDS_EVALS_TELEMETRY"] == "1"
