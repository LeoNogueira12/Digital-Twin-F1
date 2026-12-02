"""Testes do parsing de dados do Jolpica."""

from __future__ import annotations

import pytest

from src.data.jolpica import parse_duration


def test_parse_duration_seconds():
    assert parse_duration("24.205") == pytest.approx(24.205)


def test_parse_duration_minutes_and_seconds():
    assert parse_duration("1:14.773") == pytest.approx(74.773)


def test_parse_duration_empty_is_nan():
    assert parse_duration("") != parse_duration("")
