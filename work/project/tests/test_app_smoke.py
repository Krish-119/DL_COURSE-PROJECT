"""Smoke tests for offline Streamlit app helpers."""

from __future__ import annotations

import app


def test_app_imports_and_formatters():
    assert app._format_metric(None) == "NA (unavailable)"
    assert app._format_metric(0.12345, ".3f") == "0.123"
    assert callable(app.main)
