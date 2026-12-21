"""User-authored YAML often holds non-ASCII text (comments, names): read it as UTF-8 everywhere.

On Windows (and under a C/POSIX locale) ``open()`` otherwise falls back to a legacy code page
and crashes, or silently mangles the file. CI also runs this module with a non-UTF-8 default
encoding to guard the regression (see .github/workflows/ci.yml).
"""

from __future__ import annotations

from pool_manager.limits import LimitsCatalogue
from pool_manager.llm import build_endpoints


def test_limits_file_is_read_as_utf8(tmp_path):
    path = tmp_path / "model_limits.yaml"
    path.write_text("# Quotas für Projekt Zürich — Stand ß\ngoogle:\n  model-a: {rpm: 5}\n", encoding="utf-8")

    assert LimitsCatalogue.from_file(path).lookup("google", "model-a").rpm == 5


def test_endpoint_config_is_read_as_utf8(tmp_path, monkeypatch):
    monkeypatch.setenv("UTF8_TEST_KEY", "dummy-key")
    path = tmp_path / "llm_config.yaml"
    path.write_text(
        "# Konfiguration — Schlüssel stehen in der Umgebung ß\ngoogle:\n  models: [gemini-2.5-flash]\n  keys: [UTF8_TEST_KEY]\n",
        encoding="utf-8",
    )

    endpoints = build_endpoints(path, limits_path=None)

    assert [(e.provider, e.model) for e in endpoints] == [("google", "gemini-2.5-flash")]
