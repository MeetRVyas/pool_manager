"""scripts/release_tools.py guards the irreversible step: uploading to PyPI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "release_tools.py"
if not SCRIPT.exists():
    pytest.skip("scripts/release_tools.py not available", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("release_tools", SCRIPT)
assert _spec is not None and _spec.loader is not None
rt = importlib.util.module_from_spec(_spec)
sys.modules["release_tools"] = rt
_spec.loader.exec_module(rt)

CHANGELOG = """\
# Changelog

## [Unreleased]

## [1.2.0] - 2026-01-02

### Added

- A new thing.

## [1.1.0] - 2025-12-01

### Fixed

- An old thing.

[Unreleased]: https://example.invalid/compare/v1.2.0...HEAD
[1.2.0]: https://example.invalid/releases/tag/v1.2.0
"""


def make_repo(tmp_path: Path, version: str = "1.2.0", changelog: str = CHANGELOG) -> Path:
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{version}"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(("tag", "version"), [("v1.2.0", "1.2.0"), ("v0.10.3", "0.10.3"), ("v2.0.0rc1", "2.0.0rc1")])
def test_valid_tags(tag, version):
    assert rt.version_from_tag(tag) == version


@pytest.mark.parametrize("tag", ["1.2.0", "v1.2", "v1.2.0.1", "release-1.2.0", "v1.2.0-beta", "v1.2.0 ", ""])
def test_invalid_tags_are_rejected(tag):
    with pytest.raises(rt.ReleaseError, match="not of the form"):
        rt.version_from_tag(tag)


def test_changelog_section_is_isolated():
    body = rt.changelog_section(CHANGELOG, "1.2.0")
    assert "A new thing." in body
    assert "An old thing." not in body
    assert "example.invalid" not in body
    assert not body.startswith("##") or body.startswith("###")


def test_last_section_stops_before_link_references():
    body = rt.changelog_section(CHANGELOG, "1.1.0")
    assert body.endswith("- An old thing.")


def test_missing_or_empty_section_is_an_error():
    with pytest.raises(rt.ReleaseError, match=r"no '## \[9.9.9\]'"):
        rt.changelog_section(CHANGELOG, "9.9.9")
    with pytest.raises(rt.ReleaseError, match="empty"):
        rt.changelog_section("## [Unreleased]\n\n## [1.0.0] - 2026-01-01\n\n## [0.9.0] - 2025-01-01\n- x\n", "1.0.0")


def test_check_tag_accepts_a_consistent_release(tmp_path):
    assert rt.check_tag("v1.2.0", make_repo(tmp_path)) == "1.2.0"


def test_check_tag_rejects_a_version_mismatch(tmp_path):
    with pytest.raises(rt.ReleaseError, match="does not match pyproject.toml version 1.2.0"):
        rt.check_tag("v1.3.0", make_repo(tmp_path))


def test_check_tag_requires_a_changelog_entry(tmp_path):
    repo = make_repo(tmp_path, version="1.3.0")
    with pytest.raises(rt.ReleaseError, match=r"no '## \[1.3.0\]'"):
        rt.check_tag("v1.3.0", repo)


def test_dynamic_version_is_rejected(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\ndynamic = ["version"]\n', encoding="utf-8")
    with pytest.raises(rt.ReleaseError, match="missing or dynamic"):
        rt.project_version(tmp_path / "pyproject.toml")


def test_the_real_repository_is_consistent():
    """The checked-in pyproject version must have a changelog entry (what the release job needs)."""
    version = rt.project_version()
    assert rt.check_tag(f"v{version}") == version


def test_cli_exit_codes(capsys):
    assert rt.main(["check-tag", f"v{rt.project_version()}"]) == 0
    assert "OK: releasing version" in capsys.readouterr().out
    assert rt.main(["check-tag", "v0.0.0"]) == 1
    assert "error:" in capsys.readouterr().err
    assert rt.main(["notes", rt.project_version()]) == 0
    assert capsys.readouterr().out.strip()
