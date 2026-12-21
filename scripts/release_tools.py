#!/usr/bin/env python3
"""Release helpers used by .github/workflows/release.yml (standard library only).

Usage::

    python scripts/release_tools.py check-tag v1.0.0   # tag == pyproject version, changelog entry exists
    python scripts/release_tools.py notes 1.0.0        # print that version's CHANGELOG section

PyPI uploads cannot be overwritten or reused, so the release workflow runs
``check-tag`` before building anything.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Plain X.Y.Z with an optional PEP 440 pre-release suffix (a1, b2, rc3).
_TAG_RE = re.compile(r"^v(?P<version>\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?)$")
# "## [1.0.0] - 2026-12-17" (Keep a Changelog)
_HEADING_RE = re.compile(r"^## \[(?P<version>[^\]]+)\](?:\s+-\s+\S.*)?\s*$")


class ReleaseError(Exception):
    """The release is not in a publishable state."""


def project_version(pyproject: Path = ROOT / "pyproject.toml") -> str:
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    try:
        return str(data["project"]["version"])
    except KeyError:
        raise ReleaseError(f"{pyproject}: [project].version is missing or dynamic") from None


def version_from_tag(tag: str) -> str:
    match = _TAG_RE.match(tag)
    if not match:
        raise ReleaseError(f"tag {tag!r} is not of the form vX.Y.Z (optionally with an a/b/rc suffix)")
    return match["version"]


def changelog_section(text: str, version: str) -> str:
    """Return the body of the `## [version]` section, without its heading."""
    lines = text.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if match and match["version"] == version:
            start = index + 1
            break
    if start is None:
        raise ReleaseError(f"CHANGELOG.md has no '## [{version}]' section")
    end = len(lines)
    for index in range(start, len(lines)):
        # The next version heading, or the link-reference block at the bottom, ends the section.
        if _HEADING_RE.match(lines[index]) or re.match(r"^\[[^\]]+\]:\s", lines[index]):
            end = index
            break
    body = "\n".join(lines[start:end]).strip()
    if not body:
        raise ReleaseError(f"the '## [{version}]' section of CHANGELOG.md is empty")
    return body


def check_tag(tag: str, root: Path = ROOT) -> str:
    """Validate that `tag` can be released; return the version."""
    version = version_from_tag(tag)
    declared = project_version(root / "pyproject.toml")
    if declared != version:
        raise ReleaseError(f"tag {tag} does not match pyproject.toml version {declared}")
    changelog_section((root / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check-tag", help="verify a git tag against pyproject.toml and CHANGELOG.md")
    check.add_argument("tag")
    notes = sub.add_parser("notes", help="print the CHANGELOG section for a version")
    notes.add_argument("version")
    args = parser.parse_args(argv)

    try:
        if args.command == "check-tag":
            print(f"OK: releasing version {check_tag(args.tag)}")
        else:
            print(changelog_section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), args.version))
    except ReleaseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
