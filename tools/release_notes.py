"""python tools/release_notes.py vX.Y.Z: print changelogs/vX.Y.Z.md without its title.

The release workflow makes the GitHub release from it. It fails when the version isn't the one in
pyproject.toml, or its file is missing or empty, so a wrong tag publishes nothing.
"""
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TITLE = re.compile(r"# (v\d+\.\d+\.\d+) \((\d{4}-\d\d-\d\d)\)")


def project_version() -> str:
    return "v" + tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def read_changelog(path: Path) -> tuple[str, str, str]:
    """(version, date, text) of one file; a wrong title or an empty text is an error."""
    title, _, text = path.read_text(encoding="utf-8").partition("\n")
    match = TITLE.fullmatch(title.strip())
    if match is None or match[1] != path.stem:
        raise SystemExit(f"{path.name} must begin with '# {path.stem} (YYYY-MM-DD)'.")
    if not text.strip():
        raise SystemExit(f"{path.name} says nothing about the release.")
    return match[1], match[2], text.strip()


def notes(tag: str) -> str:
    if tag != project_version():
        raise SystemExit(f"The tag is {tag}, but pyproject.toml says {project_version()}.")
    path = ROOT / "changelogs" / f"{tag}.md"
    if not path.is_file():
        raise SystemExit(f"There is no changelogs/{tag}.md.")
    return read_changelog(path)[2]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(encoding="utf-8")
    print(notes(sys.argv[1]))
