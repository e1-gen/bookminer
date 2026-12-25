#!/usr/bin/env python3
"""Fail if the tracked tree contains secrets, personal paths or runtime data.

Checks every file tracked by git (or the whole tree outside a git checkout):

  * API keys and tokens for the providers BookMiner supports
  * private key blocks
  * absolute home-directory paths from developer machines
  * runtime folders (.env, input/, output/, checkpoints/, logs/)
  * stale internal-draft prose, project-specific branding, or task IDs

Exit code 0 means clean. Run from the repository root:

    python scripts/check_repo_hygiene.py
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv",
             "build", "dist", "output", "input", "checkpoints", "logs"}
RUNTIME_DIRS = {"input", "output", "checkpoints", "logs"}

SECRET_PATTERNS = [
    ("Google API key", re.compile(r"AIza[0-9A-Za-z_-]{30,}")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("GitHub fine-grained token", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")),
    ("Slack token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")),
    ("AWS access key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
]

# Home-directory prefixes on POSIX and Windows.
PERSONAL_PATH_PATTERNS = [
    ("POSIX home path", re.compile(r"(?<![\w.-])/(?:home|Users)/[A-Za-z0-9._-]+")),
    ("root path", re.compile(r"(?<![\w.-])/" + "root" + r"(?![A-Za-z0-9._-])")),
    ("Windows user path", re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+")),
]

FORBIDDEN_TRACKED = {
    ".env",
    ".env.local",
    ".env.production",
    "PUBLISH" + "ING" + ".md",
}


def _pattern(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.IGNORECASE)


# Stale internal prose/branding that should never return to the public tree.
# Patterns are assembled from fragments so this checker stays clean when it
# scans its own source.
STALE_MARKER_PATTERNS = [
    ("internal draft prose", _pattern(
        "BookMiner is " + "not " + "published " + "yet",
        "currently " + "priv" + "ate",
        "not " + "published" + r"\.\s+" + "Publication",
        r"see `?" + "PUBLISH" + "ING" + r"\.md`?",
    )),
    ("project-specific source marker", _pattern(
        "Dutch " + "Archive " + "Miner",
        "Shost" + "ka",
        "Шост" + "к",
        "Св" + "ем",
        "Soviet " + "Film " + "Production",
        "История " + "производства " + "кинопленки",
    )),
    ("uncommitted CI claim", _pattern(
        r"\.github/" + r"workflows/" + r"ci" + r"\.yml",
        "Workflows " + "permission",
    )),
    ("internal task marker", _pattern(
        r"\bE1" + "GEN" + r"-\d+\b",
        r"\bthr" + "_" + r"[A-Za-z0-9]+\b",
    )),
]


def _git_tracked_files(root: Path) -> list[str]:
    output = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z"],
        check=True, capture_output=True,
    ).stdout
    return [name for name in output.decode("utf-8", "replace").split("\0") if name]


def _walk_files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def tracked_files(root: Path) -> list[Path]:
    try:
        return [root / name for name in _git_tracked_files(root)]
    except (OSError, subprocess.CalledProcessError):
        return _walk_files(root)


def is_binary(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    return b"\0" in chunk


def rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _path_problem(path: Path, root: Path, name: str) -> list[str]:
    if name in FORBIDDEN_TRACKED or path.name == ".env":
        return [f"{name}: runtime secret file must not be tracked"]
    first = name.split("/", 1)[0]
    if first in RUNTIME_DIRS:
        return [f"{name}: runtime folder must not be tracked"]
    return []


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def _scan_lines(name: str, text: str) -> list[str]:
    problems = []
    groups = (
        (SECRET_PATTERNS, "possible {label}"),
        (PERSONAL_PATH_PATTERNS, "{label}"),
        (STALE_MARKER_PATTERNS, "{label}"),
    )
    for line_no, line in enumerate(text.splitlines(), start=1):
        for patterns, template in groups:
            for label, pattern in patterns:
                if pattern.search(line):
                    problems.append(f"{name}:{line_no}: {template.format(label=label)}")
    return problems


def check_file(path: Path, root: Path) -> list[str]:
    name = rel(path, root)
    if is_binary(path):
        return []
    early = _path_problem(path, root, name)
    if early:
        return early
    return _scan_lines(name, _read_text(path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.root.resolve()

    problems = []
    for path in tracked_files(root):
        problems.extend(check_file(path, root))

    if problems:
        print(f"Repository hygiene: {len(problems)} problem(s) found", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print("Repository hygiene: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
