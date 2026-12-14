"""Every text file in the repo is plain ASCII."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _files() -> list[pathlib.Path]:
    if not (shutil.which("git") and (ROOT / ".git").exists()):
        pytest.skip("not a git checkout")
    r = subprocess.run(["git", "--no-optional-locks", "ls-files", "-z"], cwd=ROOT, capture_output=True, timeout=60)
    return [ROOT / f for f in r.stdout.decode().split("\0") if f]


def test_every_text_file_is_ascii():
    bad = []
    for p in _files():
        if not p.is_file():
            continue
        b = p.read_bytes()
        if b"\0" in b[:4096]:
            continue                    # a binary file: images, the twin's figure
        try:
            b.decode("ascii")
        except UnicodeDecodeError as e:
            bad.append(f"{p.relative_to(ROOT)} at byte {e.start}")
    assert not bad, bad
