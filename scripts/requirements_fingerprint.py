"""Fingerprint a pip requirements file together with its local includes."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shlex


def included_files(text: str):
    for line in text.splitlines():
        tokens = shlex.split(line, comments=True, posix=False)
        if not tokens:
            continue
        option = tokens[0]
        if option in {"-r", "--requirement", "-c", "--constraint"}:
            if len(tokens) != 2:
                raise ValueError(f"A local requirements include needs one path: {line}")
            yield tokens[1].strip("\"'")
        elif option.startswith(("--requirement=", "--constraint=")):
            yield option.split("=", 1)[1].strip("\"'")
        elif option.startswith(("-r", "-c")) and len(option) > 2:
            yield option[2:].strip("\"'")


def fingerprint(requirements: Path) -> str:
    root = requirements.resolve()
    files: dict[Path, bytes] = {}
    active: set[Path] = set()

    def visit(path: Path):
        path = path.resolve()
        if path in active:
            raise ValueError(f"Requirements include cycle: {path.name}")
        if path in files:
            return
        active.add(path)
        raw = path.read_bytes()
        for include in included_files(raw.decode("utf-8-sig")):
            if "://" in include:
                raise ValueError("Requirements fingerprints require local include files.")
            visit(path.parent / include)
        files[path] = raw
        active.remove(path)

    visit(root)
    digest = hashlib.sha256()
    ordered = sorted(files, key=lambda p: os.path.relpath(p, root.parent).replace("\\", "/"))
    for path in ordered:
        name = os.path.relpath(path, root.parent).replace("\\", "/").encode("utf-8")
        raw = files[path]
        digest.update(len(name).to_bytes(8, "big") + name)
        digest.update(len(raw).to_bytes(8, "big") + raw)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requirements", type=Path)
    args = parser.parse_args()
    print(fingerprint(args.requirements))
