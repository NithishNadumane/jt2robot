"""Open .jt files, .cojt folders and .zip archives (CLAUDE.md rule 5).

A Tecnomatix ``.cojt`` is a folder holding one main ``.jt`` plus side files
(kin_graph.xml, motionparameters.e, ...). A ``.zip`` may hold a .jt directly
or a .cojt folder. Everything is read into memory so later stages never
touch the filesystem again.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

log = logging.getLogger(__name__)

# Side files we keep from a .cojt folder/zip (small text files only).
SIDE_FILE_SUFFIXES = {".xml", ".e"}
MAX_SIDE_FILE = 10 * 1024 * 1024


class ContainerError(Exception):
    """Raised when no JT file can be found at the given path."""


@dataclass
class JTSource:
    """The main JT file's bytes plus any side files that came with it."""

    jt_name: str                                   # e.g. "UR5.jt"
    jt_bytes: bytes
    origin: str                                    # path the user gave
    other_jt: list[str] = field(default_factory=list)       # other .jt files found
    side_files: dict[str, bytes] = field(default_factory=dict)  # name -> bytes


def _choose_main(names: list[str], hint: str) -> str:
    """Pick the main .jt: one named like the container, else the shallowest path.

    ``names`` must be non-empty. ``hint`` is the container stem (e.g. "UR5").
    """
    if len(names) == 1:
        return names[0]
    hint_l = hint.lower()
    for n in names:
        if PurePosixPath(n).stem.lower() == hint_l:
            return n
    # Prefer the shallowest path (top-level assembly), then alphabetical.
    return sorted(names, key=lambda n: (n.count("/"), n.lower()))[0]


def _container_stem(path: Path) -> str:
    stem = path.name
    for suf in (".zip", ".cojt"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
    # "UR5_cojt.zip" -> "UR5"
    if stem.lower().endswith("_cojt"):
        stem = stem[:-5]
    return stem


def _open_folder(path: Path) -> JTSource:
    jts = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".jt")
    if not jts:
        raise ContainerError(f"no .jt file found in folder {path}")
    rel = [p.relative_to(path).as_posix() for p in jts]
    main = _choose_main(rel, _container_stem(path))
    main_path = path / main
    side: dict[str, bytes] = {}
    for p in main_path.parent.iterdir():
        if p.is_file() and p.suffix.lower() in SIDE_FILE_SUFFIXES and p.stat().st_size <= MAX_SIDE_FILE:
            side[p.name] = p.read_bytes()
    return JTSource(
        jt_name=main_path.name,
        jt_bytes=main_path.read_bytes(),
        origin=str(path),
        other_jt=[n for n in rel if n != main],
        side_files=side,
    )


def _open_zip(path: Path) -> JTSource:
    with zipfile.ZipFile(path) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        jts = [n for n in names if n.lower().endswith(".jt")]
        if not jts:
            raise ContainerError(f"no .jt file found in zip {path}")
        main = _choose_main(jts, _container_stem(path))
        parent = str(PurePosixPath(main).parent)
        side: dict[str, bytes] = {}
        for info in zf.infolist():
            p = PurePosixPath(info.filename)
            if (not info.is_dir() and str(p.parent) == parent
                    and p.suffix.lower() in SIDE_FILE_SUFFIXES and info.file_size <= MAX_SIDE_FILE):
                side[p.name] = zf.read(info)
        return JTSource(
            jt_name=PurePosixPath(main).name,
            jt_bytes=zf.read(main),
            origin=str(path),
            other_jt=[n for n in jts if n != main],
            side_files=side,
        )


def open_source(path: str | Path) -> JTSource:
    """Open a .jt file, a .cojt (or any) folder, or a .zip archive."""
    p = Path(path)
    if not p.exists():
        raise ContainerError(f"path does not exist: {p}")
    if p.is_dir():
        src = _open_folder(p)
    elif zipfile.is_zipfile(p):
        src = _open_zip(p)
    else:
        src = JTSource(jt_name=p.name, jt_bytes=p.read_bytes(), origin=str(p))
        if p.parent.suffix.lower() == ".cojt":
            # A .jt inside a .cojt folder: still pick up its side files.
            for q in p.parent.iterdir():
                if q.is_file() and q.suffix.lower() in SIDE_FILE_SUFFIXES:
                    src.side_files[q.name] = q.read_bytes()
    if src.other_jt:
        log.info("container has %d other .jt file(s): %s", len(src.other_jt), src.other_jt)
    return src
