"""Discovery and atomic publication of shared hidden-state cache files."""

from __future__ import annotations

import errno
import os
import re
import shutil
from contextlib import contextmanager
from typing import TYPE_CHECKING
from uuid import uuid4

from safetensors.torch import save_file

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_ROW_NAME = re.compile(r"hs_(0|[1-9][0-9]*)\.safetensors")


def cache_indices(directory: Path) -> set[int]:
    """Discover only canonical row names that can be reopened by index."""
    with os.scandir(directory) as entries:
        return {
            int(match[1])
            for entry in entries
            if (match := _ROW_NAME.fullmatch(entry.name)) and entry.is_file()
        }


@contextmanager
def atomic_publish(path: Path) -> Iterator[Path]:
    """Publish a completed file without overwriting a concurrent writer."""
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        yield temporary
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def publish_packed(source: Path, target: Path, prefix: dict | None = None) -> None:
    """Link an intact response or write replacement tensors before consuming it."""
    if prefix is not None:
        with atomic_publish(target) as temporary:
            save_file(prefix, temporary)
    else:
        try:
            target.hardlink_to(source)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            with atomic_publish(target) as temporary:
                shutil.copyfile(source, temporary)
    source.unlink()
