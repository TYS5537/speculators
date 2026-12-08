"""Host capabilities needed by the training integration-style unit tests."""

import errno
from pathlib import Path

import pytest


@pytest.fixture
def require_directory_symlinks(tmp_path: Path) -> None:
    """Skip symlink assertions only when the filesystem/host denies that operation."""
    target = tmp_path / "symlink-capability-target"
    link = tmp_path / "symlink-capability-link"
    target.mkdir()
    try:
        try:
            link.symlink_to(target.name, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314 or exc.errno in {
                errno.EACCES,
                errno.EPERM,
                errno.ENOSYS,
                errno.ENOTSUP,
            }:
                pytest.skip(f"Directory symlink creation is unavailable: {exc}")
            raise
    finally:
        if link.is_symlink():
            link.unlink()
        target.rmdir()
