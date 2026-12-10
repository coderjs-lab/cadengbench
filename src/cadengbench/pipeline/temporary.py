"""Temporary workspaces with bounded cleanup tolerance for shared filesystems."""

from __future__ import annotations

from contextlib import contextmanager
import errno
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from typing import Iterator


_TRANSIENT_CLEANUP_ERRNOS = frozenset(
    value
    for value in (
        errno.ENOTEMPTY,
        errno.EBUSY,
        getattr(errno, "ESTALE", None),
    )
    if value is not None
)


def _cleanup_temporary_tree(
    path: Path,
    *,
    attempts: int = 8,
    initial_delay_seconds: float = 0.025,
) -> None:
    """Remove a temporary tree without failing on transient NFS metadata lag."""

    if attempts < 1:
        raise ValueError("temporary cleanup attempts must be positive")
    if initial_delay_seconds < 0:
        raise ValueError("temporary cleanup delay cannot be negative")
    for attempt in range(attempts):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if exc.errno not in _TRANSIENT_CLEANUP_ERRNOS:
                raise
            if attempt + 1 == attempts:
                # The workspace contains no authoritative output. Do not turn
                # delayed shared-filesystem cleanup into a failed CAD record.
                shutil.rmtree(path, ignore_errors=True)
                return
            delay = min(initial_delay_seconds * (2**attempt), 0.4)
            if delay:
                time.sleep(delay)


@contextmanager
def resilient_temporary_directory(
    *,
    prefix: str | None = None,
    suffix: str | None = None,
    dir: str | Path | None = None,
) -> Iterator[str]:
    """Yield an isolated directory and tolerate bounded transient cleanup races."""

    temporary = TemporaryDirectory(
        prefix=prefix,
        suffix=suffix,
        dir=dir,
        ignore_cleanup_errors=True,
    )
    try:
        yield temporary.name
    finally:
        _cleanup_temporary_tree(Path(temporary.name))
        temporary.cleanup()
