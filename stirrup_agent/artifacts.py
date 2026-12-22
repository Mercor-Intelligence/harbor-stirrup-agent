"""Publish finished runs to Harbor. The runner never consumes these copies."""

from __future__ import annotations

import os
import shutil
import stat
import threading
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

_LOG = "agent_run.log"
_RESULT = "trajectory.json"
_FILES = (
    "messages.json", "agent_config.json", "orchestrator_extra_args.json",
    _LOG, "trajectory.native.json", _RESULT,
)
_publication_lock = threading.Lock()


def _remove_stage_file(fd: int, name: str) -> None:
    with suppress(FileNotFoundError):  # Already renamed into the export directory.
        os.unlink(name, dir_fd=fd)


@contextmanager
def _staged(work: Path, names: tuple[str, ...], log_fd: int) -> Iterator[int]:
    # Keep the source of each rename private, even on a non-sticky host mount.
    name = f".stirrup-{uuid.uuid4().hex}"
    os.mkdir(name, mode=0o700, dir_fd=log_fd)
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=log_fd)
        with ExitStack() as cleanup:
            cleanup.callback(os.close, fd)
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("Stirrup staging directory must be private")
            for entry in names:
                _stage(work / entry, fd, cleanup)
            yield fd
    finally:
        with suppress(FileNotFoundError):
            os.rmdir(name, dir_fd=log_fd)


def _stage(source: Path, stage_fd: int, cleanup: ExitStack) -> None:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(source, flags), "rb") as src:
        if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
            raise ValueError(f"Expected regular runner output: {source.name}")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        with os.fdopen(os.open(source.name, flags, 0o600, dir_fd=stage_fd), "wb") as dst:
            cleanup.callback(_remove_stage_file, stage_fd, source.name)
            shutil.copyfileobj(src, dst)


def _withdraw(log_fd: int, names: tuple[str, ...]) -> None:
    # Remove the completion marker first. Leave hooks and other users' files alone.
    for name in reversed(names):
        with suppress(FileNotFoundError):
            info = os.stat(name, dir_fd=log_fd, follow_symlinks=False)
            if info.st_uid == os.geteuid() and stat.S_ISREG(info.st_mode):
                os.unlink(name, dir_fd=log_fd)


def publish(work: Path, log_fd: int, *, failed: bool = False) -> None:
    """Stage the entire export before changing the flat filenames Harbor expects."""
    names = _FILES
    if failed:
        names = (_LOG,) if (work / _LOG).exists() else ()

    with _publication_lock:
        try:
            with _staged(work, names, log_fd) as stage_fd:
                # A directory of flat files has no single atomic rename. A result
                # is complete only after the last replace publishes trajectory.json.
                _withdraw(log_fd, _FILES if failed else (_RESULT,))
                for name in names:
                    os.replace(name, name, src_dir_fd=stage_fd, dst_dir_fd=log_fd)
        except BaseException as exc:
            try:
                _withdraw(log_fd, _FILES)
            except OSError as error:
                exc.add_note(f"Could not withdraw partial Stirrup artifacts: {error}")
            raise
