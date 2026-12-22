"""The agent log dir must stay writable by the task's collect hooks.

Harbor runs `capture_agent_artifacts.py` as a collect hook, which writes
/logs/agent/agent_artifacts.tar.gz.partial. Hosted runs that hook as a
different user than the agent, so a default-mode directory locks it out and
the verifier then has no artifacts to grade.

Run: uv run python test_log_dir.py
"""

from __future__ import annotations

import errno
import os
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stirrup_agent import runner
from stirrup_agent.agent import _prompt_workspace, prepare_log_dir

temp = tempfile.TemporaryDirectory()
root = Path(temp.name)

# fresh directory
fresh = prepare_log_dir(root / "logs" / "agent")
mode = stat.S_IMODE(fresh.stat().st_mode)
print(f"fresh dir     : {fresh}  mode={oct(mode)}")
assert fresh.is_dir(), "log dir was not created"
assert mode == 0o1777, f"expected sticky shared directory: {oct(mode)}"

# already exists with a restrictive mode, as when another user made it first
existing = root / "logs2" / "agent"
existing.mkdir(parents=True)
existing.chmod(0o700)
again = prepare_log_dir(existing)
mode = stat.S_IMODE(again.stat().st_mode)
print(f"existing dir  : {again}  mode={oct(mode)}")
assert mode == 0o1777, f"expected sticky shared directory: {oct(mode)}"

# a collect hook running as another user must be able to create its file here
partial = again / "agent_artifacts.tar.gz.partial"
partial.write_bytes(b"x")
print(f"hook file     : wrote {partial.name}")
assert partial.exists()

# idempotent
prepare_log_dir(again)
print("idempotent    : ok")


def write_fixture(work: Path, label: str) -> None:
    runner.write_inputs(label, work_dir=work)
    (work / "trajectory.json").write_text(label)
    (work / "trajectory.native.json").write_text(label)
    (work / "agent_run.log").write_text("log")


# Simulate only the mount's owner on unprivileged CI. All mkdir, copy, rename
# and cleanup operations use real directories and real file descriptors.
real_fstat = os.fstat
for host_mode in (0o777, 0o1777):
    mount = root / f"host-{host_mode:o}"
    mount.mkdir()
    mount.chmod(host_mode)
    mounted = mount.stat()

    def host_fstat(fd: int):
        info = real_fstat(fd)
        if os.path.samestat(info, mounted):
            return SimpleNamespace(st_uid=os.geteuid() + 1, st_mode=info.st_mode)
        return info

    with patch.object(runner, "LOG_DIR", mount), patch("os.fstat", host_fstat):
        prepare_log_dir()
        with _prompt_workspace() as work:
            write_fixture(work, "host")
            assert not list(mount.iterdir())
        assert stat.S_IMODE(mount.stat().st_mode) == host_mode
        assert (mount / "trajectory.json").read_text() == "host"
        assert not list(mount.glob(".stirrup-*"))
    print(f"host mount    : {oct(host_mode)} unchanged, artifacts published")


target = root / "unchanged"
target.write_text("original")
(fresh / "trajectory.json").symlink_to(target)
os.mkfifo(fresh / "agent_run.log")
with patch.object(runner, "LOG_DIR", fresh):
    with _prompt_workspace() as first:
        write_fixture(first, "first")
        (first / "other").write_text("private")
        with _prompt_workspace() as second:
            assert first != second and not (second / "trajectory.json").exists()
            write_fixture(second, "second")
        assert (first / "trajectory.json").read_text() == "first"
        assert (fresh / "trajectory.json").read_text() == "second"
    assert not first.exists() and not second.exists()
    assert target.read_text() == "original"
    assert (fresh / "trajectory.json").read_text() == "first"
    assert (fresh / "agent_run.log").read_text() == "log"
    assert {path.name for path in fresh.iterdir()} == {
        "messages.json", "agent_config.json", "orchestrator_extra_args.json",
        "trajectory.native.json", "trajectory.json", "agent_run.log",
    }
    for path in fresh.iterdir():
        assert stat.S_ISREG(path.lstat().st_mode)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    print("publication   : independent runs, private copies, no redirected writes")

    hook = fresh / "agent_artifacts.tar.gz"
    hook.write_bytes(b"collector archive")
    try:
        with _prompt_workspace() as failed:
            (failed / "agent_run.log").write_text("diagnostic")
            (failed / "trajectory.native.json").write_text("incomplete")
            raise runner.RunnerFailedError(1, "diagnostic")
    except runner.RunnerFailedError:
        pass
    else:
        raise AssertionError("runner error swallowed")
    assert not failed.exists()
    assert (fresh / "agent_run.log").read_text() == "diagnostic"
    assert set(fresh.iterdir()) == {hook, fresh / "agent_run.log"}
    print("failure       : diagnostic retained, stale results removed")

    # Start with a completed A. Fail the next run at every possible rename,
    # including the last one, after B's native output has already landed.
    replace = os.replace
    for failure in ("copy", "messages.json", "agent_config.json",
                    "orchestrator_extra_args.json", "agent_run.log",
                    "trajectory.native.json", "trajectory.json"):
        with _prompt_workspace() as prior:
            write_fixture(prior, "A")

        def replace_until_failure(src, dst, *, src_dir_fd, dst_dir_fd):
            stage = os.fstat(src_dir_fd)
            assert stat.S_IMODE(stage.st_mode) == 0o700
            assert not os.path.samestat(stage, fresh.stat())
            assert not (fresh / "trajectory.json").exists()
            if dst == failure:
                raise OSError(errno.ENOSPC, "simulated full disk")
            replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        fault = (
            patch("shutil.copyfileobj", side_effect=OSError(errno.ENOSPC, "copy failed"))
            if failure == "copy" else patch("os.replace", replace_until_failure)
        )
        try:
            with fault, _prompt_workspace() as unpublished:
                write_fixture(unpublished, "B")
        except OSError as error:
            assert error.errno == errno.ENOSPC
        else:
            raise AssertionError(f"publication error swallowed at {failure}")
        assert not unpublished.exists()
        assert set(fresh.iterdir()) == {hook}, failure
        assert hook.read_bytes() == b"collector archive"
    with _prompt_workspace() as retry:
        write_fixture(retry, "C")
    for name in ("trajectory.json", "trajectory.native.json"):
        assert (fresh / name).read_text() == "C"
    print("retry         : no mixed results after copy or rename errors")

link = root / "linked-logs"
link.symlink_to(existing, target_is_directory=True)
try:
    prepare_log_dir(link)
except OSError:
    pass
else:
    raise AssertionError("followed a log directory symlink")

temp.cleanup()
print("\nALL LOG DIR CASES PASSED")
