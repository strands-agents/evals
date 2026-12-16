import os
import stat

import pytest

from strands_evals._file_io import write_bytes_atomically


def _symlink_or_skip(link, target):
    try:
        link.symlink_to(target)
    except OSError:  # Windows without the symlink privilege
        pytest.skip("symlinks unavailable")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_replacing_a_symlink_keeps_the_permission_bits_of_the_file_it_pointed_to(tmp_path):
    script = tmp_path / "real" / "tool.sh"
    script.parent.mkdir()
    script.write_bytes(b"old")
    script.chmod(0o750)
    link = tmp_path / "tool.sh"
    _symlink_or_skip(link, script)

    write_bytes_atomically(link, b"new", follow_symlinks=False)

    # The link is replaced by a regular file, never written through, and keeps the script's mode.
    assert not link.is_symlink() and link.read_bytes() == b"new"
    assert stat.S_IMODE(link.stat().st_mode) == 0o750
    assert script.read_bytes() == b"old"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_following_a_symlink_writes_its_target_and_keeps_the_link_and_the_permission_bits(tmp_path):
    real = tmp_path / "real" / "latest.json"
    real.parent.mkdir()
    real.write_bytes(b"old")
    real.chmod(0o600)
    link = tmp_path / "latest.json"
    _symlink_or_skip(link, real)

    write_bytes_atomically(link, b"new", follow_symlinks=True)

    assert link.is_symlink() and real.read_bytes() == b"new"
    assert stat.S_IMODE(real.stat().st_mode) == 0o600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["latest.json", "real"]
    assert [p.name for p in real.parent.iterdir()] == ["latest.json"]


@pytest.mark.parametrize("follow_symlinks", [False, True])
def test_write_bytes_atomically_rejects_readonly_destination(tmp_path, follow_symlinks):
    if getattr(os, "geteuid", lambda: 1)() == 0:
        pytest.skip("root bypasses read-only permissions")

    target = tmp_path / "readonly.txt"
    target.write_bytes(b"orig")
    target.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            write_bytes_atomically(target, b"new", follow_symlinks=follow_symlinks)
        assert target.read_bytes() == b"orig"
        assert [p.name for p in tmp_path.iterdir()] == ["readonly.txt"]
    finally:
        target.chmod(0o644)
