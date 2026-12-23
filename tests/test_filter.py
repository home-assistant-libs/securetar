"""Test tar extraction filter."""

import io
import os
import tarfile
from pathlib import Path

import pytest

from securetar import backup_tar_filter


def _member(
    name: str, member_type: bytes = tarfile.REGTYPE, linkname: str = ""
) -> tarfile.TarInfo:
    """Create a tar member."""
    info = tarfile.TarInfo(name=name)
    info.type = member_type
    info.linkname = linkname
    return info


def _create_tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes]]) -> None:
    """Create a tar file with the given members and their content."""
    with tarfile.open(path, "w") as tar:
        for info, data in members:
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def _extract(tar_path: Path, dest: Path) -> None:
    """Extract a tar file with the backup filter."""
    dest.mkdir()
    with tarfile.open(tar_path, "r") as tar:
        tar.extractall(path=dest, filter=backup_tar_filter)


@pytest.mark.parametrize(
    ("links", "error"),
    [
        pytest.param(
            [_member("hl", tarfile.LNKTYPE, "../victim")],
            tarfile.LinkOutsideDestinationError,
            id="relative",
        ),
        pytest.param(
            [_member("hl", tarfile.LNKTYPE, "/victim")],
            tarfile.AbsoluteLinkError,
            id="absolute",
        ),
        pytest.param(
            [
                _member("sym", tarfile.SYMTYPE, "../victim"),
                _member("hl", tarfile.LNKTYPE, "sym"),
            ],
            tarfile.LinkOutsideDestinationError,
            id="through_symlink",
        ),
    ],
)
def test_backup_tar_filter_rejects_hardlink_outside(
    tmp_path: Path, links: list[tarfile.TarInfo], error: type[tarfile.FilterError]
) -> None:
    """Test that a hard link to outside of the destination is rejected.

    A regular file of the same name would otherwise overwrite the link target.
    """
    victim = tmp_path / "victim"
    victim.write_text("original")
    tar_path = tmp_path / "test.tar"
    _create_tar(
        tar_path,
        [*((link, b"") for link in links), (_member("hl"), b"overwritten")],
    )

    dest = tmp_path / "out"
    with pytest.raises(error):
        _extract(tar_path, dest)

    assert victim.read_text() == "original"
    assert not (dest / "hl").exists()


def test_backup_tar_filter_normalizes_hardlink_target(tmp_path: Path) -> None:
    """Test that a hard link target is normalized before it is checked and used.

    As given, dir/../victim leaves the destination through the symlink, while
    its normalized form is a file inside of the destination.
    """
    victim = tmp_path / "victim"
    victim.write_text("original")
    tar_path = tmp_path / "test.tar"
    _create_tar(
        tar_path,
        [
            (_member("victim"), b"inside"),
            (_member("dir", tarfile.SYMTYPE, "."), b""),
            (_member("hl", tarfile.LNKTYPE, "dir/../victim"), b""),
            (_member("hl"), b"overwritten"),
        ],
    )

    dest = tmp_path / "out"
    _extract(tar_path, dest)

    assert victim.read_text() == "original"
    assert (dest / "victim").read_text() == "overwritten"


def test_backup_tar_filter_keeps_links(tmp_path: Path) -> None:
    """Test that hard links inside of the destination and any symlink are kept."""
    tar_path = tmp_path / "test.tar"
    _create_tar(
        tar_path,
        [
            (_member("dir/file"), b"content"),
            (_member("hardlink", tarfile.LNKTYPE, "dir/file"), b""),
            (_member("absolute", tarfile.SYMTYPE, "/etc/hostname"), b""),
            (_member("parent", tarfile.SYMTYPE, "../elsewhere"), b""),
        ],
    )

    dest = tmp_path / "out"
    _extract(tar_path, dest)

    assert (dest / "hardlink").read_text() == "content"
    assert (dest / "hardlink").samefile(dest / "dir" / "file")
    assert (dest / "absolute").readlink() == Path("/etc/hostname")
    assert (dest / "parent").readlink() == Path("../elsewhere")


def test_backup_tar_filter_rejects_path_traversal(tmp_path: Path) -> None:
    """Test that a member name outside of the destination is rejected."""
    tar_path = tmp_path / "test.tar"
    _create_tar(tar_path, [(_member("../outside"), b"content")])

    with pytest.raises(tarfile.OutsideDestinationError):
        _extract(tar_path, tmp_path / "out")

    assert not (tmp_path / "outside").exists()


def test_backup_tar_filter_keeps_ownership_and_permissions() -> None:
    """Test that ownership and permissions are kept, unlike with the data filter."""
    member = _member("file")
    member.uid = 1000
    member.gid = 1000
    member.uname = "user"
    member.gname = "group"
    member.mode = 0o755

    filtered = backup_tar_filter(member, os.getcwd())

    assert (filtered.uid, filtered.gid) == (1000, 1000)
    assert (filtered.uname, filtered.gname) == ("user", "group")
    assert filtered.mode == 0o755
