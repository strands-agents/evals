"""Atomic file writing helpers for serialization and workspace artifact output."""

from __future__ import annotations

import errno
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any


def write_bytes_atomically(target: Path, data: bytes, *, follow_symlinks: bool = False) -> None:
    """Write `data` to `target` via a same-directory temp file and atomic rename.

    Creates missing parent directories, keeps the permission bits of the file that is
    replaced, raises `PermissionError` when overwriting an existing read-only regular
    file, and removes any temporary file on failure. When `follow_symlinks` is True
    and `target` is a symlink, writes to the resolved target path so the symlink
    itself remains intact. Otherwise a symlink is replaced by a regular file that
    keeps the permission bits of the file it pointed to (e.g. a script's executable bit).
    """
    dest = target.resolve() if follow_symlinks and target.is_symlink() else target
    if not dest.is_symlink() and dest.exists() and not os.access(dest, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as file:
            file.write(data)
            file.flush()
        if dest.exists():
            shutil.copymode(dest, temp)
        os.replace(temp, dest)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def write_json_atomically(
    path: str,
    payload: dict[str, Any],
    *,
    item_label: str,
    error_hint: str,
) -> None:
    """Validate `.json` path, serialize `payload` as strict UTF-8 JSON, and write atomically."""
    file_path = Path(path)

    if file_path.suffix:
        if file_path.suffix != ".json":
            raise ValueError(
                f"Only .json format is supported. Got path with extension: {path}. "
                f"Please use a .json extension or provide a path without an extension."
            )
    else:
        file_path = file_path.with_suffix(".json")

    try:
        data = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except ValueError as e:
        # UnicodeEncodeError is a subclass of ValueError, so this also catches
        # unpaired surrogates. The original error stays attached as __cause__.
        raise ValueError(
            f"Cannot write {item_label} to {file_path}: it contains values that are not "
            f"allowed in valid JSON, such as NaN or Infinity floats, or strings with "
            f"unpaired surrogates. {error_hint}"
        ) from e

    write_bytes_atomically(file_path, data, follow_symlinks=True)
