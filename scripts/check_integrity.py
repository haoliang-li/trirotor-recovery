"""Verify both checksum inventories against the tracked clone and its file bytes."""

import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

from record_io import require

ROOT = Path(__file__).resolve().parents[1]


def verify_manifest(directory, expected):
    entries = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        path = PurePosixPath(name)
        require(sep and re.fullmatch(r"[0-9a-f]{64}", digest)
                and name == path.as_posix() and path.parts
                and not path.is_absolute() and ".." not in path.parts and name not in entries,
                f"invalid or duplicate checksum entry: {name!r}")
        entries[name] = digest
    missing = expected - entries.keys()
    extra = entries.keys() - expected
    require(not missing and not extra,
            f"checksum inventory differs in {directory.name}: missing {sorted(missing)}, extra {sorted(extra)}")
    for name, expected_digest in entries.items():
        path = directory / name
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(directory),
                f"expected a regular tracked file: {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected_digest, f"SHA-256 mismatch: {name}")
    return len(entries)


def main():
    listed = subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "-z", "--cached"])
    tracked = {os.fsdecode(name) for name in listed.split(b"\0") if name}
    native = "native-certificate-review"
    require({"SHA256SUMS", f"{native}/SHA256SUMS"} <= tracked, "both checksum manifests must be tracked")
    root_count = verify_manifest(ROOT, tracked - {"SHA256SUMS"})
    native_count = verify_manifest(ROOT / native, {name.removeprefix(native + "/") for name in tracked
                                                   if name.startswith(native + "/") and name != f"{native}/SHA256SUMS"})
    print(f"INTEGRITY: PASS ({root_count} tracked files and {native_count} certificate files)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"INTEGRITY: FAIL: {error}") from error
