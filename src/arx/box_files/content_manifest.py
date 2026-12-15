"""Every file of an image's file system as one line: path, type, mode, owner, size and the sha256 of
its bytes (a link's target). Run once in a container of the image built on the build box and once
in a Modal sandbox started from its registry digest: the same lines mean the agent gets the bytes
the build made (registry.py).

    python3 -I content_manifest.py

Standard library only, run as root. What a runtime puts in place of the image's own files (the
kernel's file systems, the resolver files, arx's own run folder and Modal's) is left out.
"""

import hashlib
import os
import stat
import sys

SKIPPED = ("/proc", "/sys", "/dev", "/run", "/arx", "/__modal", "/tmp")
RUNTIME_FILES = ("/etc/hosts", "/etc/hostname", "/etc/resolv.conf", "/etc/mtab", "/.dockerenv")


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def line(path: str) -> str:
    info = os.lstat(path)
    mode = stat.S_IMODE(info.st_mode)
    owner = f"{info.st_uid}:{info.st_gid}"
    if stat.S_ISLNK(info.st_mode):
        return f"{path}\tlink\t{mode:o}\t{owner}\t0\t{os.readlink(path)}"
    if stat.S_ISDIR(info.st_mode):
        return f"{path}\tdir\t{mode:o}\t{owner}\t0\t-"
    if stat.S_ISREG(info.st_mode):
        return f"{path}\tfile\t{mode:o}\t{owner}\t{info.st_size}\t{sha256(path)}"
    return f"{path}\tother\t{mode:o}\t{owner}\t0\t-"


def main() -> None:
    lines = []
    for root, directories, files in os.walk("/"):
        directories[:] = sorted(
            name for name in directories if os.path.join(root, name) not in SKIPPED
        )
        for name in [*directories, *files]:
            path = os.path.join(root, name)
            if path not in RUNTIME_FILES:
                lines.append(line(path))
    sys.stdout.write("\n".join(sorted(lines)) + "\n")


if __name__ == "__main__":
    main()
