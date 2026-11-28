#!/usr/bin/env python3
"""Best-effort Linux file-specific page-cache eviction, never global drop_caches."""
import argparse
import os
import stat
import sys
from pathlib import Path

def enabled():
    return os.environ.get("RECLAIM_CHECKPOINT_CACHE", "1") == "1"

def advise_fd(fd, flush=False):
    if not enabled() or not hasattr(os, "posix_fadvise"):
        return False
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return False
        # Only newly copied/downloaded files request fsync; avoid flushing unrelated writes.
        if flush:
            os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        return True
    except OSError as exc:
        print(f"[checkpoint-cache] advice failed: {exc}", file=sys.stderr)
        return False

def evict(path, flush=False):
    if not enabled():
        return False
    try:
        # Resolve trusted configured checkpoint paths, including HF's symlinked files.
        fd = os.open(Path(path).resolve(strict=True), os.O_RDONLY | os.O_NONBLOCK)
        try:
            return advise_fd(fd, flush)
        finally:
            os.close(fd)
    except OSError as exc:
        print(f"[checkpoint-cache] {path}: {exc}", file=sys.stderr)
        return False

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args()
    if not enabled():
        return 0
    count = sum(evict(path) for path in a.files)
    print(f"[checkpoint-cache] advised {count}/{len(a.files)} checkpoint files (kernel may retain pages)")
    return 0 if count == len(a.files) else 1

if __name__ == "__main__":
    sys.exit(main())
