#!/usr/bin/env python3
"""Fetch Hugging Face model repositories into a shared cache, each once.

arx runs this with network in a throwaway container on a box, and in a Modal function for Modal
judges (see arx/models.py). It needs only huggingface_hub. The argument is one JSON object:

    {"markers": "/arx/models/fetched",
     "models": [{"repo": "org/name", "revision": "<sha>" | null, "include": ["*.json"],
                 "marker": "<file name>"}]}

HF_HOME says where the cache is. Files already in the cache are not fetched again and an
interrupted file resumes where it stopped. A repository counts as fetched only once every file is
there, when its marker is written; the next call skips it without touching the network. The commit
fetched is also recorded as the repository's `main` in the cache, so a loader that asks for the
default branch offline gets exactly these files.
"""

from __future__ import annotations

import fnmatch
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

# Several files download at once; each prints one line when it lands instead of a progress bar.
WORKERS = 4
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def matches(path: str, include: list[str]) -> bool:
    """Whether a repository file is wanted, with huggingface_hub's allow_patterns semantics: a
    pattern ending in "/" keeps everything under that directory."""
    if not include:
        return True
    patterns = [pattern + "*" if pattern.endswith("/") else pattern for pattern in include]
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def gigabytes(size: int) -> str:
    return f"{size / 1e9:.2f} GB"


def fetch(model: dict, marker: Path) -> None:
    """Download one repository's wanted files at its revision, then write its marker."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.constants import HF_HUB_CACHE

    repo = model["repo"]
    info = HfApi().model_info(repo, revision=model.get("revision"), files_metadata=True)
    commit = info.sha
    files = [
        (sibling.rfilename, sibling.size or 0)
        for sibling in info.siblings
        if matches(sibling.rfilename, model.get("include") or [])
    ]
    total_bytes = sum(size for _, size in files)
    print(f"{repo}@{commit[:12]}: {len(files)} files, {gigabytes(total_bytes)}", flush=True)

    started = time.monotonic()
    fetched_bytes = 0
    with ThreadPoolExecutor(WORKERS) as pool:
        downloads = {
            pool.submit(hf_hub_download, repo, name, revision=commit): (name, size)
            for name, size in files
        }
        for index, download in enumerate(as_completed(downloads), start=1):
            download.result()
            name, size = downloads[download]
            fetched_bytes += size
            elapsed = time.monotonic() - started
            print(
                f"  [{index}/{len(files)}] {name} {gigabytes(size)} "
                f"({gigabytes(fetched_bytes)} of {gigabytes(total_bytes)}, {elapsed:.0f}s)",
                flush=True,
            )

    refs = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(commit)

    record = {
        "repo": repo,
        "revision": model.get("revision"),
        "commit": commit,
        "include": model.get("include") or [],
        "files": len(files),
        "bytes": total_bytes,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    marker.write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    spec = json.loads(sys.argv[1])
    markers = Path(spec["markers"])
    markers.mkdir(parents=True, exist_ok=True)

    for model in spec["models"]:
        marker = markers / f"{model['marker']}.json"
        if marker.is_file():
            print(f"{model['repo']}: already fetched", flush=True)
            continue
        fetch(model, marker)


if __name__ == "__main__":
    main()
