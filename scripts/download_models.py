#!/usr/bin/env python3
"""Fetch the pinned Core ML model into this project, validating every file."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    if "lfs" in item:
        digest = hashlib.sha256()
        expected = item["lfs"]["oid"]
    else:
        digest = hashlib.sha1(f"blob {item['size']}\0".encode())
        expected = item["oid"]
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    args = parser.parse_args()
    manifest = json.loads((ROOT / "native/model-manifest.json").read_text())
    destination = ROOT / "models/sensevoice-coreml"
    base = f"{args.endpoint.rstrip('/')}/{manifest['repo']}/resolve/{manifest['revision']}"

    def fetch(item):
        target = destination / item["path"]
        if valid(target, item):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".download")
        print(f"Downloading {item['path']} ({item['size']:,} bytes)", file=sys.stderr, flush=True)
        request = urllib.request.Request(f"{base}/{item['path']}", headers={"User-Agent": "stt-local/1"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as stream:
            while block := response.read(1024 * 1024):
                stream.write(block)
        if not valid(partial, item):
            raise RuntimeError(f"Checksum mismatch: {item['path']} ({partial.stat().st_size:,} / {item['size']:,} bytes); incomplete file kept for diagnosis")
        partial.replace(target)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, manifest["files"]))
    print(f"Verified model: {destination}", file=sys.stderr)


if __name__ == "__main__":
    main()
